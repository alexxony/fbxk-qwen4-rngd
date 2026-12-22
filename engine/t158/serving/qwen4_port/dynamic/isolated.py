"""G2: one dynamic B4 kernel in a fresh process, without Engine.load or a pool."""
import os
import sys
from contextlib import closing
from pathlib import Path

from geometry import dynamic_params, load_engine_module


def _kernel(eng, rt, unit):
    from batch import ba
    from npu_backend import _bindings

    # Only the registry interface used by _bindings and NpuBackend._spec.
    # Neither the fixed backend nor the dynamic backend may allocate a model here.
    class Registry:
        shape = ba.NpuBackend.shape

    spec = sys.modules['spec']
    registry = Registry()
    registry.eng, registry.rt = eng, rt
    registry.IB, registry.BU, registry.BG = (spec.load_kernel_module(name) for name in
                                            ('indexer_batch', 'batch_units', 'batch_groups'))
    binding = _bindings(registry, spec)[unit]
    if any(sys.modules.get(f't103_kernel_{n}') is not m for n, m in rt.mods.items()):
        raise ImportError('kernel module replaced during batch registration')
    shape, = binding.shapes
    BKern, _ = ba._kern_classes(eng)
    return BKern(rt, unit, shape.name, binding)


def _operands(kernel, args, expected):
    names = tuple(kernel.mod.signature.parameters)
    if len(args) != len(names) or len(args) != len(kernel.layouts):
        raise ValueError(f'{kernel.unit}: {len(args)} inputs for {names}')
    for name, arg, layout in zip(names, args, kernel.layouts):
        if arg.device.type != 'cpu' or not arg.is_contiguous():
            raise ValueError(f'{name}: expected a contiguous CPU tensor')
        if layout is None or arg.dtype != layout.dtype or tuple(arg.shape) != tuple(layout.host_sizes):
            raise ValueError(f'{name}: {tuple(arg.shape)} {arg.dtype} does not match {layout}')
    mutated = {f'mut__{names[i]}': i for i in sorted(kernel.mut_idx)}
    want = {key for key in expected if key.startswith('mut__')}
    if mutated.keys() != want:
        raise ValueError(f'{kernel.unit}: SDK mutations {sorted(mutated)} != reference {sorted(want)}')
    return names, mutated


def _call(kernel, stream, args, names, mutated):
    rt = kernel.rt
    # Kern.resident uses run_unit.place, retaining the actual device tensor even
    # when the kernel returns only a small marker and updates a large pool.
    operands = [kernel.resident(i, arg, names[i]) for i, arg in enumerate(args)]
    stream.synchronize()
    result = kernel(*operands)
    stream.synchronize()
    outputs = rt.ru.flatten_outputs(result)
    if not outputs or (isinstance(result, (tuple, list, dict)) and len(outputs) != len(result)):
        raise TypeError(f'{kernel.unit}: expected tensor outputs only')
    outputs.update((key, operands[i].t) for key, i in mutated.items())
    for key, tensor in outputs.items():
        if tensor.device != rt.device:
            raise ValueError(f'{key}: expected {rt.device}, got {tensor.device}')
    return {key: rt.to_host(tensor) for key, tensor in outputs.items()}


def _evidence(rt, kernel):
    data = dict(rss_hwm_gib=rt.rss_gib(), cache_files=rt.ru.count_files(rt.cache_dir),
                new_failure_entries=rt.new_failure_entries())
    if kernel is not None:
        data.update(calls=kernel.calls, calls_ok=kernel.ok)
    return data


def _check_failures(rt):
    failures = rt.new_failure_entries()
    if failures:
        raise RuntimeError(f'compile failure entries: {failures}')


def run(unit, code_root, cache_dir, failure_dir, threads, record):
    """Record progress synchronously; return only after both CPU comparisons and cache close."""
    rt = kernel = None
    stage = 'runtime'
    old_flag = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        if unit not in dynamic_params() or threads < 1:
            raise ValueError(f'invalid unit or thread count: {unit}, {threads}')
        if Path(cache_dir).resolve() == Path(failure_dir).resolve():
            raise ValueError('cache and failure directories must be distinct')
        for path in (cache_dir, failure_dir):
            if os.path.exists(path) and os.listdir(path):
                raise ValueError(f'expected an empty isolated directory: {path}')
        from plan import CS_SITES

        eng = load_engine_module(code_root)
        if 'torch' in sys.modules:
            raise RuntimeError('G2 needs a fresh process before torch import')
        os.environ.update(dict.fromkeys(eng.LEVERS, '1'), FURIOSA_TORCH_PROFILE='warn', T106_CS_SITES=CS_SITES,
                          OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
        record('runtime_start', unit=unit, cache_dir=cache_dir, failure_dir=failure_dir, threads=threads)
        rt = eng.Runtime(simulate=False, code_root=eng.CODE_ROOT_DEFAULT, device='furiosa:0', cache_dir=cache_dir,
                         ensure=False, failure_dir=failure_dir, threads=threads)
        with closing(rt):
            before = _evidence(rt, kernel)
            record(stage, device=str(rt.device), fusion=str(rt.fusion), **before)
            stage = 'reference'
            from reference import compare, fingerprint, make_case

            args, expected = make_case(unit)
            digest = fingerprint(expected)
            inputs_sha256 = fingerprint(dict(enumerate(args)))
            record('reference', sha256=digest, inputs_sha256=inputs_sha256)

            stage = 'build'
            kernel = _kernel(eng, rt, unit)
            record('build_start', shape=kernel.shape, params=kernel.params)
            kernel.ensure()
            _check_failures(rt)
            names, mutated = _operands(kernel, args, expected)
            record('built', inputs=list(names), mutated=mutated, **_evidence(rt, kernel))
            stream = rt.ft.current_stream(rt.device)
            summary = dict(unit=unit, shape=kernel.shape, params=kernel.params, reference_sha256=digest,
                           inputs_sha256=inputs_sha256, cache_files_before=before['cache_files'])
            for index, stage in enumerate(('cold', 'hot'), 1):
                record(stage + '_start')
                actual = _call(kernel, stream, args, names, mutated)
                _check_failures(rt)
                if (kernel.calls, kernel.ok) != (index, index):
                    raise RuntimeError(f'{stage}: unexpected dispatch counts {kernel.calls}, {kernel.ok}')
                metrics = compare(unit, actual, expected)
                sha = fingerprint(actual)
                del actual  # do not retain the cold pools while constructing the hot operands
                if stage == 'hot' and sha != summary['cold']['sha256']:
                    raise ValueError('cold and hot tensor fingerprints differ')
                summary[stage] = dict(sha256=sha, comparison=metrics, **_evidence(rt, kernel))
                record(stage, **summary[stage])
            stage = 'close'
        _check_failures(rt)
        summary.update(_evidence(rt, kernel))
        return summary
    except BaseException as exc:
        evidence = _evidence(rt, kernel) if rt is not None else {}
        record('failure', at=stage, error=f'{type(exc).__name__}: {exc}', **evidence)
        raise
    finally:
        sys.dont_write_bytecode = old_flag
