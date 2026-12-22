"""TASK-158 G3: one full B4 decode, two teacher-forced rows and two padding rows.

Local --plan only checks the frozen code and enumerates this smoke's calls. It
never creates a gate. On device use run_g3.sh from the revised bundle root.
"""
import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE if (HERE / 'serving').is_dir() else HERE.parents[2]
sys.path.insert(0, str(WORK / 'serving/qwen4_port/dynamic'))

import check_dynamic as gates
from geometry import BATCH, BLOCK, verify_root
from plan import ATTN, CS_SITES, ba
from g3_golden import _scoring, prepare

# First fit must not be confused with a fixed row stride. Leave rows 0 and 2 inactive.
LIVE = (3, 1)
HF = '/root/.cache/huggingface'
SNAPSHOT = HF + '/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c'
SDK = HF + '/ksh/t103/sdk_layout'


def _job(meta, env, pgid, *, mixed=False):
    # Cold G3 reached the second prefill but not decode in 20 min (t158_g3_b4_r2).
    # This is an occupancy ceiling, not an accuracy criterion or a runtime forecast.
    minutes = 20 if mixed else 60
    if not (meta['task'] == env['JOB_TASK'] == 'TASK-158' and meta['npu'] == env['JOB_NPU'] == 'npu4,npu5'
            and meta['dir'] == env['JOB_DIR'] and meta['name'] == env['JOB_NAME']
            and meta['pgid'] == meta['supervisor_pid'] == pgid and meta['status'] == 'running'
            and meta['rss_cap_kb'] == 24 * 1024**2 and type(meta['timeout_s']) is int
            and 0 < meta['timeout_s'] <= minutes * 60):
        raise ValueError(f'Expected matching two-chip job, 24 GiB cap and <= {minutes} minutes')


def _runner_key(source):
    sha = hashlib.sha256(source.encode())
    for name in ('run_g3.sh', 'g3_dynamic.py', 'g3_prior.py', 'g3_golden.py'):
        sha.update(hashlib.sha256((HERE / name).read_bytes()).digest())
    return sha.hexdigest()


def _shapes(eng, lengths):
    layers = range(eng.S.NUM_LAYERS)
    lev = dict.fromkeys(eng.LEVERS, True)
    entries = eng.enumerate_shapes(layers, lengths, [], lev)
    entries += ba.enumerate_batch_shapes(eng, layers, [BATCH], lev, merge=True)
    return sorted({(c['unit'], c['shape']) for c in entries})


def _local_inputs(rm, root):
    """Use the actual input files and the runner's pinned CPU tolerance basis."""
    task = HERE.parent / 'task103'
    ru = rm.eng._load('t103_run_unit', str(root / 'runner/run_unit.py'))
    tol, _ = ru.load_tol(str(task / 'out/tol_qwen4_35b_a3b_fp8.json'), ru.TOL_SHA256_EXPECTED)
    path = task / 'inputs/inputs_manifest.json'
    if ru.sha256_file(path) != tol['basis']['inputs_manifest_sha256']:
        raise ValueError('local input manifest differs from the pinned tolerance basis')
    sets = json.loads(path.read_bytes())['sets']
    inputs = {}
    for name in ('S0', 'M0'):
        ids = rm.load_ids(str(path.parent), name)
        item = next(i for i in sets[name[0]]['inputs'] if i['name'] == name)
        if rm.ids_sha(ids) != item['ids_sha256'] or len(ids) != item['length']:
            raise ValueError(f'{name}: input differs from the pinned manifest')
        inputs[name] = ids
    return inputs


def _step(batch, rows, record):
    """Run the admission/migration API explicitly so every migration is checked."""
    from batch import s2

    tokens, active = [batch.eos] * BATCH, [False] * BATCH
    checks = []
    try:
        for r, row in zip(LIVE, rows, strict=True):
            req = s2.Request(row.name, row.ids[:-2], ba.ns(), 2)
            batch.reserve(r, req)
            record('prefill_start', row=r, name=row.name, length=len(req.ids))
            batch.begin(r, req.ids, row_cb=row.add)
            while batch.pending_chunks():
                piece = batch.prefill_slice(r)
                record('chunk', row=r, start=piece.p0, length=piece.n)
            record('migration_start', row=r)
            batch.finish(r, check_migration=True)
            checks.append(batch.last_admit['migration_check'])
            record('migrated', row=r, check=checks[-1])
            tokens[r], active[r] = row.ids[-2], True
        record('decode_start', active=active)
        logits = batch.decode_batch(tokens, active)
        record('decoded', **batch.last_step)
        for r, row in zip(LIVE, rows):
            row.add(len(row.ids) - 2, logits[r])
        return checks
    finally:
        for r in LIVE:
            if batch.pool.lease(r) is not None:
                batch.release(r)


def _check_step(batch, checks, lengths, tensors):
    step = batch.last_step
    if batch.steps != 1 or batch.busy() or batch.pool.free_tokens != batch.pool.total_tokens:
        raise ValueError('expected exactly one decode and complete release')
    base = 0
    for r, length, check in zip(LIVE, lengths, checks, strict=True):
        if not (check['pass'] is True and check['region'] == r and check['tensors'] == tensors > 0
                and check['base'] == step['bases'][r] == base and step['positions'][r] == length
                and step['scatter'][r] == base + 1 + length):
            raise ValueError(f'row {r}: migration or decode address mismatch')
        base += length + 2 + 1  # two output tokens and a private DUMMY
    for r in range(BATCH):
        if r not in LIVE and step['scatter'][r] != batch.pool.total_tokens + BATCH + 2 * r + 1:
            raise ValueError(f'row {r}: padding write outside scratch')


def _check_graph(expected, called, phases, plans):
    if set(expected) != set(called):
        raise ValueError(f'call shapes: missing={sorted(set(expected)-set(called))}, extra={sorted(set(called)-set(expected))}')
    graph = iter(p for p in phases if p['phase'] in ('prefill_chunk', 'decode'))

    def take(phase, **fields):
        event = next(graph, {})
        if (event.get('phase') != phase or event.get('static_collectives_match') is not True
                or any(event.get(k) != v for k, v in fields.items())):
            raise ValueError(f'missing or incorrect {phase} {fields}, or collective mismatch')
        return event

    positions = [0] * BATCH
    for r, chunks in zip(LIVE, plans, strict=True):
        for ci, (p0, n, padded) in enumerate(chunks):
            take('prefill_chunk', chunk=ci, p0=p0, n=n, P=padded)
            positions[r] += n
        # KV includes DUMMY; every block is dispatched once per attention layer.
        calls = {'MIG_KV:B4_r0': ATTN * (positions[r] // BLOCK + 1),
                 'MIG_CK:B4_r0': ATTN, 'MIG_GDN:B4_r0': 1}
        take('decode', op='migrate', region=r, batch=BATCH, pool=0, calls=calls)
    take('decode', op=None, batch=BATCH, pool=0, active=len(LIVE), pos=positions, ple_row_calls=len(LIVE))
    if next(graph, None) is not None:
        raise ValueError('extra graph phase')


def _memory(smi):
    devices = os.environ['JOB_NPU'].split(',')
    use_json, _ = smi.json_supported('status')
    cmd = [smi.SMI, 'status'] + (['--format', 'json'] if use_json else [])
    result, = smi.run_many([cmd], 10)
    if result['rc'] != 0:
        return {'error': result['err'][:240]}
    parse = smi.parse_status_json if use_json else smi.parse_status_table
    return parse(result['out'], devices)


@contextmanager
def _runtime(job, rm, record):
    cache = Path('/root/ksh/cache/t158') / job.name
    cache.mkdir(parents=True, exist_ok=False)
    failures = job / 'compile_failures'
    record('runtime_start', cache=str(cache))
    rt = rm.eng.Runtime(False, code_root=str(gates.ROOT), device='furiosa:0', cache_dir=str(cache), ensure=False,
                        failure_dir=str(failures), threads=gates.THREADS, log_path=str(job / 'phases.jsonl'))
    with closing(rt):
        yield rt
    if rt.new_failure_entries() or rt.exceptions:
        raise RuntimeError(f'compile failures={rt.new_failure_entries()}, exceptions={rt.exceptions}')


@contextmanager
def _model(rt, eng, record):
    from npu_backend import npu_scheduler

    layers = list(range(eng.S.NUM_LAYERS))
    with closing(eng.Engine(rt, layers, SDK, SNAPSHOT)) as engine:
        engine.load()
        if set(engine.w) != set(layers):
            raise ValueError('incomplete decoder layer load')
        record('model_loaded', layers=len(engine.w), rss_gib=rt.rss_gib())
        batch = npu_scheduler(engine).e
        record('pool_loaded', pool_bytes=batch.pool_bytes())
        yield engine, batch


def _run(job, rm, record):
    eng = rm.eng
    with _runtime(job, rm, record) as rt:
        smi = rt.ru.import_from_path('t158_smi', str(gates.ROOT / 'bench/smi_sampler.py'))
        rows = prepare(rt, gates.ROOT, rm)
        lengths = [len(row.ids) - 2 for row in rows]
        shapes = _shapes(eng, lengths)
        before = _memory(smi)
        record('load_start', prompts=lengths, expected=shapes, memory=before)
        with _model(rt, eng, record) as (engine, batch):
            allocated = _memory(smi)
            record('pool_memory', memory=allocated)
            checks = _step(batch, rows, record)
            _check_step(batch, checks, lengths, len(engine.residents))
            scores = {row.name: row.judge() for row in rows}
            record('cpu_comparison', scores=scores)
            called = sorted(key for key, k in rt.kerns.items() if k.ok)
            record('dispatch', called=called, exceptions=rt.exceptions, compile_failures=rt.new_failure_entries())
            _check_graph(shapes, called, rt.phases, [eng.S.plan_chunks(n) for n in lengths])
            result = dict(layers=engine.layers, migrations=checks, step=batch.last_step, scores=scores, calls=called,
                          memory=dict(before=before, pool=allocated, decoded=_memory(smi)), rss_gib=rt.rss_gib())
    result.update(compile_failures=rt.new_failure_entries(), exceptions=rt.exceptions)
    return result


def _recorder(path):
    def record(stage, **data):
        utc = datetime.now(timezone.utc).isoformat()
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(stage=stage, utc=utc, **data), allow_nan=False) + '\n')
        print(f'STAGE {stage} {utc}', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', type=Path, metavar='PINNED_98K_ROOT')
    mode.add_argument('--record-compile-failures', action='store_true')
    args = parser.parse_args()
    os.environ['T106_CS_SITES'] = CS_SITES
    source = gates.source_key()
    key = _runner_key(source)
    if args.plan:
        root = verify_root(args.plan)
        rm = _scoring(root)
        if source != json.loads((HERE / 'dynamic_cpu.json').read_text())['source']:
            raise ValueError('source differs from local CPU baseline')
        lengths = [len(ids) - 2 for ids in _local_inputs(rm, root).values()]
        shapes = _shapes(rm.eng, lengths)
        print(json.dumps(dict(mode='plan', source=source, runner=key, layers=rm.eng.S.NUM_LAYERS,
                              prompts=lengths, shape_count=len(shapes), shapes=shapes)))
        return
    if HERE != gates.TASK / 'revisions' / source or gates.BUNDLE != HERE:
        raise ValueError('run G3 from the pinned revision only')
    job = Path(os.environ['JOB_DIR'])
    _job(json.loads((job / 'meta.json').read_text()), os.environ, os.getpgrp())
    name = gates.gate_name('B4', key)
    if (gates.TASK / f'out/g3_{name}.json').exists():
        raise FileExistsError(f'preserve existing evidence: {name}')

    record = _recorder(job / 'g3.jsonl')

    from g3_prior import verify_priors
    record('preflight_start', source=source, runner=key)
    prior = verify_priors(gates.TASK, HERE, gates.HARNESS)
    record('preflight', prior=prior)
    details = dict(dynamic_source=source, prior=prior)
    try:
        rm = _scoring(verify_root(gates.ROOT))
        os.environ.update(dict.fromkeys(rm.eng.LEVERS, '1'))
        details['evidence'] = _run(job, rm, record)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        record('failed', error=error)
        gates.publish('g3', 'B4', key, dict(status='FAIL', error=error, **details))
        raise
    gates.publish('g3', 'B4', key, dict(status='PASS', **details))
    record('finished', name=name)


if __name__ == '__main__':
    main()
