"""Opt-in 98K staging -> one leased B4 decode pool. Never load a second serving root."""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from addresses import host_indices
from batch import DynamicBatch, DynamicScheduler, ba
from geometry import ARENA, BATCH, CONTEXT, GCAP, MS, NB, RE, TOTAL, dynamic_params, verify_root
from kv_pool import KVPool
from migration import ck_indices, gdn_indices, kv_blocks

# DEC-094 L1: the U22D programs zero the 98K staging state, never the leased pool.
# Kernel order of batch_engine_a.py:1030. kernels/zero_staging.py is outside
# geometry._SEAL, so its bytes are pinned here.
RESET_SHAPES = {'kv': {'Nb': RE}, 'ck': {'Gcap': GCAP}, 'gdn_hv': {'Mc': MS}}
_ZERO_STAGING = '7069a7bb9ed1e918b14fa1732e61caea0a80cfdb36a0dbd71c9491f5cf837223'


def zero_staging_source(kernels):
    path = Path(kernels).resolve() / 'zero_staging.py'
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != _ZERO_STAGING:
        raise ValueError(f'{path}: not the pinned U22D source')
    return path


def _zero_staging(spec):
    """Load U22D next to the engine's own kernels: its shapes come from that tree's sdk_units."""
    path = zero_staging_source(Path(spec.__file__).parent)
    module = spec.load_kernel_module('zero_staging')
    if Path(module.__file__).resolve() != path:
        raise ImportError(f'mixed serving roots: {module.__file__} != {path}')
    shapes = {s.name: s.params for s in module.UNITS['U22D'].shapes}
    if shapes.keys() != RESET_SHAPES.keys() or any(
            shapes[name].get(axis) != size for name, params in RESET_SHAPES.items() for axis, size in params.items()):
        raise RuntimeError(f'expected the 98K U22D shapes, got {shapes}')
    return module


@dataclass(frozen=True)
class _Binding:
    """BKern build interface only: the old fixed-region runner references do not apply."""
    original: object
    shapes: tuple
    build: object

    @property
    def kind(self):
        return self.original.kind

    def collectives_for(self, name):
        return self.original.collectives_for(name)


def _bindings(backend, spec):
    import indexer_tcl
    import migration_tcl

    result = {}
    builders = {'U10b': indexer_tcl.build_u10b, 'MIG_KV': migration_tcl.build_kv,
                'MIG_CK': migration_tcl.build_ck, 'MIG_GDN': migration_tcl.build_gdn}
    for unit, params in dynamic_params().items():
        original = ba.NpuBackend._spec(backend, unit)
        name = 'B4_r0' if unit.startswith('MIG_') else backend.shape(unit, BATCH)
        result[unit] = _Binding(original, (spec.Shape(name, params),), builders.get(unit, original.build))
    return result


def _check_engine(engine):
    if engine.req is not None:
        raise RuntimeError('cannot attach dynamic staging to an engine with a live request')
    rt = engine.rt
    root = verify_root(rt.code_root)
    eng = sys.modules[type(engine).__module__]
    spec = sys.modules['spec']
    if type(engine) is not eng.Engine or not engine.residents or engine.inject is not None:
        raise RuntimeError('load the 98K Engine first, without layer injection')
    modules = [(eng, 'engine/engine.py'), (eng.S, 'engine/state.py'), (rt.ru, 'runner/run_unit.py'),
               (spec, 'kernels/spec.py'), *((mod, f'kernels/{name}.py') for name, mod in rt.mods.items())]
    if engine.ngram is not None:
        modules.append((sys.modules[type(engine.ngram).__module__], 'host/ngram_host.py'))
    for mod, path in modules:
        if Path(mod.__file__).resolve() != root / path:
            raise ImportError(f'mixed serving roots: {mod.__file__} != {root / path}')
    if (eng.S.NB, eng.S.RE, eng.S.GCAP) != (RE, RE, GCAP) or eng.OWN_MODULE['U10'] != 'indexer_wide':
        raise RuntimeError('expected wide 98K staging')
    sites = {u: frozenset({'decode'}) for u in ('U12', 'U11a', 'U11c')}
    if not all(rt.lev[name] for name in eng.LEVERS) or rt.cs_sel != sites:
        raise RuntimeError('expected on14 with U12:decode,ATT:decode')
    if any(shape.startswith('B4') for _, shape in rt.kerns):
        raise RuntimeError('dynamic B4 needs a runtime without previous batch kernels')
    return eng, spec


class DynamicNpuBackend(ba.NpuBackend):
    def __init__(self, engine, pool, lite_staging=False, device_reset=False):
        # The fixed backend constructor is sealed to the 32K engine. Bind the
        # separately pinned 98K source and retain its own state / kernel modules.
        # lite_staging / device_reset: DEC-094 L0 / L1 with the base semantics;
        # reset_staging and _device_reset are inherited, so coverage is checked there.
        eng, spec = _check_engine(engine)
        if (pool.total_tokens, pool.slots, pool.max_context, pool.physical_size) != (TOTAL, BATCH, CONTEXT, ARENA):
            raise ValueError('allocator and compiled B4 shapes differ')
        self.pool, self._staged = pool, None
        self.eng, self.e, self.rt, self.torch, self.S = eng, engine, engine.rt, engine.rt.torch, eng.S
        self.eos, self.merge, self.sizes = eng.S.EOS, True, (BATCH,)
        self.IB, self.BU, self.BG = (spec.load_kernel_module(n) for n in ('indexer_batch', 'batch_units', 'batch_groups'))
        self.lite, self.device_reset = bool(lite_staging), bool(device_reset)
        if self.lite and Path(ba._sp().__file__).resolve() != Path(ba.__file__).resolve().with_name('staging_split.py'):
            raise ImportError('staging_split must be the copy next to batch_engine_a')
        if self.device_reset:
            # As in the base backend, a process without the option meets no new module or program.
            self.ZS = _zero_staging(spec)
        self.BKern, self.BGroupKern = ba._kern_classes(eng)
        self._bindings = _bindings(self, spec)
        if any(sys.modules.get(f't103_kernel_{n}') is not m for n, m in self.rt.mods.items()):
            raise ImportError('kernel module was replaced during batch registration')
        self.layers_attn = [l for l in engine.layers if self.S.is_attention(l)]
        self.has_gdn = len(self.layers_attn) < len(engine.layers)
        self._const = {}
        self.pools = [self._make_pool(0, BATCH)]

    def _spec(self, unit):
        # U22D has no dynamic binding: the base returns ZS.UNITS, checked against RESET_SHAPES at load.
        if unit in self._bindings:
            return self._bindings[unit]
        return super()._spec(unit)

    def _make_pool(self, i, B):
        p = ba.Pool(i, B)
        torch = self.torch

        def resident(unit, arg, shape, name, dtype=torch.bfloat16):
            r = self.kern(unit, B).resident(arg, torch.zeros(shape, dtype=dtype), f'pool{i}.{name}')
            p.residents.append(r)
            return r

        with self.rt.phase('load_pool', pool=i, B=B):
            for l in self.layers_attn:
                p.kv[l] = (resident('U8', 6, (NB, 1, 2, 256), f'L{l}.k'),
                           resident('U8', 7, (NB, 1, 2, 256), f'L{l}.v'))
                p.tail[l] = resident('U9b', 9, (B * 4, 128), f'L{l}.tail')
                p.ck[l] = resident('U9b', 10, (B * (GCAP + 1), 128), f'L{l}.ck')
            if self.has_gdn:
                mc = self.BU.gdn_pool_size(B)
                p.ssm = resident('U5', 4, (mc, 32, 128, 128), 'ssm', torch.float32)
                p.conv = resident('U5', 5, (mc, 3, 8192), 'conv')
        return p

    def bind(self, req, lease):
        if (self._staged is not None or self.pool.lease(lease.row) is not lease
                or len(req.ids) + req.max_tokens != lease.tokens):
            raise RuntimeError('staging reservation mismatch')
        self._staged = lease
        self._prompt = req.ids.copy()
        self._covered = 0
        self._completed = False

    def _check_chunk(self, ids, ci, ch):
        if (self._staged is None or self._prompt is None or (ci == 0) != (self._covered == 0)
                or ch.p0 != self._covered or not 0 < ch.n <= len(self._prompt) - ch.p0
                or len(ids) != len(self._prompt)):
            raise RuntimeError('prefill must cover the reserved prompt in order')

    def prefill_chunk(self, ids, ci, ch, row_cb=None):
        self._check_chunk(ids, ci, ch)
        result = super().prefill_chunk(self._prompt, ci, ch, row_cb)
        self._covered += ch.n
        return result

    def prefill_piece(self, ids, pc, row_cb=None):
        self._check_chunk(ids, pc.ci, pc.ch)
        result = super().prefill_piece(self._prompt, pc, row_cb)
        if pc.kind == 'layers' and pc.last:
            self._covered += pc.ch.n
        return result

    def prefill_end(self, ids):
        # The base staging_end sets pos from len(ids), not from work performed.
        if (self._staged is None or self._prompt is None or self._covered != len(self._prompt)
                or ids != self._prompt):
            raise RuntimeError('incomplete or mismatched reserved prefill')
        state = super().prefill_end(ids)
        self._completed = True
        self._prompt = None
        return state

    def release(self, lease):
        if self._staged is lease:
            self._staged = self._stage_req = self._prompt = self._drv = None
        p = self.pools[0]
        p.memo_key, p.memo = None, {}

    def decode(self, inputs, positions, bases, scatter, active, reqs):
        # step() normally caches by position/activity only. Never inherit a
        # previous lease's device addresses when the same positions recur.
        hi = host_indices(self.pool, positions, bases, scatter, active, reqs)
        p = self.pools[0]
        p.memo_key, p.memo = (tuple(positions), tuple(active)), {'hi': hi}
        return super().step(0, inputs, positions, active, reqs)

    def _check_ranges(self, lease, valid):
        """CPU oracle: before/after hashes of the destination and both untouched sides."""
        p, st, row = self.pools[0], self.e.st, lease.row
        for layer in self.layers_attn:
            for src, dst in zip(st['kv'][layer], p.kv[layer]):
                yield src, dst, 0, lease.base, valid + 1, ARENA
            yield st['ck'][layer], p.ck[layer], 0, row * (GCAP + 1), GCAP + 1, BATCH * (GCAP + 1)
            yield st['tail'][layer], p.tail[layer], 0, row * 4, 4, BATCH * 4
        if self.has_gdn:
            for key in ('ssm', 'conv'):
                yield st[key], getattr(p, key), 1, 1 + row * 30, 30, 1 + BATCH * 30

    def _digests(self, lease, valid, before):
        sha = self.BG.region_sha
        for src, dst, start, lo, size, end in self._check_ranges(lease, valid):
            t = self.rt.to_host(dst.t)
            target = sha(self.rt.to_host(src.t), start, start + size) if before else sha(t, lo, lo + size)
            yield dst.name, (target, sha(t, 0, lo), sha(t, lo + size, end))
            del t

    def migrate(self, lease, valid, check=False):
        row = lease.row
        if (self.pool.lease(row) is not lease or self._staged is not lease or not self._completed
                or type(valid) is not int or valid != self._covered or not 0 < valid < lease.tokens
                or self._stage_req is not None or self.e.req is not None):
            raise RuntimeError('migration needs the completed prefill for this reservation')
        # Once a device write starts, a failed migration also requires a fresh prefill.
        self._completed = False
        st, p = self.e.st, self.pools[0]

        def indices(kernel, pair):
            return tuple(kernel.place_host(i, self.torch.tensor(v, dtype=self.torch.int32))
                         for i, v in enumerate(pair, 4))

        with self.rt.phase('decode', op='migrate', batch=BATCH, pool=0, region=row) as ph:
            if check:
                expected = dict(self._digests(lease, valid, True))
            if self.layers_attn:
                kv = self.kern('MIG_KV', BATCH, 'B4_r0')
                for pair in kv_blocks(lease.base, valid):
                    idx = indices(kv, pair)
                    for l in self.layers_attn:
                        kv(*st['kv'][l], *p.kv[l], *idx)
                ck = self.kern('MIG_CK', BATCH, 'B4_r0')
                idx = indices(ck, ck_indices(row))
                for l in self.layers_attn:
                    ck(st['ck'][l], st['tail'][l], p.ck[l], p.tail[l], *idx)
            if self.has_gdn:
                gdn = self.kern('MIG_GDN', BATCH, 'B4_r0')
                gdn(st['ssm'], st['conv'], p.ssm, p.conv, *indices(gdn, gdn_indices(row)))
            ph.info['expected_static_collectives'] = 0
            ph.info['static_collectives_match'] = ph.explicit_collectives == 0
            self._staged = None
            if check:
                failed = [name for name, got in self._digests(lease, valid, False) if expected[name] != got]
                if failed:
                    raise ValueError(f'migration mismatch: {failed}')
                return {'pass': True, 'region': row, 'base': lease.base, 'tensors': len(expected)}


def npu_scheduler(engine, lite_staging=False, device_reset=False, **options):
    """Use a loaded 98K engine as the sole staging stream and owner of shared weights."""
    pool = KVPool(TOTAL, BATCH, CONTEXT)
    backend = DynamicNpuBackend(engine, pool, lite_staging, device_reset)
    return DynamicScheduler(DynamicBatch(backend, pool), **options)
