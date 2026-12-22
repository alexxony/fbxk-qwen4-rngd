"""Static two-chip B4 call shapes and resident payloads, not a compile or device measurement."""
import argparse
import json
import os
import sys
from math import prod
from pathlib import Path

from batch import ba
from geometry import (A, ARENA, BATCH, BLOCK, BT, CONTEXT, DIX, GB, GC, GCAP, GDN, GP, GROUP,
                      MC, MS, NB, RE, TOTAL, dynamic_params, load_engine_module)
from npu_backend import RESET_SHAPES, zero_staging_source

CS_SITES = 'U12:decode,ATT:decode'
CHIPS = 2
ATTN = 10


def _prefill_cases(state):
    """One class per path and padded P. Only n and the coordinates vary inside a class."""
    cases = []
    prompts = {CONTEXT - 1}  # last admissible prompt with room for one token
    for start in (0, state.CHUNK):
        lo = 1
        for p in state.BUCKETS:
            for n in (lo, p):  # both padded and full, including the smallest tail
                length = start + n
                prompts.add(length)
                if state.plan_chunks(length)[-1] != (start, n, p):
                    raise ValueError(f'unexpected chunk at length {length}')
            case = {'path': 'sparse' if start else 'dense', 'P': p, 'n_range': [lo, p]}
            if start:
                # engine/engine.py:1341-1359: only U10 splits P2048; U11b always uses B256.
                t = min(1024, p)
                case['attention_layer_calls'] = {'U10': [f'P{t}'] * (p // t),
                                                 'U11b': [f'B{state.SUBCHUNK}'] * (p // state.SUBCHUNK)}
            else:
                case['attention_layer_calls'] = {'U11c': [f'P{p}']}
            cases.append(case)
            lo = p + 1
    return cases, sorted(prompts)


def _batch_calls(eng, layers, lev):
    # Only the call names come from the old batch path. Its per-row REGION_SLOTS,
    # RE, NS, GC and MAX_POS are still 32K even in the pinned 98K tree.
    calls = ba.enumerate_batch_shapes(eng, layers, [BATCH], lev, merge=True, device_reset=False)
    sel = eng.cs_select()
    for call in calls:
        group = call['unit']
        if group in ba.GROUP_UNITS:
            call['members'] = [{'unit': u, 'shape': ba.batch_shape(eng, lev, sel, u, BATCH)}
                               for u in ba.GROUP_UNITS[group]]
    return calls


def reset_calls(eng):
    """The U22D programs every device reset calls (DEC-094 L1), by the base enumerator's own rule."""
    # batch_engine_a.py:707-708 adds them whatever the pool sizes; without a size nothing else is listed.
    lev = dict.fromkeys(eng.LEVERS, True)
    calls = ba.enumerate_batch_shapes(eng, range(eng.S.NUM_LAYERS), [], lev, merge=True, device_reset=True)
    if {(c['unit'], c['shape']) for c in calls} != {('U22D', shape) for shape in RESET_SHAPES}:
        raise ValueError(f'unexpected device reset programs: {calls}')
    return calls


def _dynamic_units(batch):
    # A member is built for layout and the merged program, not a standalone dispatch.
    names = {c['unit']: c['shape'] for c in batch}
    names.update((m['unit'], m['shape']) for c in batch for m in c.get('members', ()))
    return {u: {'shape': names[u], 'params': p} for u, p in dynamic_params().items()}


def _census(eng, device_reset=False):
    s = eng.S
    if (s.NB, s.RE, s.GCAP, s.MC, s.A_PAD, eng.NUM_CHIPS) != (RE, RE, GCAP, MS, A, CHIPS):
        raise ValueError('expected the two-chip 98K staging geometry')
    layers = range(s.NUM_LAYERS)
    cases, prompts = _prefill_cases(s)
    lev = dict.fromkeys(eng.LEVERS, True)
    prefill = eng.enumerate_shapes(layers, prompts, [], lev)
    batch = _batch_calls(eng, layers, lev)
    attention = {(u, shape) for case in cases for u, shapes in case['attention_layer_calls'].items() for shape in shapes}
    if attention != {(c['unit'], c['shape']) for c in prefill if c['unit'] in ('U10', 'U11b', 'U11c')}:
        raise ValueError('prefill attention calls disagree with the pinned enumerator')
    calls = {'prefill': prefill, 'decode': [c for c in batch if not c['unit'].startswith('MIG_')],
             'migration': [c for c in batch if c['unit'].startswith('MIG_')]}
    reset = {}
    if device_reset:
        # Static only: the kernel module itself needs the SDK. Coverage rule: batch_engine_a.py:1032-1040.
        zero_staging_source(Path(eng.__file__).resolve().parents[1] / 'kernels')
        calls['reset'] = reset_calls(eng)
        attention = sum(map(s.is_attention, layers))
        gdn = int(attention < s.NUM_LAYERS)
        reset['reset'] = {'params': RESET_SHAPES, 'calls_per_reset': {'kv': attention, 'ck': attention, 'gdn_hv': gdn},
                          'residents': 4 * attention + 2 * gdn}
    counts = {phase: len(items) for phase, items in calls.items()}
    counts['unique'] = len({(c['unit'], c['shape']) for items in calls.values() for c in items})
    return {
        'config': dict(chips=CHIPS, B=BATCH, context=CONTEXT, total_tokens=TOTAL, merge=True, device_reset=device_reset,
                       on14=list(lev), T106_CS_SITES=CS_SITES),
        'prefill_classes': cases, 'prompt_witnesses': prompts,
        'staging': dict(Nb=s.NB, Re=s.RE, Gcap=s.GCAP, Mc=s.MC, A=s.A_PAD, Gb=GB), **reset,
        'calls': calls, 'distinct_call_shapes': counts, 'dynamic_units': _dynamic_units(batch),
        'decode_state': dict(Nb=NB, Re=RE, Gcap=GCAP, Gp=GP, Bt=BT, Mc=MC),
        'migration': {
            'row': 'runtime destination indices; r0 is the only shape for all rows',
            'MIG_KV': f'per attention layer: ceil((valid+1)/{BLOCK}) calls, src/dst i32[{BLOCK}], pad into [{ARENA},{NB})',
            'MIG_CK': f'per attention layer: one call, ck/tail dst i32[{GC}]/i32[{GROUP}]',
            'MIG_GDN': f'per request: one call, src/dst i32[{GDN}]',
        },
    }


def _tensor(shape, copies=1, *, dtype='bf16', shard=None):
    elements = prod(shape) * copies
    size = elements * {'fp8': 1, 'bf16': 2, 'f32': 4}[dtype]
    return dict(shape=shape, copies=copies, dtype=dtype, layout=f'shard {shard}' if shard else 'replicated',
                elements=elements, logical_bytes=size, per_chip_bytes=size // CHIPS if shard else size)


def _sum(rows):
    return {key: sum(row[key] for row in rows) for key in ('elements', 'logical_bytes', 'per_chip_bytes')}


def _kv(slots):
    return _tensor([slots, 1, 2, 256], 2 * ATTN, shard='Hkv')  # K and V for each attention layer


def _state(nb, ck, tail, mc):
    # engine/engine.py:1070-1083, batch_engine_a.py:976-985. The GDN pair is shared across layers.
    return {'kv': _kv(nb), 'ck': _tensor([ck, DIX], ATTN), 'tail': _tensor([tail, DIX], ATTN),
            'ssm': _tensor([mc, 32, 128, 128], dtype='f32', shard='Hv'), 'conv': _tensor([mc, 3, 8192])}


def _weights():
    """One Engine.load, no MTP. Group transposed matrices of equal size by element count."""
    # Pinned engine/engine.py:1006-1068; kernels/bf16_variants.py:1120-1142,1154-1178.
    layers = ATTN + GDN
    d = 2048
    return {
        'lm_head': _tensor([248320, d], shard='V'),
        'experts': _tensor([256, 512, d], 3 * layers, dtype='fp8', shard='FGroup'),
        'scales': _tensor([256, 4, 16], 3 * layers, shard='FGroup'),
        'shared_experts': _tensor([512, d], 3 * layers, shard='FGroup'),
        'router': _tensor([256, d], layers), 'shared_gate': _tensor([1, d], layers),
        'qkv': _tensor([9216, d], ATTN, shard='FusedQKV'), 'qk_norm': _tensor([256], 2 * ATTN),
        'full_out': _tensor([d, 4096], ATTN, shard='Dq'),
        'qkvz': _tensor([12288, d], GDN, shard='QKVZ'), 'ba': _tensor([2, 32, d], GDN, shard='Hv'),
        'a_log_dt_bias': _tensor([32], 2 * GDN, shard='Hv'), 'lin_norm': _tensor([128], GDN),
        'lin_out': _tensor([d, 4096], GDN, shard='Dv'),
        # sdk_units.py:451; indexer.py:243-246; hc.py:135-138,209-211; ple.py:143-148.
        'conv': _tensor([8192, 4], GDN), 'index_qk': _tensor([5, DIX, d], ATTN),
        'index_norm': _tensor([DIX], 2 * ATTN),
        'hc_norm': _tensor([4, d], 2 * layers + 1), 'hc_down_up': _tensor([256, 8192], 2 * (2 * layers + 1)),
        'hc_inject': _tensor([4, 8192], 2 * layers),
        'ple_key': _tensor([4, d, d]), 'ple_value': _tensor([d, d]),
        'ple_norm': _tensor([4, d], 3), 'ple_conv': _tensor([8192, 4]),
    }


def memory_budget():
    staging = _state(RE, GC, GROUP, MS)
    decode = _state(NB, GP, BT, MC)
    weights = _weights()
    rope = _tensor([RE, 32, 2, 2])  # one shared table, engine/engine.py:1016-1019
    state = _sum([*staging.values(), *decode.values()])
    weight = _sum(weights.values())
    return {
        'basis': 'Static payload lower bound under stated layouts. CK assumed replicated for U10/U10b broadcast reads.',
        'excluded': 'Host embeddings, n-grams, transient PLE state, alignment, programs, workspace and compiler RSS; measure separately.',
        'staging': staging, 'decode': decode,
        'included_in_decode_kv': {'tokens': _kv(TOTAL), 'dummy': _kv(BATCH),
                                  'inactive_scratch': _kv(ARENA - TOTAL - BATCH), 'migration_scratch': _kv(BLOCK)},
        'weights': weights, 'rope': rope,
        'totals': {'staging': _sum(staging.values()), 'decode': _sum(decode.values()), 'state': state,
                   'weights': weight, 'resident_lower_bound': _sum([state, weight, rope])},
    }


def build_plan(code_root, device_reset=False):
    # Standalone census: do not replace the state module of another serving root.
    old_sites = os.environ.get('T106_CS_SITES')
    old_flag = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        os.environ['T106_CS_SITES'] = CS_SITES
        eng = load_engine_module(code_root)
        return {**_census(eng, device_reset), 'memory': memory_budget()}
    finally:
        sys.dont_write_bytecode = old_flag
        if old_sites is None:
            os.environ.pop('T106_CS_SITES', None)
        else:
            os.environ['T106_CS_SITES'] = old_sites


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--device-reset', action='store_true', help='include the DEC-094 L1 U22D programs')
    args = parser.parse_args()
    try:
        report = build_plan(args.code_root, args.device_reset)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
