"""TASK-158 local shape census and deterministic DynamicBatch warm-up, not a gate.

--plan takes the pinned code_c98w5 directory. Orders are host actions, not SDK
registrations. Only verify() after real traffic compares the latter to a fill.

With device_reset (DEC-094 L1) the host actions are the same. The first begin
runs the first reset of the process, so U22D kv, ck, gdn_hv are the first three
programs after pool creation (batch_engine_a.py:1030-1037). The admitted prompt
is reset again right after its migration, which replaces the final reset action
(warmup_a.py:128-131).
"""
import argparse
from bisect import bisect_left
import json
import os
from pathlib import Path

import g3_dynamic as g3
from batch import DynamicBatch, s2
from geometry import BATCH, BLOCK, CONTEXT
from mixed_e2e import _CASES, _LENGTHS, _TAIL
from npu_backend import DynamicNpuBackend
import plan
import warmup_a as original


_LAYOUT = (BATCH,)


def _exhaustive(state):
    """Compare every actual chunk to independent fixed-stride, right-padding arithmetic.

    engine.py:957-960 keys prefill only by (P, first). Once two full chunks
    precede a tail, more full chunks repeat the same sparse P2048 dispatches.
    Keep a witness for each distinct prefix regime and terminal bucket.
    """
    witnesses, tails, blocks = {}, {}, set()
    expected = []
    for length in range(1, CONTEXT):
        depth, remainder = divmod(length - 1, state.CHUNK)
        n = remainder + 1
        padded = state.BUCKETS[bisect_left(state.BUCKETS, n)]
        tail = (depth * state.CHUNK, n, padded)
        if n == 1:
            expected.append(tail)
        else:
            expected[-1] = tail
        chunks = state.plan_chunks(length)
        if chunks != expected:
            raise ValueError(f'chunk or padding mismatch at length {length}: {chunks}')
        witnesses.setdefault((min(depth, 2), padded), length)
        key = ('sparse' if depth else 'dense', padded)
        if key not in tails:
            tails[key] = dict(path=key[0], P=padded, first_length=length, count=0,
                              n_range=[n, n], full=0)
        t = tails[key]
        t['count'] += 1
        t['full'] += n == padded
        t['last_length'] = length
        t['n_range'][1] = max(t['n_range'][1], n)
        blocks.add(length // BLOCK + 1)  # include staging DUMMY
    return dict(lengths_checked=sum(t['count'] for t in tails.values()),
                witnesses=list(witnesses.values()), tails=list(tails.values()), kv_blocks=sorted(blocks))


def _compare(eng, actions, every, classes, reset):
    lengths = [a[1] for a in actions if a[0] in ('prefill', 'admit')]
    actual = set(g3._shapes(eng, lengths)) | reset  # every order begins an admission, and each begin can reset
    seen = set(original.chunk_classes(eng.S, lengths))
    return dict(order=actions, prompts=lengths, shape_count=len(actual),
                missing=sorted(every - actual), extra=sorted(actual - every),
                missing_classes=sorted(classes - seen), extra_classes=sorted(seen - classes),
                same_host_order=actions == original.plan(_LAYOUT))


def _pair(rows, lengths, steps, release_order):
    # Admission order can differ from active mask order and cleanup order.
    return ([('admit', length, row) for row, length in zip(rows, lengths, strict=True)]
            + [('step', tuple(sorted(rows)))] * steps + [('release', release_order)])


def census(eng, short_lengths, device_reset=False):
    inventory = plan._census(eng, device_reset)
    reset = {(c['unit'], c['shape']) for c in inventory['calls'].get('reset', ())}
    legal = _exhaustive(eng.S)
    every = set(g3._shapes(eng, legal['witnesses'])) | reset
    classes = set(original.chunk_classes(eng.S, legal['witnesses']))
    representative = {(c['unit'], c['shape']) for phase in inventory['calls'].values() for c in phase}
    ranges = lambda rows: {(t['path'], t['P']): t['n_range'] for t in rows}
    if (ranges(legal['tails']) != ranges(inventory['prefill_classes']) or every != representative
            or classes != set(original.chunk_classes(eng.S, inventory['prompt_witnesses']))):
        raise ValueError('legal length census differs from dynamic/plan.py representatives')
    if short_lengths != {k: _LENGTHS[k] for k in ('S0', 'M0')}:
        raise ValueError('G3 and mixed short input lengths differ')
    g3_order = _pair(g3.LIVE, (short_lengths[k] - 2 for k in ('S0', 'M0')), 1, g3.LIVE)
    mixed_order = []
    for pair in _CASES:
        # mixed_e2e._case uses ExitStack: the last admission releases first.
        mixed_order.extend(_pair((0, 3), (_LENGTHS[k] - _TAIL for k in pair), _TAIL - 1, (3, 0)))
    orders = dict(g3=g3_order, mixed=mixed_order, warmup=original.plan(_LAYOUT))
    return dict(mode='plan', sdk_op_order=None, config=inventory['config'], legal=legal,
                representative_prompts=inventory['prompt_witnesses'], chunk_classes=sorted(classes),
                dynamic_units=inventory['dynamic_units'], batch_calls=inventory['calls']['decode'] + inventory['calls']['migration'],
                shape_count=len(every), shapes=sorted(every), original_order=original.plan(_LAYOUT),
                **{k: _compare(eng, order, every, classes, reset) for k, order in orders.items()})


def _prefill(batch, op, length, row):
    # One output consumes no decode input. The admitted request needs two
    # outputs so its one teacher token can be written inside the reservation.
    req = s2.Request(length, original.warm_ids(length), 0, 2 if op == 'admit' else 1)
    batch.reserve(row, req)
    lease = batch.pool.lease(row)
    batch.begin(row, req.ids)
    chunks = []
    while batch.pending_chunks():
        s = batch.prefill_slice(row)
        chunks.append([s.chunk, s.P, s.p0, s.n])
    call = dict(op=op, L=length, row=row, chunks=chunks, base=lease.base,
                generation=lease.generation, reserved=lease.tokens)
    if op == 'admit':
        batch.finish(row)
        admit = batch.last_admit
        call.update(pool=admit['pool'], region=admit['region'])
        call.update({k: admit[k] for k in ('post_reset', 'post_reset_error') if k in admit})
    else:
        batch.release(row)  # also aborts staging and clears the backend binding
    return call


def warmup(batch):
    """Use the original B4 actions immediately after load. Replay trace IDs are prompt lengths."""
    if (not isinstance(batch, DynamicBatch) or batch.sizes != _LAYOUT or batch.split
            or batch.busy() or batch.staging is not None or batch.pre_reset is not None or batch.steps
            or batch.pool.free_tokens != batch.pool.total_tokens):
        raise RuntimeError('warmup requires a fresh, unreserved DynamicBatch')
    device = isinstance(batch.backend, DynamicNpuBackend)
    if device:
        state = batch.backend.S
    else:
        from replay import AttentionReplay, state
        if not isinstance(batch.backend, AttentionReplay):
            raise TypeError('expected dynamic NPU or projected attention replay')
    before = original.snapshot(batch) if device else None
    calls = []
    try:
        for op, *args in original.plan(_LAYOUT):
            if op in ('prefill', 'admit'):
                call = _prefill(batch, op, *args)
            elif op == 'step':
                rows, = args
                active = [i in rows for i in range(batch.slots)]
                batch.decode_batch([original.WARM_TOKEN if live else batch.eos for live in active], active)
                call = dict(op=op, rows=list(rows), pools=[p['pool'] for p in batch.last_step['pools'] if p['ran']])
            elif op == 'release':
                rows, = args
                for row in rows:
                    batch.release(row)
                call = dict(op=op, rows=list(rows))
            elif op == 'reset':
                call = dict(op=op)
                if batch.pre_reset is None:
                    batch.reset_ahead()
                else:
                    call['skipped'] = 'staging already reset by the device reset of the last migration'
            else:
                raise ValueError(f'unexpected warmup action {op}')
            calls.append(call)
    finally:
        # The batch was empty on entry. Includes pending/bind, staged and live failures.
        for row in range(batch.slots):
            if batch.pool.lease(row) is not None:
                batch.release(row)
    classes = sorted({(p, start == 0) for c in calls for _, p, start, _ in c.get('chunks', ())})
    result = dict(scope='dynamic_b4' if device else 'attention_replay', calls=calls, sizes=list(batch.sizes),
                  prompts=[c['L'] for c in calls if 'L' in c], chunk_classes=classes,
                  classes_complete=set(classes) == {(p, first) for p in state.BUCKETS for first in (True, False)},
                  before=before, after=original.snapshot(batch) if device else None, end=None)
    if batch.device_reset:  # key absent when off, as warmup_a.py:139-140
        result['device_reset'] = True
    return result


def verify(batch, record, fill_record):
    """Call after traffic, not at warm-up exit. CPU replay has no SDK evidence."""
    if (not isinstance(batch.backend, DynamicNpuBackend)
            or any(r.get('scope') != 'dynamic_b4' for r in (record, fill_record))):
        raise ValueError('SDK verification requires two dynamic NPU warm-ups')
    original.mark_end(record, batch)
    return original.verify(record, fill_record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True, metavar='PINNED_98K_ROOT')
    parser.add_argument('--device-reset', action='store_true', help='include the DEC-094 L1 U22D programs')
    args = parser.parse_args()
    root = g3.verify_root(args.plan)
    source = g3.gates.source_key()
    if source != json.loads((g3.HERE / 'dynamic_cpu.json').read_bytes())['source']:
        raise ValueError('source differs from local CPU baseline')
    os.environ['T106_CS_SITES'] = plan.CS_SITES
    rm = g3._scoring(root)
    short = {k: len(v) for k, v in g3._local_inputs(rm, root).items()}
    print(json.dumps(dict(source=source, **census(rm.eng, short, args.device_reset))))


if __name__ == '__main__':
    main()
