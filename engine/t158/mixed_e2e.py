"""TASK-158 mixed B4 regression. The caller supplies the CPU reference scorer."""
from contextlib import ExitStack
import json

from batch import ba, s2
from npu_backend import DynamicNpuBackend
from reference import describe

_LENGTHS = {'F8': 98176, 'S0': 128, 'M0': 700}
_CASES = (('S0', 'F8'), ('M0', 'F8'), ('F8', 'S0'))  # admission order: rows 0, 3
_TAIL = 5  # last prefill prediction + four decode predictions; never feed the final target


def _idle(batch):
    pool = batch.pool
    if (batch.busy() or batch.staging is not None or pool.free_tokens != pool.total_tokens
            or any(pool.lease(r) is not None for r in range(batch.slots))):
        raise RuntimeError('mixed regression requires an empty batch and a fully released pool')


def _admit(batch, row, name, ids, base, cleanup, record):
    req = s2.Request(name, ids[:-_TAIL], ba.ns(), _TAIL)
    batch.reserve(row, req)
    cleanup.callback(batch.release, row)
    lease = batch.pool.lease(row)
    if lease.base != base or lease.tokens != len(ids):
        raise ValueError(f'{name}: unexpected reservation {lease}')
    info = dict(row=row, name=name, base=base, generation=lease.generation)
    record('prefill_start', **info, length=len(req.ids))
    batch.begin(row, req.ids)
    covered = chunks = 0
    while batch.pending_chunks():
        piece = batch.prefill_slice(row)
        if piece.p0 != covered or piece.n <= 0:
            raise ValueError(f'{name}: discontinuous prefill at {covered}')
        covered += piece.n
        chunks += 1
        record('chunk', **info, start=piece.p0, length=piece.n)
    if covered != len(req.ids):
        raise ValueError(f'{name}: prefill covered {covered} of {len(req.ids)}')
    record('migration_start', **info)
    logits, _ = batch.finish(row, check_migration=True)
    admit = batch.last_admit
    check = admit['migration_check']
    record('migrated', **info, check=check)
    if isinstance(batch.backend, DynamicNpuBackend):
        passed = (isinstance(check, dict) and check['pass'] is True and check['region'] == row
                  and check['base'] == base and check['tensors'] == len(batch.backend.e.residents) > 0)
    else:
        passed = check is True  # AttentionReplay checks the migrated KV and complete CK groups
    state = batch.rows[row].req
    if (not passed or admit['row'] != row or admit['base'] != base or admit['generation'] != lease.generation
            or state.rid != lease.generation or state.pos != covered or state.ids != req.ids):
        raise ValueError(f'{name}: invalid migration to row {row}')
    return dict(**info, chunks=chunks, migration=check, scores=[]), logits


def _score(entry, ids, position, logits, scorer, record):
    import torch

    name = entry['name']
    if (logits is None or not logits.numel() or logits.dtype != torch.float32
            or not torch.isfinite(logits).all()):
        raise ValueError(f'{name}: missing or invalid output at {position}')
    score = dict(position=position)
    if name == 'F8':
        score['digest'] = describe({'F8': logits.contiguous()})['F8']
    metrics = scorer(name, ids, position, logits)
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError(f'{name}: missing CPU metrics at {position}')
    json.dumps(metrics, allow_nan=False)
    score['metrics'] = metrics
    entry['scores'].append(score)
    record('scored', row=entry['row'], name=name, **score)


def _case(batch, ids, names, scorer, record):
    rows, steps = {}, []
    first = batch.steps
    active = [True, False, False, True]
    pool = batch.pool
    scratch = pool.total_tokens + batch.slots
    bases = (0, scratch + 2, scratch + 4, len(ids[names[0]]) + 1)
    try:
        with ExitStack() as cleanup:
            for row, name in zip((0, 3), names, strict=True):
                seq = ids[name]
                rows[name], logits = _admit(batch, row, name, seq, bases[row], cleanup, record)
                _score(rows[name], seq, len(seq) - _TAIL - 1, logits, scorer, record)
                del logits
            for i in range(_TAIL - 1):
                tokens, positions = [batch.eos] * batch.slots, [0] * batch.slots
                for name, entry in rows.items():
                    r = entry['row']
                    positions[r] = len(ids[name]) - _TAIL + i
                    tokens[r] = ids[name][positions[r]]
                record('decode_start', positions=positions, active=active)
                outputs = batch.decode_batch(tokens, active)
                step = batch.last_step
                record('decoded', **step)
                scatter = tuple(b + p + 1 for b, p in zip(bases, positions, strict=True))
                if (batch.steps != first + i + 1 or step['step'] != batch.steps or step['active'] != active
                        or step['positions'] != tuple(positions) or step['bases'] != bases or step['scatter'] != scatter):
                    raise ValueError(f'invalid mixed decode step or addresses at offset {i}')
                steps.append(step)
                for name, entry in rows.items():
                    r = entry['row']
                    state = batch.rows[r].req
                    if state.pos != positions[r] + 1 or state.ids[-1] != tokens[r]:
                        raise ValueError(f'{name}: teacher forcing did not advance at {positions[r]}')
                    _score(entry, ids[name], positions[r], outputs[r], scorer, record)
                del outputs
            for name, entry in rows.items():
                state = batch.rows[entry['row']].req
                if len(entry['scores']) != _TAIL or state.pos != len(state.ids) or state.pos != len(ids[name]) - 1:
                    raise ValueError(f'{name}: incomplete teacher-forced request')
                entry['final_pos'] = state.pos
    finally:
        _idle(batch)
        record('released', free_tokens=pool.free_tokens, steps=batch.steps - first)
    return dict(rows=rows, steps=steps)


def run_mixed(batch, ids: dict[str, list[int]], scorer, record) -> dict:
    """Run three serial admissions of pairs on one idle DynamicBatch; positions are zero-based."""
    lengths = {k: len(v) for k, v in ids.items()}
    if isinstance(batch.backend, DynamicNpuBackend):
        if lengths != _LENGTHS:
            raise ValueError(f'expected fixed regression lengths {_LENGTHS}')
    else:
        from replay import AttentionReplay
        if (not isinstance(batch.backend, AttentionReplay) or lengths.keys() != _LENGTHS.keys()
                or any(not _TAIL < n <= _LENGTHS[k] for k, n in lengths.items())):
            raise ValueError('only projected attention replay accepts reduced lengths')
    _idle(batch)
    start = batch.steps
    runs, bases = [], []
    for index, names in enumerate(_CASES):
        record('mixed_start', index=index, row0=names[0], row3=names[1])
        run = _case(batch, ids, names, scorer, record)
        target = run['rows']['F8']
        bases.append(target['base'])
        if index:
            baseline = runs[0]['rows']['F8']['scores']
            equal = [a['digest'] == b['digest'] for a, b in zip(baseline, target['scores'], strict=True)]
            run['f8_equal'] = equal
            record('f8_compare', index=index, bases=list(bases), equal=equal,
                   positions=[s['position'] for s in target['scores']])
            if index == 1 and (bases[0] == bases[1] or not all(equal)):
                raise ValueError(f'F8 same-row companion check failed: bases={bases}, equal={equal}')
        runs.append(run)
    entries = [entry for run in runs for entry in run['rows'].values()]
    return dict(runs=runs, f8_bases=bases, decode_steps=batch.steps - start, completed=len(entries),
                chunks=sum(e['chunks'] for e in entries), scored=sum(len(e['scores']) for e in entries))
