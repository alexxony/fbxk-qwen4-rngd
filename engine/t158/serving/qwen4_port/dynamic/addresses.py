"""Per-step dynamic U8, U9b and U10b operands. CK and tail stay row-private."""
from geometry import BATCH, CONTEXT, GCAP


def host_indices(pool, positions, bases, scatter, active, reqs):
    import torch

    if any(len(x) != BATCH for x in (positions, bases, scatter, active, reqs)):
        raise ValueError('expected exactly four decode rows')
    slots, groups, tails, counts = [], [], [], []
    for row, (pos, base, dst, live, req) in enumerate(zip(positions, bases, scatter, active, reqs)):
        if live:
            lease = pool.lease(row)
            if lease is None or req is None or req.rid != lease.generation or req.pos != pos:
                raise RuntimeError(f'stale decode state for row {row}')
        elif req is not None or pos != 0:
            raise ValueError('padding must use position zero and no decode state')
        if not 0 <= pos < CONTEXT or base != pool.base(row, live) or dst != pool.address(row, pos, live):
            raise ValueError(f'invalid dynamic KV address at row {row}')
        group, offset = divmod(pos, 4)
        slots.append(4 * row + offset)
        groups.append((GCAP + 1) * row + group)
        # The last group of the local window is all zero. Reset a completed tail.
        start = 4 * (BATCH if offset == 3 else row)
        tails.extend(range(start, start + 4))
        counts.append(pos + 1)
    groups.append(BATCH * (GCAP + 1) - 1)  # extra zero group -> final trash row

    def i32(values):
        return torch.tensor(values, dtype=torch.int32)

    queries = i32(counts)
    complete = queries // 4
    return {'slot_idx': i32(slots), 'group_idx': i32(groups), 'tail_idx': i32(tails),
            'complete': complete, 'complete4': complete * 4, 'query_counts': queries,
            'slot_base': i32(bases), 'kv_scatter_index': i32(scatter)}
