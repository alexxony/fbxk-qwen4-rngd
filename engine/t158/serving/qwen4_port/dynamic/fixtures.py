"""Mixed B4 decode fixture: the request order deliberately differs from KV order."""
from addresses import host_indices
from batch import ba
from geometry import TOTAL
from kv_pool import KVPool

POS = (98278, 32767, 4, 1)
BASES = (32785, 0, 32769, 32777)
SCATTER = tuple(base + pos + 1 for base, pos in zip(BASES, POS))


def indices():
    pool = KVPool(TOTAL)
    for row, tokens in ((1, 32768), (2, 7), (3, 7), (0, 98287)):
        pool.reserve(row, tokens)
    states = [ba.RowState(pool.lease(i).generation, p, [], None, None) for i, p in enumerate(POS)]
    bases = tuple(pool.base(i) for i in range(4))
    slots = tuple(pool.address(i, p) for i, p in enumerate(POS))
    if (bases, slots) != (BASES, SCATTER):
        raise ValueError('unexpected lease layout for mixed fixture')
    return host_indices(pool, POS, bases, slots, [True] * 4, states)
