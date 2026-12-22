"""Host index vectors for the mixed B4 migration kernels. No SDK dependency."""
from collections.abc import Iterator, Sequence
from itertools import repeat

from geometry import ARENA, BATCH, BLOCK, CONTEXT, GCAP, TOTAL

_GROUP = 4
_GDN_LAYERS = 30


def kv_blocks(base: int, valid: int) -> Iterator[tuple[Sequence[int], Sequence[int]]]:
    """Copy staging DUMMY and valid tokens. The caller owns the lease at base."""
    if type(valid) is not int or not 0 <= valid <= CONTEXT:
        raise ValueError(f"invalid KV migration length: {valid}")
    # The last two slots per row in KVPool.physical_size belong to inactive decode.
    if type(base) is not int or base < 0 or base + valid >= TOTAL + BATCH:
        raise ValueError(f"KV migration outside reservation arena: {base=}, {valid=}")

    count = valid + 1
    for start in range(0, count, BLOCK):
        stop = min(start + BLOCK, count)
        src = range(start, stop)
        dst = range(base + start, base + stop)
        pad = BLOCK - len(src)
        if pad:
            # Repeated reads of DUMMY are safe; scatter destinations must be unique.
            yield [*src, *repeat(0, pad)], [*dst, *range(ARENA, ARENA + pad)]
        else:
            yield src, dst


def _region(row: int, size: int, offset: int = 0) -> range:
    if type(row) is not int or not 0 <= row < BATCH:
        raise ValueError(f"invalid migration row: {row}")
    start = offset + row * size
    return range(start, start + size)


def ck_indices(row: int) -> tuple[range, range]:
    """CK includes its trash slot; the uncompressed tail always has four rows."""
    return _region(row, GCAP + 1), _region(row, _GROUP)


def gdn_indices(row: int) -> tuple[range, range]:
    """Copy persistent slots only, skipping slot zero in both tensors."""
    return range(1, 1 + _GDN_LAYERS), _region(row, _GDN_LAYERS, offset=1)
