"""CPU U10b selection from precomputed group scores and per-request KV bases."""

from collections.abc import Sequence
from ctypes import c_float
from heapq import nlargest
from itertools import repeat
from typing import NamedTuple

_GROUP = 4
_CONTEXT = 98_304


class Selection(NamedTuple):
    gather: list[int]
    valid: list[bool]
    groups: list[int]
    n_valid: int


def select_batch(scores: Sequence[Sequence[float]], positions: Sequence[int], bases: Sequence[int], *, k: int = 512) -> list[Selection]:
    """Select across all complete groups of each row, not separately per 8192-group block.

    Position p includes the current token. Local slot 0 is DUMMY, so even p=0
    has one live tail token. The gather width rounds 4*k + 3 up to 8 slots.
    """
    if not len(positions) or len(scores) != len(positions) or len(bases) != len(positions):
        raise ValueError("scores, positions and bases must have the same nonzero row count")
    if type(k) is not int or not 1 <= k <= _CONTEXT // _GROUP:
        raise ValueError("k must be a positive integer within the group capacity")

    tail_start = _GROUP * k
    width = (tail_start + _GROUP - 1 + 7) // 8 * 8
    results = []
    for b, (row, p, base) in enumerate(zip(scores, positions, bases)):
        if type(p) is not int or not 0 <= p < _CONTEXT:
            raise ValueError(f"row {b}: decode position outside [0, {_CONTEXT - 1}]")
        if type(base) is not int or base < 0:
            raise ValueError(f"row {b}: expected a nonnegative DUMMY slot")
        complete, tail = divmod(p + 1, _GROUP)
        if len(row) < complete:
            raise ValueError(f"row {b}: need scores for {complete} complete groups")

        if complete <= k:
            groups = list(range(complete))
        else:
            # U10 keys order nonnegative f32 scores. Stable nlargest on ascending
            # ids breaks cutoff ties by smaller id; compaction restores id order.
            groups = nlargest(k, range(complete), key=lambda g: c_float(row[g]).value)
            groups.sort()

        local = [0] * width
        for i, g in enumerate(groups):
            first = _GROUP * g + 1
            local[_GROUP * i:_GROUP * (i + 1)] = range(first, first + _GROUP)
        local[tail_start:tail_start + tail] = range(p + 2 - tail, p + 2)
        groups.extend(repeat(-1, k - len(groups)))

        # A positive absolute DUMMY address must not turn padding into live KV.
        valid = [slot > 0 for slot in local]
        n_valid = sum(valid)
        gather = [base + slot if slot else base for slot in local] if base else local
        results.append(Selection(gather, valid, groups, n_valid))
    return results
