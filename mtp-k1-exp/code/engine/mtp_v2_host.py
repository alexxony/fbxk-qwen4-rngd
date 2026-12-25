"""TASK-172 slice 1 (DEC-143 plan A): host protocol of the V2 verify shape of the MTP K=1 speculative decode. No device code; the sealed engine.py is only imported.

V2 = ONE sequence, two consecutive positions ``[t0 @ p0, d1 @ p0+1]`` as T=2 (t0 = confirmed token, d1 = draft). n=2: both rows are real; n=1: row 1 is padding.
Design: handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md (v3). IX = kernels/indexer.py, ST = engine/state.py, E = engine/engine.py, BA = engine/batch_engine_a.py.

round_plan (v3 section 1 "boundary rule", "single-token rounds run on the V2 shape with n=1"):
  * row 0 sees c0 = p0+1 tokens, row 1 c1 = p0+2. Regime of a row: sparse iff c > DENSE_MAX_VISIBLE 2051 (E:1192, ST:33; IX:61,73 is the same bound of the dense gather).
  * n=2 only if both rows are on the same side: dense p0+2 <= 2051, sparse p0+1 > 2051. p0+1 == 2051 -> dense n=1.
  * n=1 also when one token remains, and at the position cap p0 == MAX_POS = NB-2 = 32767 (KV slot of position p is p+1 <= NB-1, ST:24, IX:66-67): d1 would sit at 32768.
    [interpretation] v3 names the "position cap" without a number; the KV capacity is used here, a tighter request limit (ST:34) reaches the plan through `remaining`.

host_indices_v2 (v3 section 2 table; consumers U9 `_qk_body` IX:214-237, U10 `indexer_select` IX:295-339, U8 scatter operand E:1177 / E:1276). r0 = p0%4, g0 = p0//4;
the key window of T=2 is 8 rows / 2 groups like T=1 (window_geometry IX:104-107): window = [tail_k (4 rows) | 4 zero rows] (IX:226-227).
  slot_idx      window row each new key is scattered to (IX:228). n=2: [r0, r0+1]. n=1: [r0, 7]: the padding key goes to the last window row (IX:114 rule).
  group_idx     ck_cache row of each window group (IX:233): [g0, g0+1] clamped to the trash row gcap (IX:117). Rows of unfinished groups are rewritten by the call that
                completes the group before U10 scores them (U10 scores g < complete[t] only, IX:316).
  tail_idx      window rows that become the new tail_k (IX:235-236): 4*last + [0,1,2,3] with last = (r0+1)//4, "as if only t0 was written" (v3 section 2; the sealed rule
                IX:118 is (r0+n)//4 and differs at r0=2, n=2 only): a rejected d1 never moves the tail to the next group. Invariant I-T: after the round
                tail_k[:r_next] holds the real keys of the unfinished group, r_next = (next confirmed position) % 4; rows beyond the prefix may hold stale keys and are
                overwritten by the scatter of the real key (IX:228) before their group completes.
                n=1, r0=3: [4,5,6,6]: window row 7 holds the padding key, row 6 is a zero row, so the new tail is all zero like the T=1 result.
  query_counts  visible tokens of each query (IX:121; U10 tail validity IX:332-333). n=2: [p0+1, p0+2]. n=1: [p0+1, p0+1]: the padding row is a valid query over the
                set of row 0 (the sealed 0 of IX:121 would leave kv_valid all zero, IX:337, and the U11a softmax NaN, v3 section 2).
  complete      query_counts // 4 (IX:122, U10 group validity IX:316); complete4 = 4 * complete (IX:123, U10 tail start IX:331-332).
  kv_scatter    U8 KV slot of each row = position + 1 (IX:66-67): n=2 [p0+1, p0+2], n=1 [p0+1, 0] (reserved DUMMY slot, E:1276). 1-D i32[2]; the sealed U8 operand is
                [1, T] (E:1177, E:1276), the engine reshapes.
  Positions are not range checked here (like IX:110-123): groups past gcap fall on the trash row; the position cap is round_plan's.

dense_gather_index_v2 (v3 section 2; the sealed [1, A] form is IX:70-79): idx i32[2, A] (slot = position + 1, padding DUMMY 0) and mask bool[2, 1, A].
  Row 0 = slots 1..p0+1 (never d1's slot p0+2: causal), row 1 = slots 1..p0+2 (n=2) or a copy of row 0 (n=1). Raises unless the last real row sees <= 2051 (IX:61,73).

GdnRoles (v3 section 1 "GDN rollback = 2 slots per layer"): persistent slot of GDN layer l = ST gdn_slot(l) = 1 + ordinal (ST:41-49, slots 1..30 ST:11), partner slot =
  GDN_TEMP0 + ordinal = 31..60, inside the prefill-only temporary range 31..94 (ST:12, ST:29-30) that is idle while decoding. Call 0 (t0, always confirmed) reads the
  current slot and writes it in place, call 1 (d1) reads the current slot and writes the other one; accept -> the other slot becomes current, reject -> unchanged.
  The sealed decode uses gather = scatter = persistent slot (E:1165-1166); gather != scatter on the sealed U5 "decode" program is a new use (v3 section 1, G2 target).

v2_shape (v3 section 3 "CS shape names"): T106_CS_SITES is keyed by the shape name "decode" (E:59-68, cs_select E:71-86, cs_hit E:89-94) and the sealed Runtime.kern / group
  cannot name "V2" (E:329-341), so the name is mapped here like BA batch_shape / group_shape (BA:664-674) and anything but the on14 lever set is refused (BA:906-910);
  a missed mapping would silently pick the non-cs kernel. "V2r" = the U7~cs kernel of the M_GDN_B2c variant r only (V2-only exception, independent of the site selection).

Imports: engine.py (and state.py through it) has no torch / furiosa import at module level, so this module is importable before engine.Runtime, whose profile guard
refuses a process that already imported furiosa (E:192-197). kernels/indexer.py imports furiosa.tcl, so it is loaded on first use of an index function (or of the
re-exported names GROUP, GCAP, A_PAD, DENSE_MAX_VISIBLE, window_geometry) under the registry key the engine uses (E:207, kernels/spec.py load_kernel_module): one module copy.
`host_indices` / `dense_gather_index` of IX are not called here.
"""
from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import engine as eng  # noqa: E402  (sealed, read only; no torch / furiosa at module level; loads state.py by file path, engine.py:116)

S = eng.S
MAX_POS = S.NB - 2  # 32767: highest position with a KV slot (slot = position + 1 <= NB - 1, state.py:24)
DENSE, SPARSE = "dense", "sparse"
V2 = "V2"
V2R = "V2r"  # U7~cs kernel of M_GDN_B2c variant r (v3 section 3)
_IX_KEY = "t103_kernel_indexer"  # engine.py:207 / kernels/spec.py load_kernel_module
_IX_NAMES = ("GROUP", "GCAP", "A_PAD", "DENSE_MAX_VISIBLE", "window_geometry")


def _ix():
    """kernels/indexer.py: the copy the engine registered, else loaded from the kernels directory of this code root under the same key."""
    mod = sys.modules.get(_IX_KEY)
    if mod is None:
        kdir = os.path.join(os.path.dirname(HERE), "kernels")
        if kdir not in sys.path:
            sys.path.insert(0, kdir)
        import spec  # noqa: PLC0415  (kernels/spec.py, a top-level module by the kernel import convention)

        mod = spec.load_kernel_module("indexer", kdir)
    return mod


def __getattr__(name: str):
    if name in _IX_NAMES:
        return getattr(_ix(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _check_round(fn: str, p0: int, n: int) -> None:
    if p0 < 0 or n not in (1, 2):
        raise ValueError(f"{fn}: p0={p0}, n={n}: need p0 >= 0 and n in (1, 2)")


# ====================================================================================================== round plan (no torch)
def round_plan(p0: int, remaining: int) -> tuple[int, str]:
    """(n, regime) of the round whose confirmed token t0 sits at position p0, with `remaining` tokens still to be confirmed by the request.
    regime 'dense' / 'sparse' is that of every real row of the round (n=2 never straddles 2051)."""
    if not 0 <= p0 <= MAX_POS or remaining < 1:
        raise ValueError(f"round_plan: p0={p0} outside [0, {MAX_POS}] or remaining={remaining} < 1")
    dmv = S.DENSE_MAX_VISIBLE
    sparse = p0 + 1 > dmv  # row 0 sees p0 + 1 tokens (engine.py:1192)
    same_side = sparse or p0 + 2 <= dmv
    n = 2 if remaining >= 2 and same_side and p0 < MAX_POS else 1
    return n, SPARSE if sparse else DENSE


# ====================================================================================================== index vectors (torch + kernels/indexer.py constants)
def host_indices_v2(p0: int, n: int, gcap: int | None = None) -> dict[str, torch.Tensor]:
    """Index vectors of one V2 call (see the module docstring): slot_idx i32[2], group_idx i32[Wg], tail_idx i32[4], complete i32[2], complete4 i32[2],
    query_counts i32[2] (the keys of indexer.host_indices at T=2) and kv_scatter i32[2]. gcap None = indexer.GCAP."""
    import torch  # noqa: PLC0415

    _check_round("host_indices_v2", p0, n)
    ix = _ix()
    group = ix.GROUP
    gcap = ix.GCAP if gcap is None else gcap
    wn, wg = ix.window_geometry(2)
    pad_row = wn - 1
    r0, g0, c0 = p0 % group, p0 // group, p0 + 1  # c0: tokens row 0 sees = KV slot of position p0
    if n == 2:
        slot, qc, kv = (r0, r0 + 1), (c0, c0 + 1), (c0, c0 + 1)
    else:
        slot, qc, kv = (r0, pad_row), (c0, c0), (c0, ix.DUMMY)
    last = (r0 + 1) // group  # window group of the unfinished group after t0 alone
    tail = [group * last + j for j in range(group)]
    if n == 1 and tail[-1] == pad_row:  # r0 == 3: rows 4..6 are zero rows, row 7 holds the padding key -> take a zero row instead
        tail[-1] = pad_row - 1
    comp = [q // group for q in qc]
    vec = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return {"slot_idx": vec(slot), "group_idx": vec([min(g0 + w, gcap) for w in range(wg)]), "tail_idx": vec(tail), "complete": vec(comp),
            "complete4": vec([group * c for c in comp]), "query_counts": vec(qc), "kv_scatter": vec(kv)}


def dense_gather_index_v2(p0: int, n: int, a: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense U11a operands of one V2 call: (kv_gather_index i32[2, a], attention_mask bool[2, 1, a]). a None = indexer.A_PAD."""
    import torch  # noqa: PLC0415

    _check_round("dense_gather_index_v2", p0, n)
    ix = _ix()
    a = ix.A_PAD if a is None else a
    c0 = p0 + 1
    c1 = c0 + n - 1  # tokens the last real row sees; the padding row of n=1 copies row 0
    if c1 > ix.DENSE_MAX_VISIBLE or c1 > a:
        raise ValueError(f"dense_gather_index_v2: p0={p0}, n={n}: row {n - 1} sees c={c1} > min({ix.DENSE_MAX_VISIBLE}, A={a})")
    idx = torch.full((2, a), ix.DUMMY, dtype=torch.int32)
    slots = torch.arange(1, c1 + 1, dtype=torch.int32)
    idx[0, :c0] = slots[:c0]
    idx[1, :c1] = slots
    mask = torch.zeros(2, 1, a, dtype=torch.bool)
    mask[0, 0, :c0] = True
    mask[1, 0, :c1] = True
    return idx, mask


# ====================================================================================================== GDN slot roles (no torch)
class GdnRoles:
    """Slot role table of the GDN layers for the 2-copy rollback. `layers` None = every GDN layer of the model; reset() at every request start (the prefill leaves the
    state in the persistent slots, state.py:9-12). Per round: call0(l) for t0, call1(l) for d1 (n=2 rounds only), then commit(accepted) once."""

    __slots__ = ("layers", "_slots", "_flip", "_drafted")

    def __init__(self, layers=None):
        self.layers = tuple(l for l in range(S.NUM_LAYERS) if not S.is_attention(l)) if layers is None else tuple(layers)
        self._slots = {l: (S.gdn_slot(l), S.GDN_TEMP0 + S.gdn_ordinal(l)) for l in self.layers}  # (persistent, partner); ValueError for an attention layer
        self._flip = False
        self._drafted: set[int] = set()

    def reset(self) -> None:
        self._flip = False
        self._drafted.clear()

    def slots(self, layer: int) -> tuple[int, int]:
        """(persistent, partner) slot of the layer: the two slot numbers its index operands can take."""
        return self._slots[layer]

    def current(self, layer: int) -> int:
        """Slot holding the confirmed state of the layer."""
        return self._slots[layer][self._flip]

    def call0(self, layer: int) -> tuple[int, int]:
        """(gather, scatter) of the t0 call: current slot, in place."""
        cur = self._slots[layer][self._flip]
        return cur, cur

    def call1(self, layer: int) -> tuple[int, int]:
        """(gather, scatter) of the d1 call: reads the current slot (already holding t0's update), writes the other one."""
        pair = self._slots[layer]
        self._drafted.add(layer)
        return pair[self._flip], pair[not self._flip]

    def commit(self, accepted: bool) -> None:
        """End of the round. accepted: the slots call1 wrote become current (every layer at once); rejected or n=1: unchanged."""
        if accepted:
            if len(self._drafted) != len(self._slots):
                raise RuntimeError(f"GdnRoles.commit(True): call1 was issued for {len(self._drafted)} of {len(self._slots)} layers this round")
            self._flip = not self._flip
        self._drafted.clear()


# ====================================================================================================== shape names (no torch)
def v2_shape(unit: str, lev: dict, cs_sel: dict | None = None) -> str:
    """Shape name of a V2 unit or merge group: 'V2', + CS_TAG when the on14 T106_CONFORM_SKIP site of shape 'decode' covers the unit (a group: its CS unit,
    engine.py:67); unit 'U7~cs' -> 'V2r'. lev = Runtime.lev; cs_sel = Runtime.cs_sel (None = engine.cs_select() from the environment now).
    Raises RuntimeError unless the lever set is on14 (every engine.LEVERS on, sites U12:decode,ATT:decode)."""
    off = [k for k in eng.LEVERS if not lev.get(k)]
    if off:
        raise RuntimeError(f"V2 shapes exist for the DEC-088 on14 lever set only; off: {off}")
    sel = eng.cs_select() if cs_sel is None else cs_sel
    if not (eng.cs_hit(sel, "U12", "decode") and eng.cs_hit(sel, "U11a", "decode")) or eng.cs_hit(sel, "U7", "decode"):
        raise RuntimeError(f"T106_CS_SITES must be the on14 value U12:decode,ATT:decode (V2 shapes exist for U12~cs / U11a~cs / plain U7), got {sel}")
    if unit == "U7" + eng.CS_TAG:
        return V2R
    return V2 + (eng.CS_TAG if eng.cs_hit(sel, eng.CS_GROUP_UNIT.get(unit, unit), "decode") else "")
