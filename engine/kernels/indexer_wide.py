"""TASK-114 Request 1: U10 ``indexer_select`` for wide compressed-key capacities (Gcap 24,576 = context 98,304, and 32,768) on RNGD.

This module re-exports everything of ``indexer.py`` (U9, U21, tensor operations, ``host_indices``, references, make_inputs) and replaces only
``indexer_select``, ``build_u10`` and ``UNITS["U10"]``. Kernel arguments, output order, dtypes and shapes are the ones of the sealed kernel
(indexer.py:293-339); the only new binding is the body-only block axis ``Gb``.

Why: the sealed kernel compacts the kept group ids with ONE ``filter_compaction`` over the whole row ``[T, G]`` (indexer.py:321). The SDK rule
(tcl/_tensor_operation.py:1557-1600) requires the filter axes to fit four SRAM pages per slice (128 KiB): ids + condition = 2 x 4 B x G, so
G = 24,576 (192 KiB) does not lower (TASK-114 probe t114_u10probe: FilterCompaction "no populated tactics" for every T at G >= 24,576).

Algorithm (conductor revision 2026-12-12 of the Request 1 design; the SDK top-k helpers declare fixed-name axes (``RadixScalar``, ``Bits``,
``One``, ``Width0`` ...), so ``kth_key_radix1_impl`` / ``topk_keep_mask_impl`` can be called only ONCE per kernel: "axis RadixScalar is already
declared" in the simulator for the per-block + global design):
  1. Score, key, SDK radix K-th key and exact-K keep mask over the whole row ``[T, G]``: the sealed steps indexer.py:311-320 unchanged (probe
     t114_sparse_probe: kth_key_radix1 / topk_keep_mask compile at E 24,576 for T 1 / 256 / 2,048 with 0 CPU mismatches).
  2. Only the compaction is blocked: 1-based ids ``gid + 1`` and the keep mask are sliced into nb blocks ``[T, Gb]``; one filter_compaction per
     block -> ``[T, K]`` each: the kept ids of the block in id order, zero filled (a block holds 0..K of the K kept groups). A single
     ``[T, nb, Gb]`` compaction did not lower above about 2^24 input elements (t114_u10wide2: [1024, 3, 8192] failed, [512, 3, 8192] compiled).
  3. Concatenate to ``[T, nb*K]`` (block order = id order) and compact the positive entries into ``[T, K]``: exactly K positive entries exist (the
     keep mask has exactly K ones per row), so no fill and no overflow; subtract 1 -> ``sel``. The rest (sel_groups, kv_gather_index, kv_valid,
     n_valid) is the sealed code unchanged (indexer.py:322-338).
  nb == 1 (G <= block, e.g. the sealed Gcap 8,192 with the default block): ``build_u10`` instantiates the sealed ``indexer.indexer_select`` itself.

Exactness: the keep mask is the sealed one (same operations on the same ``[T, G]`` keys), so the kept set is identical; steps 2-3 only move the
kept ids, in increasing id order, which is the order of the sealed single compaction. Group id 0 cannot be confused with the zero fill because
the ids are 1-based until the final subtraction.

Size limits relied on (filter axes only, other axes are segmented, tcl/_tensor_operation.py:1557-1600 docstring): block compaction 2 x 4 B x Gb =
64 KiB at Gb 8,192 (the sealed G = 8,192 compaction compiles at T = 2,048); final compaction over nb*K = 1,536 (nb 3) / 2,048 (nb 4).
[unverified until compiled]: the full-row f32 score einsum ``[T, Hq, G]`` at G 24,576 (only the compaction failed in t114_u10probe; the compiler
stops at the first failing operator) and the segmented 3-D compaction.
"""
from __future__ import annotations

import dataclasses
import os
import sys

import furiosa.tcl as tcl
from furiosa.tcl import bf16, i32

from furiosa.kernels.common.contract import einsum_dpe
from furiosa.kernels.common.math import reduce_sum_i32
from furiosa.kernels.common.ops import positive_mask
from furiosa.kernels.common.tensor import broadcast_to
from furiosa.kernels.common.topk_select import kth_key_radix1_impl, topk_keep_mask_impl

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import Shape  # noqa: E402  (kernels/spec.py, same directory)
from spec import load_kernel_module  # noqa: E402

_ix = load_kernel_module("indexer", _KERNELS_DIR)  # the sealed B=1 module (same file the engine loads as t103_kernel_indexer)
# re-export everything of indexer.py (public and private names: constants, U9 / U21 kernels and builders, tensor operations, host helpers, references)
globals().update({_k: _v for _k, _v in vars(_ix).items() if not (_k.startswith("__") and _k.endswith("__"))})

WIDE_BLOCK = 8192  # default maximum groups per block: the sealed G of indexer_select (compiles at T = 2,048, TASK-114 probe control point)

# ruff: noqa: F821  (axis symbols parsed by TCL)


# ====================================================================================================== tensor operations (new)
@tcl.tensor_operation
def _add_const_i32(value, const):
    """value + const (i32); the group id offset of a block."""
    return tcl.commit.typecast(tcl.operation.addi(value, const), tcl.i32)


# ====================================================================================================== block geometry
def wide_blocks(gcap: int, block: int = WIDE_BLOCK, k: int = _ix.KGROUPS) -> tuple[int, int]:
    """(nb, Gb): the fewest equal blocks of at most ``block`` groups covering ``gcap`` groups. Raises when gcap is not divisible into such blocks
    or a block is shorter than K (a block must hold K candidates)."""
    if gcap <= 0 or block <= 0:
        raise ValueError(f"wide_blocks: gcap={gcap}, block={block} must be positive")
    nb = -(-gcap // block)
    if gcap % nb:
        raise ValueError(f"wide_blocks: Gcap {gcap} is not divisible into {nb} equal blocks of <= {block} groups; pass another block size")
    gb = gcap // nb
    if gb < k:
        raise ValueError(f"wide_blocks: block {gb} < K {k}; every block must hold K candidates")
    return nb, gb


def _select_blocked(q, ck_cache, complete, T, Hq, Gc, G, Gb, K):
    """sel i32[T, K]: the K kept group ids of the sealed kernel (largest keys, ties by smaller id) in increasing id order. See module docstring."""
    nb = G.size // Gb.size
    ck = tcl.slice(ck_cache, Gc, 0, output_axis=G)  # [G, Dix], drop the trash row (indexer.py:311)
    score = einsum_dpe(q, ck, [T, Hq, G], tcl.f32)  # contract Dix, f32 like HF q.float() @ k.float()
    group_score = _ix._score_relu_sum(score, _ix.SCORE_SCALE, [Hq])  # [T, G] f32
    garange: i32[G] = tcl.arange(G, element_type=tcl.i32)
    gid: i32[T, G] = broadcast_to(garange, [T, G])  # [T, G] i32
    vmask = _ix._valid_mask(gid, complete)  # all ones for g < complete[t]
    imask = _ix._invert_mask(vmask)
    key = _ix._score_key(group_score, vmask, imask)  # i32 [T, G]; invalid -1 (< every valid key >= 0)
    threshold = kth_key_radix1_impl(key, K, T, G)  # exact K-th largest key per row (SDK), as indexer.py:319
    keep = topk_keep_mask_impl(key, threshold, K, T, G)  # exactly K ones per row, ties in index order (SDK), as indexer.py:320
    gid1 = _add_const_i32(gid, 1)  # 1-based ids: 0 is the compaction fill
    parts = []
    for b in range(nb):  # one compaction per block: [T, Gb] each, the sealed [T, 8192] size (a single [T, nb, Gb] compaction fails above ~2^24 elements)
        if b == 0:
            Gbx = Gb
        else:
            Gbx = tcl.Axis(Gb.size, name=f"Gb{b}")  # TCL needs a plain assignment; distinct name per block
        Kbx = tcl.Axis(K.size, name=f"Kb{b}")  # distinct K-sized axis per concat part (as indexer.py:336)
        ids_b = tcl.slice(gid1, G, b * Gb.size, output_axis=Gbx)  # [T, Gbx]
        keep_b = tcl.slice(keep, G, b * Gb.size, output_axis=Gbx)
        parts.append(_ix._compact_ids(ids_b, keep_b, Kbx, [Gbx]))  # [T, Kbx]: kept ids of block b, id order, zero filled
    C = tcl.Axis(nb * K.size)
    flat: i32[T, C] = tcl.concat(parts, output_axis_at=(C, 1))  # block order -> id order
    sel1 = _ix._compact_ids(flat, flat, K, [C])  # [T, K]: exactly K positive entries (keep has K ones per row) -> no fill
    return _add_const_i32(sel1, -1)  # back to 0-based group ids


# ====================================================================================================== U10 (wide)
@tcl.kernel
def indexer_select(
    q: bf16[T, Hq, Dix].broadcast(),
    ck_cache: bf16[Gc, Dix].broadcast(),  # rows [0, G) are scored
    complete: i32[T].broadcast(),  # complete groups visible to each query
    complete4: i32[T].broadcast(),  # 4 * complete
    query_counts: i32[T].broadcast(),  # visible tokens per query (0 for padded queries)
    K: tcl.Axis,  # groups kept (512; reduced in simulator shapes)
    G: tcl.Axis,  # scored groups (Gcap; body-only axis)
    A: tcl.Axis,  # gather width (output-only axis)
    Gb: tcl.Axis,  # groups per block (body-only axis, G = nb * Gb, Gb >= K)
) -> (i32[T, A], i32[T, A], i32[T, K], i32[T]):
    """Returns (kv_gather_index i32[T,A], kv_valid i32[T,A] (1 live / 0 DUMMY), sel_groups i32[T,K] (group id, -1 invalid), n_valid_tokens i32[T]); same as indexer.indexer_select."""
    tcl.static_assert(A.size >= K.size * 4 + 3)
    tcl.static_assert(G.size % Gb.size == 0)
    tcl.static_assert(Gb.size >= K.size)
    tcl.static_assert(Gc.size >= G.size)
    Gs = tcl.Axis(_ix.GROUP)
    J = tcl.Axis(_ix.TAIL)
    K4 = tcl.Axis(K.size * 4)
    P = tcl.Axis(A.size - K.size * 4 - 3)
    sel = _select_blocked(q, ck_cache, complete, T, Hq, Gc, G, Gb, K)  # [T, K] group ids, positional order
    # from here on: indexer.py:322-338 unchanged
    smask = _ix._valid_mask(sel, complete)  # [T, K]
    simask = _ix._invert_mask(smask)
    sel_groups = _ix._and_or(sel, smask, simask)  # valid -> id, invalid -> -1
    sel_b: i32[T, K, Gs] = broadcast_to(sel, [T, K, Gs])
    offsets: i32[Gs] = tcl.arange(Gs, element_type=tcl.i32)
    tok = _ix._token_slot(sel_b, offsets, smask)  # [T, K, Gs]
    tok_flat = tcl.reshape(tok, to=[T, K4])
    # tail: <= 3 tokens of the unfinished group (M:1235-1237): position complete*4 + j valid when < query_counts
    jvec: i32[J] = tcl.arange(J, element_type=tcl.i32)
    c4b: i32[T, J] = broadcast_to(complete4, [T, J])
    tpos = _ix._add_i32(c4b, jvec)
    tmask = _ix._valid_mask(tpos, query_counts)
    tail = _ix._tail_slot(tpos, tmask)  # [T, J]
    pad: i32[T, P] = tcl.full(0, axes=[T, P], element_type=tcl.i32)
    kv_gather_index: i32[T, A] = tcl.concat([tok_flat, tail, pad], output_axis_at=(A, 1))
    kv_valid: i32[T, A] = positive_mask(kv_gather_index)
    n_valid: i32[T] = reduce_sum_i32(kv_valid, [A])
    return kv_gather_index, kv_valid, sel_groups, n_valid


# ====================================================================================================== UnitSpec plumbing
def u10_bindings(T: int, gcap: int, k: int = _ix.KGROUPS, a: int = _ix.A_PAD, block: int = WIDE_BLOCK) -> dict:
    _nb, gb = wide_blocks(gcap, block, k)
    return {"T": T, "Hq": _ix.HQ, "Dix": _ix.DIX, "Gc": gcap + 1, "G": gcap, "A": a, "K": k, "Gb": gb}


def build_u10(shape: Shape):
    """shape.params: T, Gcap (default indexer.GCAP), K (512), A (2056), block (max groups per block, default WIDE_BLOCK = 8192).
    One block (Gcap <= block) builds the sealed ``indexer.indexer_select``; more blocks build the blocked kernel of this module."""
    p = shape.params
    gcap, k = int(p.get("Gcap", _ix.GCAP)), int(p.get("K", _ix.KGROUPS))
    nb, _gb = wide_blocks(gcap, int(p.get("block", WIDE_BLOCK)), k)
    if nb == 1:  # one block: the sealed kernel itself (indexer.py:366-370), byte-identical program and outputs
        return _ix.build_u10(shape)
    b = u10_bindings(int(p["T"]), gcap, k, int(p.get("A", _ix.A_PAD)), int(p.get("block", WIDE_BLOCK)))
    return indexer_select.instantiate(bindings=b, strict=True, config=_ix._cfg(b))


UNITS = dict(_ix.UNITS)
UNITS["U10"] = dataclasses.replace(
    _ix.UNITS["U10"], build=build_u10,
    sources=_ix.UNITS["U10"].sources + ("TASK-114 kernels/indexer_wide.py: blocked candidates + global top-K over nb*K (module docstring)",),
)
