"""TASK-103 U9 / U10 / U21: sparse-attention indexer of the 10 indexed_attention layers (+MTP layer) of Qwen4-35B-A3B-FP8 on RNGD TP2
(design P1_DESIGN_DRAFT.md v2.1 section 3 rows U9 U10 U21, 4, 6.1, 6.1a; HF modeling_qwen4_moe.py M:1303-1359 ``Qwen4MoeTextQSAIndexer``, M:1104-1244 helpers).

U9  ``indexer_qk_*``   x -> index_qk_proj (5 heads x 128) -> q: RMSNorm(1+w) + partial RoPE(64 of 128); k: 4-token groups, f32 mean, RMSNorm(1+w), RoPE with the
                       cos/sin of the group's FIRST token -> compressed key cache row; tail (<=3 raw keys of the unfinished group) update. M:1303-1353.
U10 ``indexer_select`` score = sum_heads relu(q . k_g) / sqrt(128) (f32, M:1356-1357) -> order-preserving i32 key (scores are >= 0, so the f32 bit pattern is already
                       monotone; invalid groups key -1) -> SDK ``kth_key_radix1_impl`` + ``topk_keep_mask_impl`` (exactly K=512 groups) -> filter_compaction of the group ids
                       (positional order) -> group validity -> 4 tokens per group + <=3 tail tokens -> ``kv_gather_index`` (physical slot = position + 1, DUMMY 0) + validity.
U21 host/glue          ``dense_gather_index`` (visible c <= 2051: HF selection = all visible tokens, M:1210-1237, design 6.1 item 3) and ``assemble_gather_and_mask``.

filter_compaction zero fill (tcl/_tensor_operation.py:1569-1571, 1593-1594): fewer passing entries are zero filled, more is a runtime failure. ``topk_keep_mask`` keeps EXACTLY K
entries per row (kernels/common/topk_select.py:147-169), so the compaction always receives exactly K entries (no fill, no overflow). Groups that were kept only because fewer than K
groups are valid (dense regime) are removed afterwards by the validity compare ``group < complete_groups[t]``; the valid count is an output.

Conventions fixed here (runner contract):
  * physical KV slot of position p is p + 1 (Nb = C + 1, slot 0 = DUMMY_INDEX reserved for padding, kernels/common/ops/attention_mask.py:9-10).
  * compressed key cache ``ck_cache bf16[Gc, 128]`` with Gc = Gcap + 1: row Gcap is a trash row for padded groups/overflow, scoring uses rows [0, Gcap).
  * tail state is ``tail_k bf16[4,128]`` (raw un-rotated keys of the unfinished group). HF also keeps cos/sin in its tail (M:1337-1340); they are a pure function of the group start
    position (positions are contiguous for text), so the host passes the group-start cos/sin of every window group instead (``rope_g``).
  * RoPE tables: ``rope_val[N, 32, 2, 2]`` bf16 per row built from HF cos/sin ``[N,64]`` by ``rope_val_from_cos_sin`` (HF rotate_half form:
    out[ry,d] = sum_rx x[rx,d] * tab[d,ry,rx]; ry=0: cos[d], -sin[d]; ry=1: sin[32+d], cos[32+d]); same contraction layout as SDK kernels/qwen3_5/common/rope.py:12-33.
  * per-call host index vectors come from ``host_indices`` (p0 = first position of the call, n = real tokens, T = padded bucket): ``slot_idx``, ``group_idx``, ``tail_idx``,
    ``complete`` (complete groups visible to each query, ``(p0+t+1)//4``; 0 for padded queries), ``complete4``, ``query_counts``.

TCL API evidence (``$SP/furiosa``): scatter/gather/concat/slice/full/arange docs tcl/_kernel_function/_kernel_ops.py:934-1310, 1793-2190 (+ ``init=`` scatter then ``copy_`` into a MutTensor:
kernels/common/naive/cache_scatter.py:7-18); in-kernel use of the SDK top-k parts: kernels/common/topk_select.py:104-169 (``*_impl`` functions take ``K, T, E`` axes);
filter_compaction: kernels/common/topk.py:65-68, tcl/examples/topk.py:197-200; reinterpret/bit ops: tcl/examples/topk.py:204-211; partial RoPE by contraction over Rx: kernels/qwen3_5/common/rope.py:12-33;
t_shard all_gather + reshape: kernels/qwen3_5/optimized/lin_in_w16a16.py:62-90; ``instantiate``/``chip_split``: kernels/qwen3_5/entrypoints/qwen3_5_w16a16/leaf.py:683-690, kernels/common/entrypoints/topology.py:41-48.
[미확인] (no run was made): (a) in-place read-then-``copy_`` of ``tail_k`` in the same kernel, (b) ``tcl.gather(win, tail_idx, Wn)`` on a scatter result, (c) compile RSS / tactic of the radix passes at [T=2048, G=8192]
(design: 8-16 GiB, not measured), (d) ``bit_and/bit_or/bit_xor`` on i32 chains after ``reinterpret_as_int`` (precedent tcl/examples/topk.py:204-211 uses the f32 variants of the same pattern), (e) the
number of ``tcl.range`` loop iterations of ``kth_key_radix1_impl`` (16, kernels/common/topk_select.py:131) at T=2048 on the vector engine.
"""
from __future__ import annotations

import math
import os
import sys

import torch

import furiosa.tcl as tcl
from furiosa.tcl import bf16, i32

from furiosa.kernels.common.contract import einsum_dpe
from furiosa.kernels.common.math import reduce_sum_i32
from furiosa.kernels.common.ops import positive_mask
from furiosa.kernels.common.rms_norm import rms_norm_bf16
from furiosa.kernels.common.tensor import broadcast_to
from furiosa.kernels.common.topk_select import kth_key_radix1_impl, topk_keep_mask_impl

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import KernelInputs, Shape, UnitSpec, load_kernel_module  # noqa: E402  (kernels/spec.py, same directory; no package-relative import so file-path loading works)

# ruff: noqa: F821  (axis symbols parsed by TCL)
HIDDEN, HQ, HN, DIX, ROT, RHALF, GROUP, TAIL = 2048, 4, 5, 128, 64, 32, 4, 3
BUDGET, KGROUPS, A_PAD, GCAP, DUMMY = 2048, 512, 2056, 24576, 0
RMS_EPS = 1e-6
SCORE_SCALE = 1.0 / math.sqrt(DIX)
DENSE_MAX_VISIBLE = BUDGET + GROUP - 1  # 2051: c <= 2051 -> HF selects every visible token (M:1210-1237)
_SNAPSHOT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"


# ====================================================================================================== host side (U21 + index vectors)
def slot_of_position(pos: torch.Tensor) -> torch.Tensor:
    return pos + 1


def dense_gather_index(c: int, a: int = A_PAD) -> tuple[torch.Tensor, torch.Tensor]:
    """U21 host path for a decode query that sees ``c`` tokens (positions 0..c-1) with c <= 2051: the HF selection is every visible token.
    Returns ``kv_gather_index i32[1,a]`` (slot = position + 1, padding DUMMY 0) and ``attention_mask bool[1,1,a]``."""
    if not (1 <= c <= DENSE_MAX_VISIBLE) or c > a:
        raise ValueError(f"dense_gather_index: c={c} outside [1, min({DENSE_MAX_VISIBLE}, A={a})]")
    idx = torch.zeros(1, a, dtype=torch.int32)
    idx[0, :c] = torch.arange(1, c + 1, dtype=torch.int32)
    mask = torch.zeros(1, 1, a, dtype=torch.bool)
    mask[0, 0, :c] = True
    return idx, mask


def assemble_gather_and_mask(sel_pos: torch.Tensor, a: int = A_PAD) -> tuple[torch.Tensor, torch.Tensor]:
    """U21 glue (torch, runs under torch.furiosa.compile): HF-style selection ``sel_pos int32[B,Ksel]`` (position, -1 invalid) -> ``kv_gather_index i32[B,a]`` + ``mask bool[B,1,a]``."""
    B, ks = sel_pos.shape
    if ks > a:
        raise ValueError(f"selection width {ks} > A={a}")
    valid = sel_pos >= 0
    slots = torch.where(valid, sel_pos + 1, torch.zeros_like(sel_pos)).to(torch.int32)
    idx = torch.nn.functional.pad(slots, (0, a - ks), value=DUMMY)
    mask = torch.nn.functional.pad(valid, (0, a - ks), value=False).reshape(B, 1, a)
    return idx, mask


def rope_val_from_cos_sin(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """HF cos/sin ``[N,64]`` (bf16) -> ``[N,32,2,2]`` bf16 contraction table (see module docstring)."""
    N = cos.shape[0]
    c0, c1, s0, s1 = cos[:, :RHALF], cos[:, RHALF:], sin[:, :RHALF], sin[:, RHALF:]
    tab = torch.empty(N, RHALF, 2, 2, dtype=cos.dtype)
    tab[:, :, 0, 0], tab[:, :, 0, 1] = c0, -s0
    tab[:, :, 1, 0], tab[:, :, 1, 1] = s1, c1
    return tab


def window_geometry(T: int) -> tuple[int, int]:
    """(Wn, Wg): rows and groups of the key window = 4 tail slots + T rows, rounded up to whole groups."""
    wn = -(-(GROUP + T) // GROUP) * GROUP
    return wn, wn // GROUP


def host_indices(p0: int, n: int, T: int, gcap: int = GCAP) -> dict[str, torch.Tensor]:
    """Per-call index vectors of U9/U10. p0: position of the first token of the call, n: real tokens (<= T), T: padded bucket."""
    wn, wg = window_geometry(T)
    r0 = p0 % GROUP
    slot = torch.full((T,), wn - 1, dtype=torch.int32)  # padded tokens write the never-valid last window row (T+3 > r0+n-1)
    slot[:n] = r0 + torch.arange(n, dtype=torch.int32)
    g0 = p0 // GROUP
    gi = (g0 + torch.arange(wg)).clamp_max(gcap).to(torch.int32)  # overflow -> trash row gcap
    last = (r0 + n) // GROUP  # window group holding the next unfinished group
    tail_idx = (GROUP * last + torch.arange(GROUP)).to(torch.int32)
    q = torch.arange(T)
    qc = torch.where(q < n, p0 + q + 1, torch.zeros_like(q)).to(torch.int32)  # visible tokens per query
    comp = (qc // GROUP).to(torch.int32)
    return {"slot_idx": slot, "group_idx": gi, "tail_idx": tail_idx, "complete": comp, "complete4": (comp * GROUP).to(torch.int32), "query_counts": qc}


# ====================================================================================================== tensor operations
@tcl.tensor_operation
def _group_mean_bf16(groups, reduce_axes):
    """HF ``keys.float().mean(dim=2).to(bf16)`` (M:1345): f32 sum over the 4 group tokens, * 1/4, bf16."""
    x = tcl.fetch.typecast(groups, tcl.f32)
    s = tcl.operation.reduce(x, axes=reduce_axes, op=tcl.Addf)
    m = tcl.operation.mulf(s, 1.0 / GROUP)
    return tcl.commit.typecast(m, tcl.bf16)


@tcl.tensor_operation
def _score_relu_sum(score, scale, reduce_axes):
    """sum over heads of relu(score) * 1/sqrt(128), f32 (M:1357)."""
    r = tcl.operation.maxf(score, 0.0)
    s = tcl.operation.reduce(r, axes=reduce_axes, op=tcl.Addf)
    o = tcl.operation.mulf(s, scale)
    return tcl.commit.typecast(o, tcl.f32)


@tcl.tensor_operation
def _valid_mask(index, complete):
    """all ones (i32 -1) where index < complete, else 0: arithmetic shift of (index - complete)."""
    d = tcl.operation.subi(index, complete)
    m = tcl.operation.shr_arith(d, 31)
    return tcl.commit.typecast(m, tcl.i32)


@tcl.tensor_operation
def _invert_mask(mask):
    return tcl.commit.typecast(tcl.operation.bit_xor(mask, -1), tcl.i32)


@tcl.tensor_operation
def _score_key(score, valid_mask, invalid_fill):
    """Order-preserving i32 key of a non-negative f32 score: bit pattern (sign bit cleared, so -0.0 -> 0); invalid groups -> -1 ((bits & mask) | fill, fill = ~mask)."""
    bits = tcl.operation.reinterpret_as_int(score)
    bits = tcl.operation.bit_and(bits, 0x7FFFFFFF)
    kept = tcl.operation.bit_and(bits, valid_mask)
    return tcl.commit.typecast(tcl.operation.bit_or(kept, invalid_fill), tcl.i32)


@tcl.tensor_operation
def _and_or(value, mask, fill):
    """(value & mask) | fill: value where mask is all ones, else the fill (-1 when fill = ~mask)."""
    kept = tcl.operation.bit_and(value, mask)
    return tcl.commit.typecast(tcl.operation.bit_or(kept, fill), tcl.i32)


@tcl.tensor_operation
def _compact_ids(ids, keep, K, axes):
    """Positional-order compaction of the kept group ids into K slots (exactly K entries pass, see module docstring)."""
    sel = tcl.operation.filter_compaction(ids, condition=keep > 0, axes=axes, max_size=K)
    return tcl.commit.typecast(sel, tcl.i32)


@tcl.tensor_operation
def _token_slot(group_b, offsets, valid_mask):
    """slot of token q of group g = (4*g + q + 1) where the group is valid, else 0 (DUMMY)."""
    x = tcl.operation.muli(group_b, GROUP)
    x = tcl.operation.addi(x, offsets)
    x = tcl.operation.addi(x, 1)
    x = tcl.operation.bit_and(x, valid_mask)
    return tcl.commit.typecast(x, tcl.i32)


@tcl.tensor_operation
def _add_i32(lhs, rhs):
    return tcl.commit.typecast(tcl.operation.addi(lhs, rhs), tcl.i32)


@tcl.tensor_operation
def _tail_slot(tail_pos, tail_mask):
    x = tcl.operation.addi(tail_pos, 1)
    x = tcl.operation.bit_and(x, tail_mask)
    return tcl.commit.typecast(x, tcl.i32)


# ====================================================================================================== U9
def _partial_rope(x_n, rope_val, lead, Dix, RotA, Pass, Rx, Dhr, Ry):
    """Partial NeoX RoPE of the first 64 dims of ``x_n [*lead, Dix]`` by contraction over Rx (kernels/qwen3_5/common/rope.py:12-33). ``rope_val [lead0, Dhr, Ry, Rx]``."""
    xr = tcl.slice(x_n, Dix, 0, output_axis=RotA)
    xp = tcl.slice(x_n, Dix, RotA.size, output_axis=Pass)
    xr_c = tcl.reshape(xr, to=[*lead, Rx, Dhr])
    xr_rot = einsum_dpe(xr_c, rope_val, [*lead, Ry, Dhr], tcl.bf16)
    x_rot = tcl.reshape(xr_rot, to=[*lead, RotA])
    return tcl.concat([x_rot, xp], output_axis_at=(Dix, len(lead)))


def _qk_body(x, qk_w, qn_w, kn_w, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail_k, ck_cache, Tax, D, Hn, Hq, Dix, Gs, Gc, Wn, Wg, Dhr, Ry, Rx, eps):
    One = tcl.Axis(1)
    RotA = tcl.Axis(ROT)
    Pass = tcl.Axis(DIX - ROT)
    Zp = tcl.Axis(Wn.size - Gs.size)
    qk = einsum_dpe(x, qk_w, [Tax, Hn, Dix], tcl.bf16)  # contract D
    q = tcl.slice(qk, Hn, 0, output_axis=Hq)
    k1 = tcl.slice(qk, Hn, Hq.size, output_axis=One)
    k = tcl.reshape(k1, to=[Tax, Dix])
    q_n = rms_norm_bf16(q, qn_w, [Dix], eps, float(Dix.size), one_centered=True)
    q_out = _partial_rope(q_n, rope_q, [Tax, Hq], Dix, RotA, Pass, Rx, Dhr, Ry)
    # key window: [tail(4 slots) | zeros] with the new keys scattered into their slots (HF scatter_add into the tail window, M:1160-1170)
    zeros = tcl.full(0.0, axes=[Zp, Dix], element_type=tcl.bf16)
    window0 = tcl.concat([tail_k, zeros], output_axis_at=(Wn, 0))
    window = tcl.scatter(k, slot_idx, Wn, init=window0)
    groups = tcl.reshape(window, to=[Wg, Gs, Dix])
    k_mean = _group_mean_bf16(groups, [Gs])
    k_n = rms_norm_bf16(k_mean, kn_w, [Dix], eps, float(Dix.size), one_centered=True)
    k_rot = _partial_rope(k_n, rope_g, [Wg], Dix, RotA, Pass, Rx, Dhr, Ry)
    updated = tcl.scatter(k_rot, group_idx, Gc, init=ck_cache)
    ck_cache.copy_(updated)
    new_tail = tcl.gather(window, tail_idx, Wn)
    tail_k.copy_(new_tail)
    return q_out


@tcl.kernel
def indexer_qk_broadcast(
    x: bf16[T, D].broadcast(),  # attention-HC mixed input of the layer (replicated)
    qk_w: bf16[Hn, Dix, D].broadcast(),  # index_qk_proj.weight [640,2048] viewed [5,128,2048] (q heads 0-3, k head 4)
    qn_w: bf16[Dix].broadcast(),
    kn_w: bf16[Dix].broadcast(),
    rope_q: bf16[T, Dhr, Ry, Rx].broadcast(),  # per-token RoPE table rows (rope_val_from_cos_sin)
    rope_g: bf16[Wg, Dhr, Ry, Rx].broadcast(),  # RoPE rows of the first token of every window group
    slot_idx: i32[T].broadcast(),
    group_idx: i32[Wg].broadcast(),
    tail_idx: i32[Gs].broadcast(),
    tail_k: tcl.MutTensor[bf16, [Gs, Dix]].broadcast(),  # in place (cache_scatter.py:7-18 idiom; broadcast distribution like every other operand of the kernel)
    ck_cache: tcl.MutTensor[bf16, [Gc, Dix]],  # in place (the compressed-key scatter result carries no chip layout, so no distribution suffix)
    Hq: tcl.Axis,  # q heads (output-only axis)
    Wn: tcl.Axis,  # key window rows (body-only axis)
    eps: tcl.constexpr[float],
) -> bf16[T, Hq, Dix].broadcast():
    tcl.static_assert(Hn.size == Hq.size + 1)
    tcl.static_assert(Gs.size == 4)
    tcl.static_assert(Wn.size == Wg.size * Gs.size)
    q_raw = _qk_body(x, qk_w, qn_w, kn_w, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail_k, ck_cache, T, D, Hn, Hq, Dix, Gs, Gc, Wn, Wg, Dhr, Ry, Rx, eps)
    q_out: bf16[T, Hq, Dix].broadcast() = tcl.reshape(q_raw)
    return q_out


@tcl.kernel
def indexer_qk_t_shard(
    x: bf16[T.o, T.i, D].shard(T.o),  # token-split block input (design section 5.2 "indexer input all_gather")
    qk_w: bf16[Hn, Dix, D].broadcast(),
    qn_w: bf16[Dix].broadcast(),
    kn_w: bf16[Dix].broadcast(),
    rope_q: bf16[T.org, Dhr, Ry, Rx].broadcast(),
    rope_g: bf16[Wg, Dhr, Ry, Rx].broadcast(),
    slot_idx: i32[T.org].broadcast(),
    group_idx: i32[Wg].broadcast(),
    tail_idx: i32[Gs].broadcast(),
    tail_k: tcl.MutTensor[bf16, [Gs, Dix]].broadcast(),
    ck_cache: tcl.MutTensor[bf16, [Gc, Dix]],
    T: tcl.SplitAxis,
    Hq: tcl.Axis,  # q heads (output-only axis)
    Wn: tcl.Axis,  # key window rows (body-only axis)
    eps: tcl.constexpr[float],
) -> bf16[T.org, Hq, Dix].broadcast():
    tcl.static_assert(Hn.size == Hq.size + 1)
    tcl.static_assert(Gs.size == 4)
    tcl.static_assert(Wn.size == Wg.size * Gs.size)
    gathered = tcl.all_gather(x, T.o)  # the only collective
    xb: bf16[T.org, D].broadcast() = tcl.reshape(gathered)
    q_raw = _qk_body(xb, qk_w, qn_w, kn_w, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail_k, ck_cache, T.org, D, Hn, Hq, Dix, Gs, Gc, Wn, Wg, Dhr, Ry, Rx, eps)
    q_out: bf16[T.org, Hq, Dix].broadcast() = tcl.reshape(q_raw)
    return q_out


# ====================================================================================================== U10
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
) -> (i32[T, A], i32[T, A], i32[T, K], i32[T]):
    """Returns (kv_gather_index i32[T,A], kv_valid i32[T,A] (1 live / 0 DUMMY), sel_groups i32[T,K] (group id, -1 invalid), n_valid_tokens i32[T])."""
    tcl.static_assert(A.size >= K.size * 4 + 3)
    Gs = tcl.Axis(GROUP)
    J = tcl.Axis(TAIL)
    K4 = tcl.Axis(K.size * 4)
    P = tcl.Axis(A.size - K.size * 4 - 3)
    ck = tcl.slice(ck_cache, Gc, 0, output_axis=G)  # [G, Dix], drop the trash row
    score = einsum_dpe(q, ck, [T, Hq, G], tcl.f32)  # contract Dix, f32 like HF q.float() @ k.float()
    group_score = _score_relu_sum(score, SCORE_SCALE, [Hq])  # [T, G] f32
    garange: i32[G] = tcl.arange(G, element_type=tcl.i32)
    gid: i32[T, G] = broadcast_to(garange, [T, G])  # [T, G] i32
    vmask = _valid_mask(gid, complete)  # all ones for g < complete[t]
    imask = _invert_mask(vmask)
    key = _score_key(group_score, vmask, imask)  # i32 [T, G]; invalid -1 (< every valid key >= 0)
    threshold = kth_key_radix1_impl(key, K, T, G)  # exact K-th largest key per row (SDK)
    keep = topk_keep_mask_impl(key, threshold, K, T, G)  # exactly K ones per row, ties in index order (SDK)
    sel = _compact_ids(gid, keep, K, [G])  # [T, K] group ids, positional order
    smask = _valid_mask(sel, complete)  # [T, K]
    simask = _invert_mask(smask)
    sel_groups = _and_or(sel, smask, simask)  # valid -> id, invalid -> -1
    sel_b: i32[T, K, Gs] = broadcast_to(sel, [T, K, Gs])
    offsets: i32[Gs] = tcl.arange(Gs, element_type=tcl.i32)
    tok = _token_slot(sel_b, offsets, smask)  # [T, K, Gs]
    tok_flat = tcl.reshape(tok, to=[T, K4])
    # tail: <= 3 tokens of the unfinished group (M:1235-1237): position complete*4 + j valid when < query_counts
    jvec: i32[J] = tcl.arange(J, element_type=tcl.i32)
    c4b: i32[T, J] = broadcast_to(complete4, [T, J])
    tpos = _add_i32(c4b, jvec)
    tmask = _valid_mask(tpos, query_counts)
    tail = _tail_slot(tpos, tmask)  # [T, J]
    pad: i32[T, P] = tcl.full(0, axes=[T, P], element_type=tcl.i32)
    kv_gather_index: i32[T, A] = tcl.concat([tok_flat, tail, pad], output_axis_at=(A, 1))
    kv_valid: i32[T, A] = positive_mask(kv_gather_index)
    n_valid: i32[T] = reduce_sum_i32(kv_valid, [A])
    return kv_gather_index, kv_valid, sel_groups, n_valid


# ====================================================================================================== UnitSpec plumbing
def _bind_qk(p: dict) -> dict:
    from furiosa.kernels.common.entrypoints.topology import chip_split

    T, chips, gcap = int(p["T"]), int(p.get("chips", 1)), int(p.get("Gcap", GCAP))
    wn, wg = window_geometry(T)
    b = {"D": HIDDEN, "Hn": HN, "Hq": HQ, "Dix": DIX, "Gs": GROUP, "Gc": gcap + 1, "Wn": wn, "Wg": wg, "Dhr": RHALF, "Ry": 2, "Rx": 2}
    b["T"] = chip_split(T, chips, "T") if chips > 1 else T
    return b


def _cfg(bindings: dict) -> dict:
    from furiosa.kernels.qwen3_5.entrypoints.config import get_tp_compiler_config

    return get_tp_compiler_config(bindings, {}, hierarchical_tactic_population=True)  # 'T' in bindings -> tokenwise config (reads only the keys)


def build_u9(shape: Shape):
    p = shape.params
    b = _bind_qk(p)
    fn = indexer_qk_t_shard if int(p.get("chips", 1)) > 1 else indexer_qk_broadcast
    return fn.instantiate(bindings=b, strict=True, config=_cfg(b), constexpr={"eps": float(p.get("eps", RMS_EPS))})


def build_u10(shape: Shape):
    p = shape.params
    T, gcap, k = int(p["T"]), int(p.get("Gcap", GCAP)), int(p.get("K", KGROUPS))
    b = {"T": T, "Hq": HQ, "Dix": DIX, "Gc": gcap + 1, "G": gcap, "A": int(p.get("A", A_PAD)), "K": k}
    return indexer_select.instantiate(bindings=b, strict=True, config=_cfg(b))


def build_u21(shape: Shape):
    a = int(shape.params.get("A", A_PAD))
    return lambda sel_pos: assemble_gather_and_mask(sel_pos, a)


def _stored_view(w: dict, key: str, stored: tuple, view: tuple) -> torch.Tensor:
    """Weight ``key`` as stored in the layout files (shape ``stored``) -> the kernel's host view ``view`` (same element order)."""
    t = w[key]
    if tuple(t.shape) != stored:
        raise ValueError(f"{key}: expected stored shape {stored}, got {tuple(t.shape)}")
    return t.reshape(view).contiguous()


def _hf_config(budget: int | None = None):
    import copy
    import os

    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    cfg = Qwen4MoeConfig.from_pretrained(os.environ.get("T103_SNAPSHOT", _SNAPSHOT)).text_config
    cfg = copy.deepcopy(cfg)
    if budget is not None:
        cfg.indexer_budget = budget
    return cfg


def synthetic_indexer_weights(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "self_attn.indexer.index_qk_proj.weight": (0.05 * torch.randn(HN * DIX, HIDDEN, generator=g)).to(torch.bfloat16),
        "self_attn.indexer.q_layernorm.weight": (0.1 * torch.randn(DIX, generator=g)).to(torch.bfloat16),
        "self_attn.indexer.k_layernorm.weight": (0.1 * torch.randn(DIX, generator=g)).to(torch.bfloat16),
    }


def hf_indexer(config, weights: dict[str, torch.Tensor], layer_idx: int = 3):
    """HF ``Qwen4MoeTextQSAIndexer`` on the meta device with the weights assigned (keys with or without the ``self_attn.indexer.`` prefix)."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    with torch.device("meta"):
        m = M.Qwen4MoeTextQSAIndexer(config, layer_idx)
    sd = {k.split("indexer.", 1)[-1]: v for k, v in weights.items()}
    m.load_state_dict(sd, strict=True, assign=True)
    m.requires_grad_(False)
    return m.eval()


@torch.no_grad()
def hf_indexer_run(config, weights: dict, x: torch.Tensor, pos0: int = 0):
    """One-shot (cache=None) HF indexer call over ``x [T,2048]`` bf16 with positions pos0..pos0+T-1. Captures with identity-guarded live wrappers:
    ``select_compression_indices`` (scores argument, result) and ``apply_rotary_pos_emb`` (q_rot then k_rot). Returns dict(indices [T,2051], scores [T,G] f32, q_rot [T,4,128], k_rot [G,128], cos, sin)."""
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    T = x.shape[0]
    mod = hf_indexer(config, weights)
    rot = M.Qwen4MoeTextRotaryEmbedding(config=config)
    xe = x.reshape(1, T, HIDDEN)
    pos = torch.arange(pos0, pos0 + T).view(1, 1, -1).expand(3, 1, -1)
    cos, sin = rot(xe, pos)
    mask = create_compression_mask(config=config, inputs_embeds=xe, attention_mask=None, cache=None)
    cap: dict = {"rope": []}
    orig_sel, orig_rope = M.select_compression_indices, M.apply_rotary_pos_emb
    if getattr(orig_sel, "_t103_wrapped", False) or getattr(orig_rope, "_t103_wrapped", False):
        raise RuntimeError("HF wrappers already installed")

    def sel(scores, *a, **kw):
        out = orig_sel(scores, *a, **kw)
        cap["scores"], cap["indices"] = scores.detach().clone(), out.detach().clone()
        return out

    def rope(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        out = orig_rope(q, k, cos=cos, sin=sin, unsqueeze_dim=unsqueeze_dim)
        cap["rope"].append(out.detach().clone())
        return out

    sel._t103_wrapped = rope._t103_wrapped = True
    M.select_compression_indices, M.apply_rotary_pos_emb = sel, rope
    try:
        mod(xe, (cos, sin), mask, cache=None)
    finally:
        M.select_compression_indices, M.apply_rotary_pos_emb = orig_sel, orig_rope
    q_rot, k_rot = cap["rope"][0], cap["rope"][1]  # the q call comes first (M:1329), the compressed-key call second (M:1346)
    return {"indices": cap["indices"][0], "scores": cap["scores"][0], "q_rot": q_rot[0], "k_rot": k_rot[0].reshape(-1, DIX), "cos": cos[0], "sin": sin[0]}


@torch.no_grad()
def _golden_capture(layer_state: dict, golden: dict, k_groups: int) -> dict:
    """HF derivation of the indexer call data of a layer from the runner golden (KN-002): x = output of the layer's attn HyperConnection (HF ``Qwen4MoeTextGatedResidual`` with the
    layer weights, via hc.reference_u2) applied to ``prev_hc_out`` (+ ``ple_out`` when the file has it, M:1547-1550); then one HF ``Qwen4MoeTextQSAIndexer`` call over the whole golden
    sequence (``hf_indexer_run``) and the raw (un-rotated) key rows ``index_qk_proj(x)[:, 512:640]``. The HF scores must reproduce ``golden['indexer_scores']`` (else error)."""
    hc = load_kernel_module("hc")
    tg = golden["prev_hc_out"].reshape(-1, 8192).shape[0]
    h = golden["prev_hc_out"].reshape(tg, 8192).to(torch.bfloat16)
    if "ple_out" in golden:
        h = h + golden["ple_out"].reshape(tg, 8192).to(torch.bfloat16)
    hw = hc._hc_weights(layer_state, hc.ATTN_HC, True)
    x, _ = hc.reference_u2(None, (h, hw["norm"].reshape(hc.HC_COUNT, HIDDEN), hw["down"], hw["up"], hw["inject"]))
    x = x.reshape(tg, HIDDEN).to(torch.bfloat16)
    names = ("index_qk_proj", "q_layernorm", "k_layernorm")
    w = {f"self_attn.indexer.{n}.weight": layer_state[f"self_attn.indexer.{n}.weight"] for n in names}
    cap = hf_indexer_run(_hf_config(k_groups * GROUP), w, x)
    qk_w = w["self_attn.indexer.index_qk_proj.weight"]
    cap["x"] = x
    cap["raw_k"] = torch.nn.functional.linear(x, qk_w)[:, HQ * DIX : HN * DIX].contiguous()
    gs = golden["indexer_scores"].reshape(tg, -1).double()
    hs = cap["scores"].reshape(tg, -1).double()
    if gs.shape != hs.shape:
        raise ValueError(f"HF indexer scores {tuple(hs.shape)} != golden indexer_scores {tuple(gs.shape)}")
    fin = torch.isfinite(gs) & torch.isfinite(hs)
    rel = float((hs[fin] - gs[fin]).norm() / gs[fin].norm())
    if rel > 0.05:
        raise ValueError(f"HF indexer over the golden sequence does not reproduce golden indexer_scores (rel_l2 {rel:.4g}): x derivation is wrong")
    cap["golden_scores_rel_l2"] = rel
    return cap


def _golden_call(layer_state, golden: dict, T: int, k_groups: int, gcap: int, p0_param: int | None = None) -> tuple[dict, dict]:
    """Runner golden (``prev_hc_out``, ``indexer_scores``, ``indexer_idx``, layer >= 1 of an indexed layer) -> (``make_inputs_u9`` golden dict, reference extra).
    Decode (T=1) = the LAST golden row as position p0 = Tg-1 with the state of a request that has run the previous Tg-1 tokens (tail_k = raw keys of the unfinished group,
    ck_cache = HF compressed keys of the complete groups); prefill (T>1) = the first T rows, p0 = 0, zero state. The call must end on a group boundary (p0+T divisible by 4)
    so that no partial-group row is written (the expected cache is then exact)."""
    for k in ("prev_hc_out", "indexer_scores", "indexer_idx"):
        if k not in golden:
            raise ValueError(f"indexer golden mode needs the indexed-layer golden keys prev_hc_out, indexer_scores, indexer_idx (missing {k}); use --layer <indexed layer> --golden")
    if layer_state is None:
        raise ValueError("indexer golden mode needs layer_state (self_attn.indexer.* and attn_hyper_connection.* weights): pass --layer N --state-prefix self_attn.indexer.,attn_hyper_connection.")
    cap = _golden_capture(layer_state, golden, k_groups)
    tg = cap["x"].shape[0]
    if T == 1:
        p0, n = tg - 1, 1
    elif p0_param is not None:  # chunk >= 1 of a long prompt: rows [p0, p0+T) with the state (compressed keys of groups < p0/4, tail) of the earlier rows
        if p0_param + T > tg:
            raise ValueError(f"golden has {tg} rows < p0 {p0_param} + T {T}; use a longer input set (L0)")
        p0, n = p0_param, T
    elif T <= tg:
        p0, n = 0, T
    else:  # golden shorter than the bucket: n = tg real rows, the bucket is padded on the right (zero x, RoPE rows of the padded positions); the runner compares the first n rows
        p0, n = 0, tg
    if (p0 + n) % GROUP:
        raise ValueError(f"golden call [{p0}, {p0 + n}) does not end on a group boundary (multiple of {GROUP})")
    rows = slice(p0, p0 + n)
    g0, r0, done = p0 // GROUP, p0 % GROUP, (p0 + n) // GROUP
    k_rot = cap["k_rot"].to(torch.bfloat16)
    tail = torch.zeros(GROUP, DIX, dtype=torch.bfloat16)
    tail[:r0] = cap["raw_k"][g0 * GROUP : p0]
    ck = torch.zeros(gcap + 1, DIX, dtype=torch.bfloat16)
    ck[:g0] = k_rot[:g0]
    ck_ref = ck.clone()
    ck_ref[g0:done] = k_rot[g0:done]
    x_rows, cos_rows, sin_rows = cap["x"][rows], cap["cos"][rows], cap["sin"][rows]
    if n < T:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M

        pos = torch.arange(n, T).view(1, 1, -1).expand(3, 1, -1)
        pc, ps = M.Qwen4MoeTextRotaryEmbedding(config=_hf_config(k_groups * GROUP))(torch.zeros(1, T - n, HIDDEN, dtype=torch.bfloat16), pos)
        x_rows = torch.cat([x_rows, torch.zeros(T - n, HIDDEN, dtype=x_rows.dtype)])
        cos_rows, sin_rows = torch.cat([cos_rows, pc[0]]), torch.cat([sin_rows, ps[0]])
    g = {"x": x_rows, "cos": cos_rows, "sin": sin_rows, "p0": p0, "n_valid": n, "tail_k": tail, "ck_cache": ck}
    extra = {"q_ref": cap["q_rot"][rows].to(torch.bfloat16).contiguous(), "ck_ref": ck_ref, "tail_ref": torch.zeros(GROUP, DIX, dtype=torch.bfloat16),
             "p0": p0, "n": n, "capture": cap, "golden_idx": golden["indexer_idx"].reshape(tg, -1)[rows].to(torch.int32).contiguous(), "scores": cap["scores"][rows],
             "golden_scores_rel_l2": cap["golden_scores_rel_l2"]}
    return g, extra


def make_inputs_u9(shape: Shape, layer_state: dict | None, golden: dict | None) -> tuple:
    """Kernel order: x, qk_w, qn_w, kn_w, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail_k, ck_cache. First call of a request (p0 = 0, zero state) unless golden gives
    ``p0``, ``n_valid``, ``tail_k``, ``ck_cache``. golden: dict(x=[T,2048] bf16 block input, cos/sin=[T,64] bf16 rows of the call's positions). Synthetic otherwise (seed 21)."""
    p = shape.params
    T, gcap = int(p["T"]), int(p.get("Gcap", GCAP))
    w = layer_state if layer_state is not None else synthetic_indexer_weights(5)
    g = golden or {}
    extra = None
    if "prev_hc_out" in g:
        g, extra = _golden_call(layer_state, g, T, int(p.get("K", KGROUPS)), gcap, p.get("p0"))
    elif golden is not None and "x" not in g:
        raise ValueError(f"U9 golden mode unsupported for golden keys {sorted(g)}: need prev_hc_out/indexer_scores/indexer_idx (runner) or x/cos/sin (simulator)")
    p0, n = int(g.get("p0", 0)), int(g.get("n_valid", T))
    if "x" in g:
        x = g["x"].reshape(T, HIDDEN).to(torch.bfloat16)
        cos, sin = g["cos"], g["sin"]
    else:
        x = torch.randn(T, HIDDEN, generator=torch.Generator().manual_seed(21)).to(torch.bfloat16)
        cfg = _hf_config(int(p.get("K", KGROUPS)) * GROUP)
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M

        pos = torch.arange(p0, p0 + T).view(1, 1, -1).expand(3, 1, -1)
        cs = M.Qwen4MoeTextRotaryEmbedding(config=cfg)(x.reshape(1, T, HIDDEN), pos)
        cos, sin = cs[0][0], cs[1][0]
    wn, wg = window_geometry(T)
    r0 = p0 % GROUP
    # group-start RoPE rows: position of window group i = (p0 // 4 + i) * 4; rows past the call come from the same table when given, else zeros (their keys are never complete)
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = _hf_config(int(p.get("K", KGROUPS)) * GROUP)
    gpos = ((p0 // GROUP + torch.arange(wg)) * GROUP).view(1, 1, -1).expand(3, 1, -1)
    gc, gs = M.Qwen4MoeTextRotaryEmbedding(config=cfg)(torch.zeros(1, wg, HIDDEN, dtype=torch.bfloat16), gpos)
    idx = host_indices(p0, n, T, gcap)
    tail_k = g.get("tail_k", torch.zeros(GROUP, DIX, dtype=torch.bfloat16)).clone()
    ck = g.get("ck_cache", torch.zeros(gcap + 1, DIX, dtype=torch.bfloat16)).clone()
    return KernelInputs((
        x.contiguous(), _stored_view(w, "self_attn.indexer.index_qk_proj.weight", (HN * DIX, HIDDEN), (HN, DIX, HIDDEN)),
        w["self_attn.indexer.q_layernorm.weight"].contiguous(), w["self_attn.indexer.k_layernorm.weight"].contiguous(),
        rope_val_from_cos_sin(cos, sin).contiguous(), rope_val_from_cos_sin(gc[0], gs[0]).contiguous(),
        idx["slot_idx"], idx["group_idx"], idx["tail_idx"], tail_k, ck,
    ), reference_extra=extra)


@torch.no_grad()
def _hf_capture_u9(shape: Shape, inputs: tuple, config=None) -> dict:
    """Full HF capture of a first-call U9 call (cache=None; zero tail, p0 = 0): dict(indices [T,2051], scores [T,G] f32, q_rot [T,4,128], k_rot [G,128], cos, sin)."""
    x, qk_w, qn, kn = inputs[:4]
    if bool(inputs[9].abs().max() != 0) or int(inputs[6][0]) != 0:
        raise ValueError("reference_u9: first call of a request only (zero tail, slot 0 first)")
    cfg = config or _hf_config(int(shape.params.get("K", KGROUPS)) * GROUP)
    w = {"self_attn.indexer.index_qk_proj.weight": qk_w.reshape(HN * DIX, HIDDEN), "self_attn.indexer.q_layernorm.weight": qn, "self_attn.indexer.k_layernorm.weight": kn}
    return hf_indexer_run(cfg, w, x)


@torch.no_grad()
def reference_u9(shape: Shape, inputs: tuple, config=None):
    """HF reference of a first-call U9: (q_rot [T,4,128], k_rot [ceil(T/4),128]) captured from HF ``Qwen4MoeTextQSAIndexer`` (cache=None; zero tail, p0 = 0)."""
    out = _hf_capture_u9(shape, inputs, config)
    return out["q_rot"], out["k_rot"][: -(-inputs[0].shape[0] // GROUP)]


@torch.no_grad()
def reference_u9_runner(shape: Shape, inputs: tuple):
    """Runner-keyed reference of U9 (the runner compares ``out0`` and the in-place ``mut__<name>`` tensors): q_rot, the expected ``ck_cache`` and the expected ``tail_k`` after the call.
    Golden mode: HF values of ``make_inputs_u9`` (``reference_extra``). Synthetic first call (T divisible by 4): HF capture of the same x."""
    extra = getattr(inputs, "reference_extra", None)
    if extra and "q_ref" in extra:
        return {"out0": extra["q_ref"], "mut__ck_cache": extra["ck_ref"], "mut__tail_k": extra["tail_ref"]}
    t = int(inputs[0].shape[0])
    if t % GROUP:
        raise ValueError(f"reference_u9_runner: synthetic call T={t} does not end on a group boundary")
    q, k = reference_u9(shape, inputs)
    ck = inputs[10].clone()
    ck[: t // GROUP] = k[: t // GROUP].to(ck.dtype)
    return {"out0": q, "mut__ck_cache": ck, "mut__tail_k": torch.zeros_like(inputs[9])}


def make_inputs_u10(shape: Shape, layer_state: dict | None, golden: dict | None) -> KernelInputs:
    """Kernel order: q, ck_cache, complete, complete4, query_counts. Inputs are the HF-captured U9 results of the same x (q_rot, k_rot) so that U10 is judged on its own
    (golden=None: synthetic x seed 21 as in make_inputs_u9; golden: dict(x, cos, sin)). Returns a ``spec.KernelInputs``: the 5 kernel arguments plus
    ``reference_extra`` = the HF capture of the same call (scores f32 [T,G], indices [T,2051], q_rot, k_rot) that ``reference_u10`` and the simulator read."""
    p = shape.params
    T, gcap = int(p["T"]), int(p.get("Gcap", GCAP))
    if golden is not None and "prev_hc_out" in golden:
        g, ex = _golden_call(layer_state, golden, T, int(p.get("K", KGROUPS)), gcap, p.get("p0"))
        p0, n = ex["p0"], ex["n"]
        cap = ex["capture"]
        done = (p0 + n) // GROUP
        ck = torch.zeros(gcap + 1, DIX, dtype=torch.bfloat16)
        ck[:done] = cap["k_rot"][:done].to(torch.bfloat16)
        idx = host_indices(p0, n, T, gcap)  # padded queries (rows n..T-1): complete = 0, query_counts = 0 (all slots invalid)
        q = ex["q_ref"]
        if n < T:
            q = torch.cat([q, torch.zeros(T - n, *q.shape[1:], dtype=q.dtype)])
        hf = {"indices": ex["golden_idx"], "scores": ex["scores"], "p0": p0, "n": n, "golden_scores_rel_l2": ex["golden_scores_rel_l2"]}
        return KernelInputs((q, ck, idx["complete"], idx["complete4"], idx["query_counts"]), reference_extra=hf)
    if golden is not None:
        raise ValueError(f"U10 golden mode unsupported for golden keys {sorted(golden)}: need prev_hc_out/indexer_scores/indexer_idx (runner) or x/cos/sin (simulator)")
    u9 = make_inputs_u9(Shape("u9", {"T": T, "K": p.get("K", KGROUPS), "Gcap": gcap}), layer_state, golden)
    hf = _hf_capture_u9(Shape("u9", {"T": T, "K": p.get("K", KGROUPS)}), u9)
    ref_q, ref_k = hf["q_rot"], hf["k_rot"][: -(-T // GROUP)]
    ck = torch.zeros(gcap + 1, DIX, dtype=torch.bfloat16)
    ck[: ref_k.shape[0]] = ref_k.to(torch.bfloat16)
    idx = host_indices(0, T, T, gcap)
    return KernelInputs((ref_q.to(torch.bfloat16).contiguous(), ck, idx["complete"], idx["complete4"], idx["query_counts"]), reference_extra=hf)


def reference_u10(shape: Shape, inputs: tuple):
    """HF selection (M:1182-1244) of the same call: indices [T,2051] int32 (position, -1 invalid) captured by make_inputs_u10 and carried in ``inputs.reference_extra``."""
    extra = getattr(inputs, "reference_extra", None)
    if not extra or "indices" not in extra:
        raise RuntimeError("reference_u10: inputs must be the spec.KernelInputs returned by make_inputs_u10 (it carries the HF capture in reference_extra)")
    return extra["indices"]


def reference_u10_runner(shape: Shape, inputs: tuple):
    """Runner-keyed reference of U10 (out0..out3 = kv_gather_index, kv_valid, sel_groups, n_valid) rebuilt from the HF selection ``indices`` (positions, -1 invalid) in the kernel's
    layout: the first 4*K entries hold the tokens of the selected groups in group order (valid groups first, 4 per group), then 3 tail slots, then zero padding.
    Sparse rows (complete groups > K) are rebuilt the same way from the HF group set: the kernel compacts the kept groups in POSITIONAL order (filter_compaction), so the expected layout is a
    positional-order fact; a group at the s512 boundary that NPU and HF rank differently shows up as a mismatch here (band rule of DEC-081 is the judge's, not this check)."""
    extra = getattr(inputs, "reference_extra", None)
    if not extra or "indices" not in extra:
        raise RuntimeError("reference_u10_runner: inputs must be the spec.KernelInputs returned by make_inputs_u10 (it carries the HF selection in reference_extra)")
    hf = extra["indices"].reshape(-1, extra["indices"].shape[-1])
    t_rows = hf.shape[0]
    complete = inputs[2]
    k, a = int(shape.params.get("K", KGROUPS)), int(shape.params.get("A", A_PAD))
    kv = torch.zeros(t_rows, a, dtype=torch.int32)
    sel = torch.full((t_rows, k), -1, dtype=torch.int32)
    for t in range(t_rows):
        c = int(complete[t])
        pos = sorted(int(v) for v in hf[t].tolist() if v >= 0)
        groups = sorted({q // GROUP for q in pos if q < GROUP * c})
        if len(groups) > k:
            raise ValueError(f"reference_u10_runner: row {t} HF selection holds {len(groups)} groups > K={k}")
        rank = {gid: i for i, gid in enumerate(groups)}
        for q in pos:
            if q < GROUP * c:
                kv[t, rank[q // GROUP] * GROUP + q % GROUP] = q + 1
            else:
                j = q - GROUP * c
                if j >= TAIL:
                    raise ValueError(f"reference_u10_runner: row {t} position {q} is not in a complete group nor in the {TAIL}-token tail")
                kv[t, GROUP * k + j] = q + 1
        sel[t, : len(groups)] = torch.tensor(groups, dtype=torch.int32)
    valid = (kv > 0).to(torch.int32)
    return {"out0": kv, "out1": valid, "out2": sel, "out3": valid.sum(-1).to(torch.int32)}


def reference_u21(shape: Shape, inputs: tuple):
    """Independent explicit-loop reference of the glue: HF positions ``sel_pos int32[B,Ksel]`` (-1 invalid) -> (kv_gather_index i32[B,a] = position + 1, DUMMY 0 padding; mask bool[B,1,a]).
    ``inputs = (sel_pos,)`` comes from make_inputs_u21 (HF ``select_compression_indices`` call or the golden ``indexer_idx`` row)."""
    sel = inputs[0]
    a = int(shape.params.get("A", A_PAD))
    b, ks = sel.shape
    idx = torch.zeros(b, a, dtype=torch.int32)
    mask = torch.zeros(b, 1, a, dtype=torch.bool)
    for r in range(b):
        for j, v in enumerate(sel[r].tolist()):
            if v >= 0:
                idx[r, j] = v + 1
                mask[r, 0, j] = True
    return idx, mask


def make_inputs_u21(shape: Shape, layer_state: dict | None, golden: dict | None) -> tuple:
    """(sel_pos int32 [1,2051]) = HF ``select_compression_indices`` for a decode query with c visible tokens (shape.params['c'], default 1500; <= 2051) on random scores.
    Runner golden (needs ``indexer_idx`` of an indexed layer): the LAST golden row of the HF selection."""
    if golden is not None:
        if "indexer_idx" not in golden:
            raise ValueError(f"U21 golden mode unsupported for golden keys {sorted(golden)}: need indexer_idx (an indexed layer, e.g. --layer 3)")
        return (golden["indexer_idx"].reshape(-1, golden["indexer_idx"].shape[-1])[-1:].to(torch.int32).contiguous(),)
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    c = int(shape.params.get("c", 1500))
    g = torch.Generator().manual_seed(31)
    scores = torch.randn(1, 1, c // GROUP + 1, generator=g).abs()
    counts = torch.arange(0, c + 1, dtype=torch.int32).view(1, -1)  # cumulative valid counts, M mask convention (MU:1643-1697)
    idx = M.select_compression_indices(scores, counts, BUDGET, GROUP)  # full cumulative counts: ranks are mapped by searchsorted over the whole mask (M:1240-1244)
    return (idx.reshape(1, -1).to(torch.int32),)


_PRE = [256, 1024, 2048]
_CHUNKS = (("c1", 2048), ("c4352", 4352))  # same compiled program as P256, rows [p0, p0+256) of the L0 golden: chunk >= 1 of a long prompt (design section 4)
_QK_SHAPES = (Shape("decode", {"T": 1, "chips": 1}),) + tuple(Shape(f"P{p}", {"T": p, "chips": 2}) for p in _PRE) + tuple(Shape(f"P256_{n}", {"T": 256, "chips": 2, "p0": p0}) for n, p0 in _CHUNKS)
_SEL_SHAPES = (Shape("decode", {"T": 1}),) + tuple(Shape(f"P{p}", {"T": p}) for p in _PRE) + tuple(Shape(f"P256_{n}", {"T": 256, "p0": p0}) for n, p0 in _CHUNKS)
UNITS: dict[str, UnitSpec] = {
    "U9": UnitSpec(
        unit="U9", kind="N", shapes=_QK_SHAPES, build=build_u9, make_inputs=make_inputs_u9, reference=reference_u9_runner,
        tol_keys=(("p3_op", "indexer", "delta_layer"), ("p3_op", "rmsnorm_linear_bf16_small_ops"), ("p4_layer", "indexed_attention", "block_out.rel_l2")),  # last = the block rel_l2 the simulator check uses (0.037)
        collectives_per_call=1,  # max over shapes. indexer_qk_t_shard (P*): tcl.all_gather(x, T.o) = 1; the decode kernel indexer_qk_broadcast has 0
        collectives_by_shape={"decode": 0, "P256": 1, "P1024": 1, "P2048": 1},
        weight_layout_notes=(
            "layout_manifest.json marks self_attn.indexer.* 'unverified' (HF layout, replicated). Expected views (no copy): index_qk_proj.weight [640,2048] -> [5,128,2048] (rows 0-511 = q heads 0-3, rows 512-639 = k head), "
            "q_layernorm.weight/k_layernorm.weight [128] as stored (zero-centered gains, kernel applies 1+w). State tensors are runner-owned: tail_k bf16[4,128] (zeros at request start), "
            "ck_cache bf16[Gcap+1,128] per indexed layer (zeros at request start; row Gcap = trash)."
        ),
        sources=("HF modeling_qwen4_moe.py:1116-1179, 1303-1353", "SDK kernels/qwen3_5/common/rope.py:12-33, kernels/common/naive/cache_scatter.py:7-18"),
    ),
    "U10": UnitSpec(
        unit="U10", kind="N", shapes=_SEL_SHAPES, build=build_u10, make_inputs=make_inputs_u10, reference=reference_u10_runner,
        tol_keys=(("p3_op", "indexer", "delta_layer"),),  # DEC-081 band: judge.judge_indexer(gold_scores, sel_groups, 4, K, delta); dense regime exact
        collectives_per_call=0, collectives_by_shape={s.name: 0 for s in _SEL_SHAPES},
        weight_layout_notes="no weights; inputs q (U9 output) and ck_cache (U9 state) in the layout of U9.",
        sources=("HF modeling_qwen4_moe.py:1182-1244, 1356-1359", "SDK kernels/common/topk_select.py:104-169, kernels/common/topk.py:65-68"),
    ),
    "U21": UnitSpec(
        unit="U21", kind="G", shapes=(Shape("dense_decode", {"T": 1, "c": 1500}), Shape("dense_decode_c2051", {"T": 1, "c": 2051}), Shape("batch256", {"T": 256, "c": 1500})),
        build=build_u21, make_inputs=make_inputs_u21, reference=reference_u21,
        tol_keys=(), collectives_per_call=0, collectives_by_shape={"dense_decode": 0, "dense_decode_c2051": 0, "batch256": 0},  # exact (0 error): selection set equals range(c) in the dense regime
        weight_layout_notes="no weights; physical slot = position + 1, DUMMY slot 0.",
        sources=("HF modeling_qwen4_moe.py:1182-1244", "SDK kernels/common/ops/attention_mask.py:9-10, kernels/common/attention/__init__.py:52-92"),
    ),
}
