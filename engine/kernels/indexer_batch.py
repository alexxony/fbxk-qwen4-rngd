"""TASK-107 U9b / U10b: batched-decode (B rows, one decode token per row) variants of the sparse-attention indexer U9 / U10 (kernels/indexer.py) on the request-state
pool of DEC-090 section 1/3 (design handoff/serving/task107/BATCH_DESIGN_DRAFT.md section 1-3).

Pool layout (row b <-> region b, DEC-090 section 1):
  * KV slots       ``[B*32769]``: slot of position p of row b = b*32769 + p + 1, region DUMMY = b*32769 (B=1 convention slot = p + 1, DUMMY 0, indexer.py:16).
  * compressed keys ``ck_pool bf16[B*(Gcap+1), 128]``: region b = rows b*(Gcap+1) .. b*(Gcap+1)+Gcap-1, trash row b*(Gcap+1)+Gcap (Gcap 8192 -> stride 8193).
  * tail           ``tail_pool bf16[B*4, 128]``: rows b*4 .. b*4+3 = raw keys of the unfinished group of row b.

U9b ``indexer_qk_pool``: same body as U9 ``_qk_body`` (indexer.py:214-239; helpers ``_partial_rope``, ``_group_mean_bf16`` imported) with T = B rows and FLAT pool indices from
    the host (``host_indices_batch``). Key window = ``[tail_pool (B*4 rows) | 4 zero rows]`` (BWn = 4B+4 rows, BWg = B+1 groups): window group b (< B) is the tail group of
    row b, group B is one shared all-zero group. The B=1 window of a decode call is ``[tail | 4 zeros]`` (window_geometry(1) = (8, 2), indexer.py:104-107); here the B per-row
    zero groups are merged into one because the zero group is only read by the new-tail gather of rows whose group completes (B=1 ``tail_idx`` 4..7, indexer.py:118-119) and its
    compressed row (rms_norm/RoPE of 0 = 0) goes to a trash row. Host indices: ``slot_idx[b] = 4b + p%4``, ``group_idx[b] = b*(Gcap+1) + p//4``, ``group_idx[B]`` = trash row of
    row B-1, ``tail_idx[4b+j] = 4b+j`` (group not complete) or ``4B+j`` (group completes -> zero tail).
    Difference from B=1 recorded here: B=1 also writes the zero group's compressed row (all zeros) into ck row g0+1 (indexer.py:117); U9b sends it to a trash row. Row g0+1 is
    >= complete, so U10/U10b never score it (indexer.py:316).
U10b ``indexer_select_pool``: U10 body (indexer.py:306-338, helpers imported) with T = B rows and the score einsum ``q[B,Hq,Dix] x ck[B,G,Dix] -> [B,Hq,G]`` (B = batch axis of
    the DPE contraction, contracted Dix). ck_pool is reshaped ``[B*Gc, Dix] -> [B, Gc, Dix]`` (region b = batch row b, no index). einsum_dpe batch-axis evidence (static):
    ``tcl.operation.contract(lhs, rhs, to=...)`` keeps every axis named in ``to`` (furiosa/tcl/_type_inference.py:2209-2236 infer_from_dpe_context: reduced = operand axes not in
    ``to``); an axis shared by both operands and kept in ``to`` is a batch axis, used by SDK ``sdpa_bf16_sharded`` (kernels/common/attention/__init__.py:97-119, B shared by
    query/key and kept) and already by U9 (indexer.py:209, T shared by x and rope_val). ``kv_valid`` (``positive_mask``) and ``n_valid`` are computed on the row-local index
    (slot = p + 1, DUMMY 0) BEFORE ``slot_base i32[B]`` (= b*32769) is added to every entry, so invalid entries become the row's own DUMMY b*32769 (DEC-090 section 3 bold rule).
Host helpers: pool geometry, slot/ck/tail row functions, ``host_indices_batch`` (all per-row offsets), ``decode_rows`` (padding rows of DEC-090 section 5: EOS input, fixed
    position, query_counts >= 1, p <= 32767 checked).
[미확인] (no NPU run): compile/RSS of the pool shapes, ``tcl.reshape`` of a [B*Gc, Dix] kernel argument into [B, Gc, Dix] on the device, scatter/gather on the pool-sized axes.
"""
from __future__ import annotations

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
from spec import KernelInputs, Shape, UnitSpec, load_kernel_module  # noqa: E402  (kernels/spec.py, same directory)

_ix = load_kernel_module("indexer")  # B=1 module: constants, tensor operations and the RoPE helper are reused, not copied
HIDDEN, HQ, HN, DIX, ROT, RHALF, GROUP, TAIL = _ix.HIDDEN, _ix.HQ, _ix.HN, _ix.DIX, _ix.ROT, _ix.RHALF, _ix.GROUP, _ix.TAIL
KGROUPS, A_PAD, GCAP, RMS_EPS, SCORE_SCALE = _ix.KGROUPS, _ix.A_PAD, _ix.GCAP, _ix.RMS_EPS, _ix.SCORE_SCALE
_partial_rope, _group_mean_bf16, _score_relu_sum = _ix._partial_rope, _ix._group_mean_bf16, _ix._score_relu_sum
_valid_mask, _invert_mask, _score_key, _and_or = _ix._valid_mask, _ix._invert_mask, _ix._score_key, _ix._and_or
_compact_ids, _token_slot, _add_i32, _tail_slot = _ix._compact_ids, _ix._token_slot, _ix._add_i32, _ix._tail_slot

CTX = 32768  # context capacity per request (DEC-089 C=32768)
REGION_SLOTS = CTX + 1  # KV slots per region (slot 0 of the region = DUMMY)
MAX_POS = CTX - 1  # 32767: highest decode position (slot b*32769 + 32768 is the last slot of region b)

# ruff: noqa: F821  (axis symbols parsed by TCL)


# ====================================================================================================== host side (pool indices)
def pool_geometry(B: int, gcap: int = GCAP) -> dict[str, int]:
    """Row counts of the pool tensors and of the U9b key window for B rows."""
    return {"Nb": B * REGION_SLOTS, "Gc": gcap + 1, "Gp": B * (gcap + 1), "Bt": B * GROUP, "BWn": B * GROUP + GROUP, "BWg": B + 1}


def region_bases(B: int) -> torch.Tensor:
    """``i32[B]`` region base of every row: b*32769 (= the row's DUMMY slot)."""
    return (torch.arange(B, dtype=torch.int64) * REGION_SLOTS).to(torch.int32)


def kv_slot(b: int, p: int) -> int:
    """Physical KV slot of position p of row b."""
    return b * REGION_SLOTS + p + 1


def ck_row(b: int, g: int, gcap: int = GCAP) -> int:
    """ck_pool row of compressed group g of row b (overflow g >= gcap -> the row's trash row)."""
    return b * (gcap + 1) + min(g, gcap)


def tail_row(b: int, j: int) -> int:
    return b * GROUP + j


def check_positions(positions, gcap: int = GCAP) -> list[int]:
    """Decode positions of the B rows as ints; every one must lie in [0, min(32767, 4*gcap - 1)] (DEC-090 section 5: the host checks p <= 32767; the group of p must be a
    scored row < gcap). Raises ValueError otherwise."""
    pos = [int(p) for p in positions]
    hi = min(MAX_POS, GROUP * gcap - 1)
    bad = [(b, p) for b, p in enumerate(pos) if not 0 <= p <= hi]
    if bad:
        raise ValueError(f"decode positions outside [0, {hi}] (row, p): {bad}")
    return pos


def host_indices_batch(positions, gcap: int = GCAP) -> dict[str, torch.Tensor]:
    """Per-step index vectors of U9b / U10b (and the U8 KV scatter slots) for B rows, row b decoding position ``positions[b]`` (one token per row).
    U9b: ``slot_idx i32[B]`` (window row of the new key), ``group_idx i32[B+1]`` (ck_pool row of every window group), ``tail_idx i32[4B]`` (window row of every new tail row).
    U10b: ``complete``, ``complete4``, ``query_counts`` (= p + 1 >= 1), ``slot_base`` i32[B]. U8: ``kv_scatter_index i32[B]`` = b*32769 + p + 1."""
    pos = check_positions(positions, gcap)
    B = len(pos)
    if B < 1:
        raise ValueError("host_indices_batch: at least one row")
    slot = torch.empty(B, dtype=torch.int32)
    gidx = torch.empty(B + 1, dtype=torch.int32)
    tidx = torch.empty(B * GROUP, dtype=torch.int32)
    for b, p in enumerate(pos):
        r0, g0 = p % GROUP, p // GROUP
        slot[b] = b * GROUP + r0
        gidx[b] = ck_row(b, g0, gcap)
        done = (r0 + 1) == GROUP  # the new key completes group g0 -> the new tail is the zero group
        for j in range(GROUP):
            tidx[b * GROUP + j] = (B * GROUP + j) if done else (b * GROUP + j)
    gidx[B] = ck_row(B - 1, gcap, gcap)  # shared zero group -> trash row of the last row (its value is 0, never scored)
    p_t = torch.tensor(pos, dtype=torch.int32)
    qc = p_t + 1
    comp = qc // GROUP
    base = region_bases(B)
    return {"slot_idx": slot, "group_idx": gidx, "tail_idx": tidx, "complete": comp, "complete4": comp * GROUP, "query_counts": qc, "slot_base": base,
            "kv_scatter_index": base + qc}


def decode_rows(positions, tokens, active, eos_id: int) -> tuple[list[int], list[int]]:
    """Rows of one batched decode step (DEC-090 section 5): active rows keep (position, token); inactive (empty or finished) rows get the EOS token at their FIXED position
    (the caller passes the frozen position, 0 for a row that never held a request; it is never advanced), so query_counts = p + 1 >= 1. Raises if no row is active (the
    scheduler must not run a batched step then) or a position is outside [0, 32767]."""
    if not any(active):
        raise ValueError("decode_rows: no active row (DEC-090 section 5: skip the batched step)")
    if not (len(positions) == len(tokens) == len(active)):
        raise ValueError("decode_rows: positions, tokens, active must have one entry per row")
    pos = check_positions(positions)
    return pos, [int(t) if a else int(eos_id) for t, a in zip(tokens, active)]


# ====================================================================================================== U9b
@tcl.kernel
def indexer_qk_pool(
    x: bf16[B, D].broadcast(),  # attention-HC mixed input, one decode token per row (replicated)
    qk_w: bf16[Hn, Dix, D].broadcast(),  # index_qk_proj.weight [640,2048] viewed [5,128,2048]
    qn_w: bf16[Dix].broadcast(),
    kn_w: bf16[Dix].broadcast(),
    rope_q: bf16[B, Dhr, Ry, Rx].broadcast(),  # RoPE row of each row's position
    rope_g: bf16[BWg, Dhr, Ry, Rx].broadcast(),  # RoPE row of the first token of each row's current group; row B (zero group) any value
    slot_idx: i32[B].broadcast(),  # 4b + p%4
    group_idx: i32[BWg].broadcast(),  # b*(Gcap+1) + p//4; [B] = a trash row
    tail_idx: i32[Bt].broadcast(),  # 4b + j (group not complete) or 4B + j (group completes)
    tail_pool: tcl.MutTensor[bf16, [Bt, Dix]].broadcast(),  # in place, B*4 rows
    ck_pool: tcl.MutTensor[bf16, [Gp, Dix]],  # in place, B*(Gcap+1) rows (no distribution suffix, like U9 ck_cache indexer.py:252)
    Hq: tcl.Axis,  # q heads (output-only axis)
    BWn: tcl.Axis,  # key window rows 4B + 4 (body-only axis)
    eps: tcl.constexpr[float],
) -> bf16[B, Hq, Dix].broadcast():
    tcl.static_assert(Hn.size == Hq.size + 1)
    tcl.static_assert(Bt.size == B.size * 4)
    tcl.static_assert(BWg.size == B.size + 1)
    tcl.static_assert(BWn.size == BWg.size * 4)
    One = tcl.Axis(1)
    Gs = tcl.Axis(GROUP)
    RotA = tcl.Axis(ROT)
    Pass = tcl.Axis(DIX - ROT)
    Zp = tcl.Axis(BWn.size - Bt.size)
    qk = einsum_dpe(x, qk_w, [B, Hn, Dix], tcl.bf16)  # contract D (indexer.py:219)
    q = tcl.slice(qk, Hn, 0, output_axis=Hq)
    k1 = tcl.slice(qk, Hn, Hq.size, output_axis=One)
    k = tcl.reshape(k1, to=[B, Dix])
    q_n = rms_norm_bf16(q, qn_w, [Dix], eps, float(Dix.size), one_centered=True)
    q_raw = _partial_rope(q_n, rope_q, [B, Hq], Dix, RotA, Pass, Rx, Dhr, Ry)
    # key window [tail_pool | zero group] with each row's new key scattered into its own tail group (indexer.py:226-228)
    zeros = tcl.full(0.0, axes=[Zp, Dix], element_type=tcl.bf16)
    window0 = tcl.concat([tail_pool, zeros], output_axis_at=(BWn, 0))
    window = tcl.scatter(k, slot_idx, BWn, init=window0)
    groups = tcl.reshape(window, to=[BWg, Gs, Dix])
    k_mean = _group_mean_bf16(groups, [Gs])
    k_n = rms_norm_bf16(k_mean, kn_w, [Dix], eps, float(Dix.size), one_centered=True)
    k_rot = _partial_rope(k_n, rope_g, [BWg], Dix, RotA, Pass, Rx, Dhr, Ry)
    updated = tcl.scatter(k_rot, group_idx, Gp, init=ck_pool)  # flat pool rows (region base added by the host)
    ck_pool.copy_(updated)
    new_tail = tcl.gather(window, tail_idx, BWn)  # [Bt, Dix] in pool order
    tail_pool.copy_(new_tail)
    q_out: bf16[B, Hq, Dix].broadcast() = tcl.reshape(q_raw)
    return q_out


# ====================================================================================================== U10b
@tcl.kernel
def indexer_select_pool(
    q: bf16[B, Hq, Dix].broadcast(),  # U9b output
    ck_pool: bf16[Gp, Dix].broadcast(),  # B*Gc rows; region b rows [0, G) are scored
    complete: i32[B].broadcast(),
    complete4: i32[B].broadcast(),
    query_counts: i32[B].broadcast(),  # p + 1 (>= 1, also for padding rows)
    slot_base: i32[B].broadcast(),  # b*32769
    Gc: tcl.Axis,  # region stride Gcap + 1 (body-only axis)
    K: tcl.Axis,  # groups kept (512; reduced in simulator shapes)
    G: tcl.Axis,  # scored groups (Gcap; body-only axis)
    A: tcl.Axis,  # gather width (output-only axis)
) -> (i32[B, A], i32[B, A], i32[B, K], i32[B]):
    """Returns (kv_gather_index i32[B,A] pool slots, DUMMY = b*32769; kv_valid i32[B,A] (1 live / 0 DUMMY); sel_groups i32[B,K] (group id in the row's region, -1 invalid);
    n_valid_tokens i32[B])."""
    tcl.static_assert(A.size >= K.size * 4 + 3)
    tcl.static_assert(Gp.size == B.size * Gc.size)
    Gs = tcl.Axis(GROUP)
    J = tcl.Axis(TAIL)
    K4 = tcl.Axis(K.size * 4)
    P = tcl.Axis(A.size - K.size * 4 - 3)
    ck3 = tcl.reshape(ck_pool, to=[B, Gc, Dix])  # region b = batch row b
    ck = tcl.slice(ck3, Gc, 0, output_axis=G)  # [B, G, Dix], drop each region's trash row
    score = einsum_dpe(q, ck, [B, Hq, G], tcl.f32)  # batch axis B, contract Dix (f32 like HF q.float() @ k.float())
    group_score = _score_relu_sum(score, SCORE_SCALE, [Hq])  # [B, G] f32
    garange: i32[G] = tcl.arange(G, element_type=tcl.i32)
    gid: i32[B, G] = broadcast_to(garange, [B, G])
    vmask = _valid_mask(gid, complete)
    imask = _invert_mask(vmask)
    key = _score_key(group_score, vmask, imask)
    threshold = kth_key_radix1_impl(key, K, B, G)  # per row (SDK)
    keep = topk_keep_mask_impl(key, threshold, K, B, G)
    sel = _compact_ids(gid, keep, K, [G])  # [B, K] group ids, positional order
    smask = _valid_mask(sel, complete)
    simask = _invert_mask(smask)
    sel_groups = _and_or(sel, smask, simask)
    sel_b: i32[B, K, Gs] = broadcast_to(sel, [B, K, Gs])
    offsets: i32[Gs] = tcl.arange(Gs, element_type=tcl.i32)
    tok = _token_slot(sel_b, offsets, smask)  # row-local slot p + 1, 0 = DUMMY
    tok_flat = tcl.reshape(tok, to=[B, K4])
    jvec: i32[J] = tcl.arange(J, element_type=tcl.i32)
    c4b: i32[B, J] = broadcast_to(complete4, [B, J])
    tpos = _add_i32(c4b, jvec)
    tmask = _valid_mask(tpos, query_counts)
    tail = _tail_slot(tpos, tmask)
    pad: i32[B, P] = tcl.full(0, axes=[B, P], element_type=tcl.i32)
    kv_local: i32[B, A] = tcl.concat([tok_flat, tail, pad], output_axis_at=(A, 1))
    kv_valid: i32[B, A] = positive_mask(kv_local)  # BEFORE slot_base (DEC-090 section 3): b*32769 > 0 would count DUMMY entries of rows >= 1 as live
    n_valid: i32[B] = reduce_sum_i32(kv_valid, [A])
    base_b: i32[B, A] = broadcast_to(slot_base, [B, A])
    kv_gather_index: i32[B, A] = _add_i32(kv_local, base_b)  # invalid entries -> b*32769 (the row's own DUMMY)
    return kv_gather_index, kv_valid, sel_groups, n_valid


# ====================================================================================================== build
def bind_u9b(B: int, gcap: int = GCAP) -> dict:
    g = pool_geometry(B, gcap)
    return {"B": B, "D": HIDDEN, "Hn": HN, "Hq": HQ, "Dix": DIX, "Gp": g["Gp"], "Bt": g["Bt"], "BWn": g["BWn"], "BWg": g["BWg"], "Dhr": RHALF, "Ry": 2, "Rx": 2}


def bind_u10b(B: int, gcap: int = GCAP, k: int = KGROUPS, a: int = A_PAD) -> dict:
    return {"B": B, "Hq": HQ, "Dix": DIX, "Gp": B * (gcap + 1), "Gc": gcap + 1, "G": gcap, "A": a, "K": k}


def build_u9b(shape: Shape):
    """shape.params: B, Gcap (default 8192), eps. Tokenwise compiler config like U9 (rows are decode tokens; ``_cfg`` reads only the dispatch keys, indexer.py:353-356)."""
    p = shape.params
    b = bind_u9b(int(p["B"]), int(p.get("Gcap", GCAP)))
    return indexer_qk_pool.instantiate(bindings=b, strict=True, config=_ix._cfg({"T": b["B"]}), constexpr={"eps": float(p.get("eps", RMS_EPS))})


def build_u10b(shape: Shape):
    """shape.params: B, Gcap (8192), K (512), A (2056)."""
    p = shape.params
    b = bind_u10b(int(p["B"]), int(p.get("Gcap", GCAP)), int(p.get("K", KGROUPS)), int(p.get("A", A_PAD)))
    return indexer_select_pool.instantiate(bindings=b, strict=True, config=_ix._cfg({"T": b["B"]}))


# ====================================================================================================== UnitSpec plumbing (kernels/spec.py contract, runner/run_unit.py)
# Decode position of every row per shape (DEC-090 R-B2: a dense row (c <= 2051) and sparse rows in one batch; *_swap = the same requests with row 0 <-> highest row).
# All positions are < 4608 (golden_v1 L0 length) and cover both U9b paths: p % 4 == 3 (group completes, zero tail: 4351, 2047) and p % 4 != 3 (tail kept: 1500, 3001, 4094).
POOL_ROWS = {"B2": (1500, 4351), "B2_swap": (4351, 1500), "B4": (2047, 4351, 3001, 4094), "B4_swap": (4094, 3001, 4351, 2047)}
_IX_KEYS = ("self_attn.indexer.index_qk_proj.weight", "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight")


def _pool_shape(name: str, rows: tuple, **kw) -> Shape:
    return Shape(name, {"B": len(rows), "rows": rows, "Gcap": GCAP, "Nb": len(rows) * REGION_SLOTS, **kw})  # Nb: KV pool slots the slot_base values address (record only)


_U9B_SHAPES = tuple(_pool_shape(n, r) for n, r in POOL_ROWS.items())
_U10B_SHAPES = tuple(_pool_shape(n, r, K=KGROUPS, A=A_PAD) for n, r in POOL_ROWS.items())


@torch.no_grad()
def _row_captures(shape: Shape, layer_state: dict | None, golden: dict | None) -> tuple[dict, list[dict], str]:
    """HF reference data of every row (KN-002), independent of the kernel code. Golden (runner ``--layer 3 --golden --input-set L0``): ONE HF indexer call over the golden
    sequence (indexer._golden_capture, which also checks that HF reproduces the golden indexer_scores); row b decodes position rows[b] of that sequence (HF is causal, so the
    query at p only sees tokens <= p) and its expected selection is the golden ``indexer_idx`` row p. Synthetic: every row is its own sequence (seed 7000 + p, length p + 1)
    with one HF call each; the expected selection is the HF ``select_compression_indices`` result of the last row."""
    p = shape.params
    pos = check_positions(p["rows"], int(p.get("Gcap", GCAP)))
    k = int(p.get("K", KGROUPS))
    if golden is not None:
        if layer_state is None or any(key not in golden for key in ("prev_hc_out", "indexer_scores", "indexer_idx")):
            raise ValueError("U9b/U10b golden mode needs --layer <indexed layer> --golden (prev_hc_out, indexer_scores, indexer_idx) and the indexer + attn_hyper_connection state")
        cap = _ix._golden_capture(layer_state, golden, k)
        n = cap["x"].shape[0]
        if max(pos) >= n:
            raise ValueError(f"golden sequence has {n} rows, shape {shape.name} decodes position {max(pos)}; use --input-set L0 (4608 rows)")
        gidx = golden["indexer_idx"].reshape(n, -1).to(torch.int32)
        w = {key: layer_state[key] for key in _IX_KEYS}
        caps, sel_rows, src = [cap] * len(pos), [gidx[q:q + 1] for q in pos], "golden"
    else:
        w = {key: layer_state[key] for key in _IX_KEYS} if layer_state is not None else _ix.synthetic_indexer_weights(5)
        cfg = _ix._hf_config(k * GROUP)
        caps = []
        for q in pos:
            x = torch.randn(q + 1, HIDDEN, generator=torch.Generator().manual_seed(7000 + q)).to(torch.bfloat16)
            c = _ix.hf_indexer_run(cfg, w, x)
            c["x"] = x
            c["raw_k"] = torch.nn.functional.linear(x, w["self_attn.indexer.index_qk_proj.weight"])[:, HQ * DIX: HN * DIX].contiguous()
            caps.append(c)
        sel_rows, src = [c["indices"][q:q + 1].to(torch.int32) for c, q in zip(caps, pos)], "synthetic"
    rows = []
    for c, q, sel in zip(caps, pos, sel_rows):
        g0, r0 = q // GROUP, q % GROUP
        rows.append({"p": q, "g0": g0, "r0": r0, "done": r0 == GROUP - 1, "complete": (q + 1) // GROUP, "x": c["x"][q], "cos": c["cos"][q], "sin": c["sin"][q],
                     "gcos": c["cos"][g0 * GROUP], "gsin": c["sin"][g0 * GROUP], "q_rot": c["q_rot"][q].to(torch.bfloat16),
                     "k_rot": c["k_rot"][: (q + 1) // GROUP].to(torch.bfloat16), "raw_k": c["raw_k"][g0 * GROUP: q + 1].to(torch.bfloat16),
                     "indices": sel, "scores": c["scores"][q:q + 1]})
    return w, rows, src


def make_inputs_u9b(shape: Shape, layer_state: dict | None, golden: dict | None) -> KernelInputs:
    """Kernel order: x, qk_w, qn_w, kn_w, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail_pool, ck_pool. Row b holds the decode state of its request before position p:
    region b of ck_pool = HF compressed keys of groups < p//4 (zeros elsewhere), tail rows 4b..4b+p%4-1 = HF raw keys of the unfinished group."""
    gcap = int(shape.params.get("Gcap", GCAP))
    gc = gcap + 1
    w, rows, src = _row_captures(shape, layer_state, golden)
    B = len(rows)
    idx = host_indices_batch([r["p"] for r in rows], gcap)
    z = torch.zeros(1, rows[0]["cos"].shape[-1], dtype=rows[0]["cos"].dtype)  # RoPE row of the shared zero group (its key is 0)
    rope_q = _ix.rope_val_from_cos_sin(torch.stack([r["cos"] for r in rows]), torch.stack([r["sin"] for r in rows]))
    rope_g = _ix.rope_val_from_cos_sin(torch.cat([torch.stack([r["gcos"] for r in rows]), z]), torch.cat([torch.stack([r["gsin"] for r in rows]), z]))
    tail = torch.zeros(B * GROUP, DIX, dtype=torch.bfloat16)
    ck = torch.zeros(B * gc, DIX, dtype=torch.bfloat16)
    for b, r in enumerate(rows):
        tail[b * GROUP: b * GROUP + r["r0"]] = r["raw_k"][: r["r0"]]
        ck[b * gc: b * gc + r["g0"]] = r["k_rot"][: r["g0"]]
    return KernelInputs((
        torch.stack([r["x"] for r in rows]).to(torch.bfloat16).contiguous(), _ix._stored_view(w, _IX_KEYS[0], (HN * DIX, HIDDEN), (HN, DIX, HIDDEN)),
        w[_IX_KEYS[1]].contiguous(), w[_IX_KEYS[2]].contiguous(), rope_q.contiguous(), rope_g.contiguous(),
        idx["slot_idx"], idx["group_idx"], idx["tail_idx"], tail, ck,
    ), reference_extra={"rows": rows, "weights": w, "input_source": src})


@torch.no_grad()
def reference_u9b(shape: Shape, inputs: tuple) -> dict:
    """Runner-keyed HF reference of U9b: ``out0`` = HF q_rot of every row; ``mut__ck_pool`` = the input pool with row g0 of region b replaced by HF's compressed key of
    group g0 (the captured HF k_rot when p completes the group; otherwise HF's own compression formula M:1342-1348 — f32 mean of the partial group padded with zeros,
    HF ``k_layernorm`` module, HF ``apply_rotary_pos_emb`` with the group-start cos/sin — which is what a decode step writes for an unfinished group);
    ``mut__tail_pool`` = HF raw keys of the unfinished group after p (zeros when p completes it)."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    ex = getattr(inputs, "reference_extra", None)
    if not ex or "rows" not in ex:
        raise RuntimeError("reference_u9b: inputs must be the spec.KernelInputs returned by make_inputs_u9b")
    gc = int(shape.params.get("Gcap", GCAP)) + 1
    k_norm = _ix.hf_indexer(_ix._hf_config(int(shape.params.get("K", KGROUPS)) * GROUP), ex["weights"]).k_layernorm
    ck = inputs[10].clone()
    tail = torch.zeros_like(inputs[9])
    for b, r in enumerate(ex["rows"]):
        g0, r0 = r["g0"], r["r0"]
        if r["done"]:
            ck[b * gc + g0] = r["k_rot"][g0]
        else:
            keys = torch.zeros(1, 1, GROUP, DIX, dtype=torch.bfloat16)
            keys[0, 0, : r0 + 1] = r["raw_k"][: r0 + 1]
            kk = k_norm(keys.float().mean(dim=2).to(torch.bfloat16))
            kk = M.apply_rotary_pos_emb(kk.unsqueeze(2), cos=r["gcos"].view(1, 1, -1), sin=r["gsin"].view(1, 1, -1), unsqueeze_dim=2).squeeze(2)
            ck[b * gc + g0] = kk[0, 0].to(torch.bfloat16)
            tail[b * GROUP: b * GROUP + r0 + 1] = r["raw_k"][: r0 + 1]
    return {"out0": torch.stack([r["q_rot"] for r in ex["rows"]]).contiguous(), "mut__tail_pool": tail, "mut__ck_pool": ck}


def make_inputs_u10b(shape: Shape, layer_state: dict | None, golden: dict | None) -> KernelInputs:
    """Kernel order: q, ck_pool, complete, complete4, query_counts, slot_base. q = HF q_rot of every row, region b of ck_pool = HF compressed keys of the complete groups of
    row b (zeros elsewhere), so U10b is judged on its own (like indexer.make_inputs_u10)."""
    gcap = int(shape.params.get("Gcap", GCAP))
    gc = gcap + 1
    _, rows, src = _row_captures(shape, layer_state, golden)
    idx = host_indices_batch([r["p"] for r in rows], gcap)
    ck = torch.zeros(len(rows) * gc, DIX, dtype=torch.bfloat16)
    for b, r in enumerate(rows):
        ck[b * gc: b * gc + r["complete"]] = r["k_rot"]
    q = torch.stack([r["q_rot"] for r in rows]).contiguous()
    return KernelInputs((q, ck, idx["complete"], idx["complete4"], idx["query_counts"], idx["slot_base"]), reference_extra={"rows": rows, "input_source": src})


def reference_u10b(shape: Shape, inputs: tuple) -> dict:
    """Runner-keyed reference of U10b (out0..out3) row by row: indexer.reference_u10_runner rebuilds the kernel layout from the row's HF selection (positions, -1 invalid);
    out0 then gets the row's region base b*32769 on EVERY entry (live slots b*32769 + p + 1, invalid entries the row's DUMMY b*32769); out1..out3 are region independent."""
    ex = getattr(inputs, "reference_extra", None)
    if not ex or "rows" not in ex:
        raise RuntimeError("reference_u10b: inputs must be the spec.KernelInputs returned by make_inputs_u10b")
    k, a = int(shape.params.get("K", KGROUPS)), int(shape.params.get("A", A_PAD))
    one = Shape("row", {"K": k, "A": a})
    outs: list[list] = [[], [], [], []]
    for b, r in enumerate(ex["rows"]):
        ref = _ix.reference_u10_runner(one, KernelInputs((None, None, torch.tensor([r["complete"]], dtype=torch.int32), None, None), reference_extra={"indices": r["indices"]}))
        outs[0].append(ref["out0"][0] + b * REGION_SLOTS)
        for i in (1, 2, 3):
            outs[i].append(ref[f"out{i}"][0])
    return {f"out{i}": torch.stack(v).to(torch.int32).contiguous() for i, v in enumerate(outs)}


UNITS: dict[str, UnitSpec] = {
    "U9b": UnitSpec(
        unit="U9b", kind="N", shapes=_U9B_SHAPES, build=build_u9b, make_inputs=make_inputs_u9b, reference=reference_u9b,
        tol_keys=_ix.UNITS["U9"].tol_keys,  # same quantities as U9 decode (q_rot, compressed keys, tail)
        collectives_per_call=0, collectives_by_shape={s.name: 0 for s in _U9B_SHAPES},  # replicated (broadcast) kernel like U9 decode: no tcl collective
        weight_layout_notes=_ix.UNITS["U9"].weight_layout_notes + " Pool state (TASK-107): tail_pool bf16[B*4,128], ck_pool bf16[B*(Gcap+1),128] (region b = rows b*(Gcap+1)..).",
        sources=("kernels/indexer.py:214-262 (U9 body)", "HF modeling_qwen4_moe.py:1303-1353", "DEC-090 section 1, 3"),
    ),
    "U10b": UnitSpec(
        unit="U10b", kind="N", shapes=_U10B_SHAPES, build=build_u10b, make_inputs=make_inputs_u10b, reference=reference_u10b,
        tol_keys=_ix.UNITS["U10"].tol_keys,  # DEC-081 band judge (judge.judge_indexer per row); dense rows exact
        collectives_per_call=0, collectives_by_shape={s.name: 0 for s in _U10B_SHAPES},
        weight_layout_notes="no weights; q = U9b output, ck_pool = U9b pool state; slot_base i32[B] = b*32769.",
        sources=("kernels/indexer.py:294-339 (U10 body)", "HF modeling_qwen4_moe.py:1182-1244, 1356-1359", "DEC-090 section 3"),
    ),
}
