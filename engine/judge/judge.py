"""TASK-103 porting-gate judge (workflow notes/infra/모델 포팅 워크플로.md section 10).

Computes the status of out/p{3,4,5}_<name>.json from NPU results, the CPU reference values (golden_v1) and the fixed tolerance file
(out/tol_<name>.json, DEC-077 procedure 4, DEC-081). No NPU is used; this file only reads tensors and decides.

CLI
    python3 judge.py --gate p4 --tol out/tol_qwen4_35b_a3b_fp8.json --golden-manifest <golden_v1>/golden_manifest.json \
        --npu <npu result dir> --out out/p4_qwen4_35b_a3b_fp8.json [--collective-design '{"linear_attention":2}'] \
        [--expect-records ids.json] [--env-freeze-sha HEX] [--rss-limit-gib 24] [--expect-tol-sha HEX] [--name NAME]
    rc 0 = PASS (artifact written), 1 = FAIL (artifact written, status FAIL), 2 = input error / pinned sha mismatch /
    output already exists (nothing written). The artifact is never overwritten.

Pinned shas: the tol file sha256 is checked at start against TOL_SHA256_EXPECTED (override only with --expect-tol-sha); the golden manifest
sha256 is checked against tol["basis"]["golden_manifest_sha256"]. Every golden tensor file is checked against the sha256 in the manifest
before it is read.

NPU result format "qwen4_npu_result_v1" (written by the NPU-side runner, not by this file)
    <npu dir>/npu_meta.json
        {"format": "qwen4_npu_result_v1", "gate": "p3|p4|p5",
         "env_freeze_sha256": "<64 hex>",              # freeze of the env that ran the NPU (recorded, optionally matched by --env-freeze-sha)
         "indexer_geometry": {"ratio": 4, "k": 512},   # needed when indexer records exist (model config: compress ratio, budget // ratio)
         "shapes": {"enumerated": [...], "compiled": [...]},               # p5 only: every call shape the engine passes / every shape compiled
         "short_run": {"rss_peak_gib": 17.3, "compile_fail": 0, "steps": 4},  # p5 only: short end-to-end run (bucket prefill + tail + 4 decode)
         "records": [ <record>, ... ]}
    record (common fields)
        "id": unique string, "type": one of the types below,
        "cold_file", "hot_file": paths relative to the npu dir of two .pt files (torch.save of {name: tensor}); cold = first call after
            (re)compile, hot = second call with the same inputs. They must be different files with bit-identical content,
        "tensors": {name: {"shape": [...], "dtype": "torch.bfloat16"}}   # declared meta of the cold file; checked against cold AND hot file,
        "compile_fail": int,                                  # compile failures counted for this record (must be 0)
        "collective": {"measured": int, "design_key": str, "counter_source": "<file:line of the counter>"}
                      or {"applicable": false, "reason": str}   # p3/p4 only, required; measured must be a real count (see judge_collective)
        "input_source": "golden"                              # p3/p4: the op/layer input is the golden input, not a previous NPU output
        "injected_routing": bool, "injected_sparse_indices": bool   # p4/p3 blocks that need them (see resolve_tol / NEEDS_*), true required
    record types
        numeric          npu tensor <key> in cold file vs golden tensor; "gold": {"kind": "layer|final|mtp|embed", "layer": int, "input": name, "key": k},
                         "key": npu tensor name (default gold key), "tol": {"table": "p3_op", "block": "gdn_block"|"sparse_attn_block"|
                         "moe_fp8_experts"|"ple_block"|"rmsnorm_linear_bf16_small_ops" (the last needs "layer_type", "tensor" = p4 row)}
                         or {"table": "p4_layer", "layer_type": "linear_attention|linear_attention_ple|indexed_attention", "tensor": "block_out|hc_out|mlp_out|ple_out"}
        exact            npu tensor <key> bit-identical to golden (embedding gather, tail tokens, group->token expansion = indexer_idx); same "gold"/"key"
        router           cold file has "router_topk_idx" [T,8] int; gold layer file router_logits + router_topk_idx; "gold": {"kind": "layer", "layer", "input"}
        indexer          cold file has "indexer_groups" [T,K] or [1,T,K] int group ids (-1 padding); gold layer file indexer_scores; delta = tol delta_layer
        state_preserve   cold file has "before" and "after" (key names overridable by "before_key"/"after_key"); "dim": int, "preserve_slots": [int]
                         (slots along dim that earlier calls wrote; they must be bit-identical). Alternatives: "preserve_except": [int] (every slot except these may not change);
                         "before_gold": gold ref ({"kind":"file",...,"key"}) = the state before the call, from a reference file instead of the cold file
    input_source_exempt_reason  p3, type exact only: non-empty text replaces the golden-input requirement for a unit with no data input (U22 state reset)
        p5_teacher_forced  cold file has "argmax" [n] int (n = rows or rows-1 of the golden top_val; position t scores token t+1, MTP j -> j+2),
                         optional "nll" [n] f32; "gold": {"kind": "final|mtp", "input": name}
        p5_greedy        cold file has "tokens" [N] int (NPU greedy tokens); "npu_tokens_sha256", "npu_tokens_recorded_utc" ("%Y-%m-%dT%H:%M:%SZ"),
                         "cpu_tf_file" (relative; torch.save {"top_val": [N,>=2] f32, "top_idx": [N,>=1] int}: CPU teacher forcing over prompt + NPU tokens,
                         row j predicts token j), "cpu_tf_sha256", "cpu_tf_started_utc". The NPU token sha must have been recorded strictly before CPU
                         teacher forcing started (DEC-081 item 3).
    Allowed types: p3 and p4: numeric, exact, router, indexer, state_preserve; p3 only: logits_margin; p5: p5_teacher_forced, p5_greedy.
    Optional "gold" fields (every type that reads golden tensors; no tolerance is changed by them):
        "kind": "file"   gold tensors come from a torch.save dict at "file" (absolute path), checked against "sha256" (CPU reference values written by tools such as
                         judge/build_p3.py: HF modules run on the SAME kernel inputs, input sha recorded there); "key" names the tensor in that file
        "rows": [a, b]   slice [a:b] (python semantics, b may be null) along dim -2 of the selected gold tensor (a decode record judges the golden LAST row: [-1, null])
        "reshape_to_npu": true   reshape the (row-selected) gold tensor to the npu tensor shape when the element counts are equal (e.g. [1,1,8192] -> [1,8192])
        "query_offset": int      indexer only: absolute position of the first selected gold row (decode of golden row t: t), default 0
        "rows_dim": int          dim the "rows" slice acts on (default -2: golden_v1 tensors [1,Tg,X] / [Tg,X]; reference files whose dim 0 is the token axis use 0)
    Optional record field "npu_rows": [a, b]  slice [a:b] along dim 0 of the npu tensor before it is compared (prefill bucket padded with zero rows: only the real rows are judged,
                         same rule as the runner check `--real-rows`; cold/hot identity and finiteness stay on the full tensors)
    logits_margin    p3 only, unit U16 (lm_head): cold file "key" (default out0) = logits [R,V]; the argmax per row is judged with the p5 margin rule (tol p5_model.margin_m, judge_margin)
                     against gold "top_val"/"top_idx" of a `final` golden record (rows selected as above); rel_l2 against gold "logits_key" (if given) is recorded only

Artifact fields: gate, name, task, status, utc, tol{file,sha256}, golden{manifest,sha256}, env{freeze_sha256}, judge{file,sha256},
npu_result{dir,meta_sha256,format}, params, global_checks, items[{id,type,pass,checks[{name,measured,threshold,pass}],record,error}], summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone

import torch

TOL_SHA256_EXPECTED = "6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931"
FORMAT = "qwen4_npu_result_v1"
ROUTER_GAP_BAND = 0.0625  # tol p3_op.router.selection text; consistency is checked in load_tol
ROUTER_TOPK = 8
ALLOWED_TYPES = {
    "p3": {"numeric", "exact", "router", "indexer", "state_preserve", "logits_margin"},
    "p4": {"numeric", "exact", "router", "indexer", "state_preserve"},
    "p5": {"p5_teacher_forced", "p5_greedy"},
}
INDEXER_CHUNK = 256
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"


class JudgeInputError(Exception):
    """Malformed spec / pinned sha mismatch / unusable parameter: rc 2, nothing is judged or written."""


# --------------------------------------------------------------------------------------------- small helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ids_sha(ids) -> str:
    """Same definition as golden/p2_2_golden.py ids_sha: 8-byte little-endian per id."""
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def _le(x, thr) -> bool:
    """NaN-safe x <= thr (NaN never passes)."""
    return bool(x == x and x <= thr)


def check(name: str, measured, threshold, ok: bool, **extra) -> dict:
    d = {"name": name, "measured": measured, "threshold": threshold, "pass": bool(ok)}
    d.update(extra)
    return d


def result(checks: list[dict], record: dict | None = None) -> dict:
    return {"pass": all(c["pass"] for c in checks) and bool(checks), "checks": checks, "record": record or {}}


def _f(x) -> float:
    return float(x)


# --------------------------------------------------------------------------------------------- exact checks
def nonfinite_count(t: torch.Tensor) -> int:
    return int((~torch.isfinite(t)).sum()) if t.is_floating_point() or t.is_complex() else 0


def bit_identical(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same shape, dtype and bytes (NaN payloads and -0 vs +0 count as different)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))


def judge_finite(tensors: dict[str, torch.Tensor]) -> dict:
    bad = {k: nonfinite_count(t) for k, t in tensors.items() if nonfinite_count(t)}
    return result([check("finite", sum(bad.values()), 0, not bad, nonfinite_by_tensor=bad)])


def judge_cold_hot(cold: dict[str, torch.Tensor], hot: dict[str, torch.Tensor]) -> dict:
    keys_equal = set(cold) == set(hot)
    diff = sorted(k for k in set(cold) & set(hot) if not bit_identical(cold[k], hot[k]))
    return result([check("cold_hot_bit_identical", len(diff) + (0 if keys_equal else 1), 0, keys_equal and not diff,
                         differing_tensors=diff, same_keys=keys_equal)])


def judge_compile_fail(n) -> dict:
    ok = isinstance(n, int) and not isinstance(n, bool) and n == 0
    return result([check("compile_fail", n, 0, ok)])


def judge_exact(npu: torch.Tensor, gold: torch.Tensor) -> dict:
    """Zero error: same shape, dtype and bytes as the golden tensor. measured = number of differing elements (-1 if shape/dtype differ)."""
    n_diff = -1
    if npu.shape == gold.shape and npu.dtype == gold.dtype:
        n = npu.numel()
        n_diff = int((npu.contiguous().reshape(n, 1).view(torch.uint8) != gold.contiguous().reshape(n, 1).view(torch.uint8)).any(-1).sum()) if n else 0
    return result([check("exact_zero_error", n_diff, 0, n_diff == 0, npu_shape=list(npu.shape), gold_shape=list(gold.shape),
                         npu_dtype=str(npu.dtype), gold_dtype=str(gold.dtype))])


def judge_slots_preserved(before: torch.Tensor, after: torch.Tensor, dim: int, slots: list[int] | None, except_slots: list[int] | None = None) -> dict:
    """KV cache / GDN state: the slots written by earlier calls must be bit-identical after a later call (error 0). `slots` lists the slots to compare; alternatively
    `except_slots` (slots this call may write) selects every other slot along dim."""
    if before.shape != after.shape or before.dtype != after.dtype:
        return result([check("slots_preserved", -1, 0, False, reason="shape/dtype of before and after differ")])
    n = before.shape[dim]
    if slots is None:
        if except_slots is None:
            raise JudgeInputError("state_preserve: neither preserve_slots nor preserve_except given")
        if any((not isinstance(s, int)) or s < 0 or s >= n for s in except_slots):
            raise JudgeInputError(f"state_preserve: written slot outside [0,{n}) in {list(except_slots)[:8]}")
        keep = torch.ones(n, dtype=torch.bool)
        keep[torch.tensor(sorted(set(except_slots)), dtype=torch.long)] = False
        slots = keep.nonzero().reshape(-1).tolist()
    if not slots:
        raise JudgeInputError("state_preserve: preserve_slots is empty")
    if any((not isinstance(s, int)) or s < 0 or s >= n for s in slots):
        raise JudgeInputError(f"state_preserve: slot outside [0,{n}) in {slots[:8]}")
    idx = torch.tensor(sorted(set(slots)), dtype=torch.long)
    b = before.index_select(dim, idx).movedim(dim, 0).contiguous()
    a = after.index_select(dim, idx).movedim(dim, 0).contiguous()
    b8, a8 = b.reshape(len(idx), -1).view(torch.uint8), a.reshape(len(idx), -1).view(torch.uint8)  # bytes: NaN payloads and -0 count as changes
    changed = (b8 != a8).any(-1)
    bad_slots = idx[changed].tolist()
    return result([check("slots_preserved", len(bad_slots), 0, not bad_slots, checked_slots=len(idx), changed_slots=bad_slots[:16])])


def judge_collective(measured, design) -> dict:
    """measured = the collective count actually counted at run time; design = the design value. design must be a positive int
    (0 is rejected: a zero design value would accept a fixed zero counter, KN-002). measured must be a non-negative int."""
    if isinstance(design, bool) or not isinstance(design, int) or design <= 0:
        raise JudgeInputError(f"collective design value must be a positive integer, got {design!r}")
    ok_type = isinstance(measured, int) and not isinstance(measured, bool) and measured >= 0
    return result([check("collective_count", measured, design, ok_type and measured == design)])


def judge_shapes(enumerated, compiled) -> dict:
    if not enumerated:
        return result([check("call_shapes_covered", "empty enumeration", "non-empty", False)])
    enum = {json.dumps(s, sort_keys=True) for s in enumerated}
    comp = {json.dumps(s, sort_keys=True) for s in compiled}
    missing = sorted(enum - comp)
    return result([check("call_shapes_covered", len(missing), 0, not missing, enumerated=len(enum), compiled=len(comp), missing=missing[:16])])


def judge_rss(peak_gib, limit_gib) -> dict:
    if not isinstance(limit_gib, (int, float)) or isinstance(limit_gib, bool) or not limit_gib > 0:
        raise JudgeInputError(f"rss limit must be > 0, got {limit_gib!r}")
    ok = isinstance(peak_gib, (int, float)) and not isinstance(peak_gib, bool) and _le(peak_gib, limit_gib) and peak_gib > 0
    return result([check("short_run_rss_peak_gib", peak_gib, limit_gib, ok)])


# --------------------------------------------------------------------------------------------- numeric
def tensor_metrics(npu: torch.Tensor, gold: torch.Tensor) -> dict:
    """rel_l2 = ||npu-gold|| / ||gold||, rel_max = max|npu-gold| / max|gold| (float64 accumulation; same definition as p2_3_noise.tensor_metrics),
    cosine for the record."""
    v, g = npu.double().reshape(-1), gold.double().reshape(-1)
    d = v - g
    maxg, maxd = _f(g.abs().max()) if g.numel() else 0.0, _f(d.abs().max()) if d.numel() else 0.0
    ng, nv, nd = _f(torch.linalg.vector_norm(g)), _f(torch.linalg.vector_norm(v)), _f(torch.linalg.vector_norm(d))
    dot = _f((v * g).sum())
    return {
        "rel_l2": (nd / ng) if ng else (0.0 if nd == 0 else math.inf),
        "rel_max": (maxd / maxg) if maxg else (0.0 if maxd == 0 else math.inf),
        "cosine": (dot / (ng * nv)) if ng * nv else None,
        "max_abs_gold": maxg, "max_abs_diff": maxd,
    }


def judge_numeric(npu: torch.Tensor, gold: torch.Tensor, rel_l2_tol: float, rel_max_loose: float | None = None) -> dict:
    if npu.shape != gold.shape:
        return result([check("shape", list(npu.shape), list(gold.shape), False)])
    nf = nonfinite_count(npu)
    m = tensor_metrics(npu, gold)
    checks = [check("finite", nf, 0, nf == 0), check("rel_l2", m["rel_l2"], rel_l2_tol, _le(m["rel_l2"], rel_l2_tol))]
    if rel_max_loose is not None:
        checks.append(check("rel_max_loose", m["rel_max"], rel_max_loose, _le(m["rel_max"], rel_max_loose)))
    return result(checks, {"rel_max": m["rel_max"], "cosine": m["cosine"], "rel_max_judged": rel_max_loose is not None})


# --------------------------------------------------------------------------------------------- router
def _row_sets(idx: torch.Tensor, n: int) -> torch.Tensor:
    sel = torch.zeros(idx.shape[0], n, dtype=torch.bool)
    sel.scatter_(1, idx.long().clamp(0, n - 1), True)
    return sel


def judge_router(gold_logits: torch.Tensor, gold_idx: torch.Tensor, npu_idx: torch.Tensor, gap_band: float = ROUTER_GAP_BAND, k: int = ROUTER_TOPK) -> dict:
    """Top-k expert set must equal the golden set. A token whose set differs is exempt only if golden logit(8th) - logit(9th) <= gap_band.
    Duplicate or out-of-range expert ids in the NPU output are violations. Records the exempted fraction of tokens and the band fraction."""
    if npu_idx.is_floating_point() or gold_idx.is_floating_point():
        raise JudgeInputError("router: expert id tensors must be integer dtype")
    gl = gold_logits.reshape(-1, gold_logits.shape[-1]).double()
    gi, ni = gold_idx.reshape(-1, k), npu_idx.reshape(-1, npu_idx.shape[-1])
    T, E = gl.shape
    if gi.shape[0] != T or ni.shape != (T, k):
        return result([check("router_shape", [list(ni.shape), list(gi.shape)], [T, k], False)])
    top = gl.topk(k + 1, dim=-1).values
    gap = top[:, k - 1] - top[:, k]
    invalid = ((ni < 0) | (ni >= E)).any(-1) | (_row_sets(ni, E).sum(-1) != k)  # out-of-range or duplicate ids: never exempt
    mismatch = (_row_sets(gi, E) != _row_sets(ni, E)).any(-1) | invalid
    band = gap <= gap_band
    exempt = mismatch & band & ~invalid
    viol = mismatch & ~exempt
    nviol = int(viol.sum())
    rec = {
        "tokens": T, "mismatched_tokens": int(mismatch.sum()), "mismatch_fraction": _f(mismatch.double().mean()),
        "exempted_tokens": int(exempt.sum()), "exempted_fraction": _f(exempt.double().mean()),
        "band_fraction": _f(band.double().mean()), "gap_zero_fraction": _f((gap == 0).double().mean()), "invalid_id_tokens": int(invalid.sum()),
    }
    return result([check("router_selection_violations", nviol, 0, nviol == 0, gap_band=gap_band)], rec)


# --------------------------------------------------------------------------------------------- indexer band (DEC-081 item 1)
def judge_indexer(gold_scores: torch.Tensor, npu_groups: torch.Tensor, ratio: int, k: int, delta: float, query_offset: int = 0) -> dict:
    """Group selection of the sparse indexer.
    gold_scores [T,G] (or [1,T,G]) f32 group scores before masking; npu_groups [T,K'] (or [1,T,K']) int group ids, -1 = padding.
    Query t sees nv=(t+1)//ratio complete groups, t = query_offset + row index (query_offset = absolute position of row 0 when only some gold rows are judged,
    e.g. a decode record on the golden last row). nv <= k (dense regime, c <= k*ratio+ratio-1 = 2051): selection must equal all valid groups.
    nv > k: s = k-th largest valid score; valid group with score > s+delta must be selected, < s-delta must not be selected, the band in between
    is exempt; the number of selected distinct groups must be exactly k; selecting a group that is not valid for the query is a violation."""
    if npu_groups.is_floating_point():
        raise JudgeInputError("indexer: group id tensor must be integer dtype")
    gs = gold_scores.reshape(-1, gold_scores.shape[-1])
    ng = npu_groups.reshape(-1, npu_groups.shape[-1])
    T, G = gs.shape
    if ng.shape[0] != T:
        return result([check("indexer_shape", list(ng.shape), [T, "K"], False)])
    if not (isinstance(ratio, int) and ratio > 0 and isinstance(k, int) and k > 0 and delta >= 0):
        raise JudgeInputError(f"indexer: bad geometry ratio={ratio} k={k} delta={delta}")
    ar = torch.arange(G)[None, :]
    c = dict(dense_queries=0, dense_mismatch_queries=0, sparse_queries=0, missing=0, extra=0, count_not_k_queries=0, invalid_selected=0,
             band_elements=0, valid_elements=0, band_mismatch_elements=0)
    for s in range(0, T, INDEXER_CHUNK):
        sc = gs[s:s + INDEXER_CHUNK].float()
        gr = ng[s:s + INDEXER_CHUNK].long()
        Q = sc.shape[0]
        nv = (torch.arange(s + query_offset, s + query_offset + Q) + 1) // ratio
        valid = ar < nv[:, None]
        oob = ((gr >= G) | (gr < -1)).sum(-1)
        okm = (gr >= 0) & (gr < G)
        sel = torch.zeros(Q, G, dtype=torch.bool)
        rows = torch.arange(Q)[:, None].expand_as(gr)
        sel[rows[okm], gr[okm]] = True
        invalid = (sel & ~valid).sum(-1) + oob
        dense = nv <= k
        c["dense_queries"] += int(dense.sum())
        c["dense_mismatch_queries"] += int(((sel != valid).any(-1) | (oob > 0))[dense].sum())
        sp = ~dense
        if not bool(sp.any()):
            continue
        scs, vs, ss, inv = sc[sp], valid[sp], sel[sp], invalid[sp]
        c["sparse_queries"] += int(sp.sum())
        masked = scs.masked_fill(~vs, float("-inf"))
        topv, topi = masked.topk(k, dim=-1)
        s_k = topv[:, k - 1].double()
        sd = scs.double()
        must_in = vs & (sd > (s_k + delta)[:, None])
        must_out = vs & (sd < (s_k - delta)[:, None])
        band = vs & ~must_in & ~must_out
        gold_sel = torch.zeros_like(ss)
        gold_sel.scatter_(1, topi, True)
        c["missing"] += int((must_in & ~ss).sum())
        c["extra"] += int((must_out & ss).sum())
        c["count_not_k_queries"] += int(((ss & vs).sum(-1) != k).sum())
        c["invalid_selected"] += int(inv.sum())
        c["band_elements"] += int(band.sum())
        c["valid_elements"] += int(vs.sum())
        c["band_mismatch_elements"] += int(((gold_sel ^ ss) & band).sum())
    viol = c["dense_mismatch_queries"] + c["missing"] + c["extra"] + c["count_not_k_queries"] + c["invalid_selected"]
    checks = [
        check("indexer_dense_mismatch_queries", c["dense_mismatch_queries"], 0, c["dense_mismatch_queries"] == 0),
        check("indexer_must_include_missing", c["missing"], 0, c["missing"] == 0, delta=delta),
        check("indexer_must_exclude_selected", c["extra"], 0, c["extra"] == 0, delta=delta),
        check("indexer_selected_count_not_k_queries", c["count_not_k_queries"], 0, c["count_not_k_queries"] == 0, k=k),
        check("indexer_invalid_group_selected", c["invalid_selected"], 0, c["invalid_selected"] == 0),
    ]
    rec = dict(c, violations=viol, band_exempt_fraction=(c["band_elements"] / c["valid_elements"]) if c["valid_elements"] else None, delta=delta,
               ratio=ratio, k=k)
    return result(checks, rec)


# --------------------------------------------------------------------------------------------- p5
def judge_margin(gold_top_val: torch.Tensor, gold_top_idx: torch.Tensor, npu_argmax: torch.Tensor, m: float, npu_nll=None, gold_nll=None) -> dict:
    """Teacher-forced margin rule (DEC-077): every position where the golden top1-top2 margin > m must have npu argmax == golden argmax.
    Mismatches with margin <= m are allowed (recorded)."""
    rows = gold_top_val.shape[0]
    n = npu_argmax.numel()
    if n not in (rows, rows - 1):
        return result([check("positions_covered", n, f"{rows} or {rows - 1}", False)])
    if gold_top_val.shape[1] < 2:
        raise JudgeInputError("p5: golden top_val needs at least 2 columns")
    tv, ti = gold_top_val[:n].double(), gold_top_idx[:n, 0].long()
    margin = tv[:, 0] - tv[:, 1]
    mism = npu_argmax.reshape(-1).long() != ti
    viol = mism & (margin > m)
    rec = {
        "positions": n, "argmax_mismatches": int(mism.sum()), "argmax_mismatch_rate": _f(mism.double().mean()),
        "gold_margin_at_mismatch_max": _f(margin[mism].max()) if bool(mism.any()) else None,
        "mismatches_within_margin": int((mism & ~viol).sum()),
    }
    if npu_nll is not None and gold_nll is not None and npu_nll.numel() == gold_nll.numel():
        rec["delta_nll_mean"] = _f((npu_nll.double() - gold_nll.double()).mean())
    return result([check("p5_margin_violations", int(viol.sum()), 0, not bool(viol.any()), margin_m=m)], rec)


def judge_greedy(tf_top_val: torch.Tensor, tf_top_idx: torch.Tensor, npu_tokens: torch.Tensor, m: float) -> dict:
    """Greedy (DEC-081 item 3): CPU teacher forcing over prompt + NPU tokens gives, for every generated position j, the CPU top values/ids given
    the NPU prefix. The first position where the CPU argmax differs from the NPU token must have CPU margin top1-top2 <= m. Later mismatches are recorded."""
    N = npu_tokens.numel()
    if tf_top_val.shape[0] != N or tf_top_idx.shape[0] != N:
        return result([check("greedy_positions", [tf_top_val.shape[0], N], "equal", False)])
    if N == 0:
        return result([check("greedy_positions", 0, ">0", False)])
    margin = tf_top_val[:, 0].double() - tf_top_val[:, 1].double()
    mism = npu_tokens.reshape(-1).long() != tf_top_idx[:, 0].long()
    rec = {"tokens": N, "mismatches": int(mism.sum()), "first_divergence": None, "later_mismatch_margin_over_m": 0}
    if not bool(mism.any()):
        return result([check("greedy_first_divergence_margin", None, m, True, note="no divergence")], rec)
    first = int(mism.nonzero()[0, 0])
    later = mism.clone()
    later[: first + 1] = False
    rec.update(first_divergence=first, later_mismatch_margin_over_m=int((later & (margin > m)).sum()))
    return result([check("greedy_first_divergence_margin", _f(margin[first]), m, _le(_f(margin[first]), m), position=first)], rec)


def _parse_utc(s) -> datetime:
    if not isinstance(s, str):
        raise ValueError(f"not a string: {s!r}")
    return datetime.strptime(s, UTC_FMT).replace(tzinfo=timezone.utc)


def judge_token_order(npu_tokens: torch.Tensor, recorded_sha: str, recorded_utc: str, tf_started_utc: str) -> dict:
    """The NPU greedy token sha must be recorded strictly before CPU teacher forcing started, and must be the sha of the tokens judged."""
    actual = ids_sha(npu_tokens.reshape(-1).tolist())
    try:
        t_rec, t_tf = _parse_utc(recorded_utc), _parse_utc(tf_started_utc)
        order_ok, gap_s, err = t_rec < t_tf, (t_tf - t_rec).total_seconds(), None
    except ValueError as e:
        order_ok, gap_s, err = False, None, str(e)
    return result([
        check("npu_token_sha_matches_record", actual, recorded_sha, isinstance(recorded_sha, str) and actual == recorded_sha),
        check("npu_token_sha_recorded_before_cpu_tf_s", gap_s, "> 0", order_ok, **({"error": err} if err else {})),
    ])


# --------------------------------------------------------------------------------------------- tol / golden
def load_tol(path: str, expected_sha: str = TOL_SHA256_EXPECTED) -> tuple[dict, str]:
    sha = sha256_file(path)
    if sha != expected_sha:
        raise JudgeInputError(f"tol sha256 mismatch: {sha} != expected {expected_sha} ({path})")
    with open(path, encoding="utf-8") as f:
        tol = json.load(f)
    if tol.get("status") != "FIXED":
        raise JudgeInputError(f"tol status is {tol.get('status')!r}, FIXED required")
    if "0.0625" not in str(tol.get("p3_op", {}).get("router", {}).get("selection", "")):
        raise JudgeInputError("tol router band does not state 0.0625 (judge constant ROUTER_GAP_BAND)")
    return tol, sha


def resolve_tol(tol: dict, gate: str, spec: dict) -> tuple[float, float | None, dict]:
    """(rel_l2, rel_max_loose or None, info). p3 uses table p3_op, p4 uses table p4_layer. Small ops resolve through the p4 row they belong to."""
    table = spec.get("table")
    try:
        if gate == "p3" and table == "p3_op":
            block = spec["block"]
            if block == "rmsnorm_linear_bf16_small_ops":
                row = tol["p4_layer"][spec["layer_type"]]
                t = spec["tensor"]
                return float(row[f"{t}.rel_l2"]), float(row["rel_max_loose"][t]), {"via": f"p4_layer.{spec['layer_type']}.{t}"}
            return float(tol["p3_op"][block]["rel_l2"]), None, {"via": f"p3_op.{block}"}
        if gate == "p4" and table == "p4_layer":
            row = tol["p4_layer"][spec["layer_type"]]
            t = spec["tensor"]
            return float(row[f"{t}.rel_l2"]), float(row["rel_max_loose"][t]), {"via": f"p4_layer.{spec['layer_type']}.{t}"}
    except (KeyError, TypeError, ValueError) as e:
        raise JudgeInputError(f"tol spec {spec!r} not resolvable for gate {gate}: {e!r}")
    raise JudgeInputError(f"tol spec {spec!r} not allowed for gate {gate}")


def needs_injection(spec: dict) -> tuple[bool, bool]:
    """(routing injection required, sparse-index injection required) for a numeric record (tol: thresholds were measured under injection)."""
    if spec.get("block") == "rmsnorm_linear_bf16_small_ops":
        return False, False
    routing = spec.get("tensor") in ("mlp_out", "hc_out") or spec.get("block") == "moe_fp8_experts"
    sparse = spec.get("layer_type") == "indexed_attention" or spec.get("block") == "sparse_attn_block"
    return routing, sparse


class Golden:
    def __init__(self, manifest_path: str, expected_sha: str):
        sha = sha256_file(manifest_path)
        if sha != expected_sha:
            raise JudgeInputError(f"golden manifest sha256 mismatch: {sha} != {expected_sha} ({manifest_path})")
        self.sha, self.path, self.root = sha, manifest_path, os.path.dirname(os.path.abspath(manifest_path))
        with open(manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)
        self._cache: dict[str, dict] = {}

    def record(self, ref: dict) -> dict:
        kind, inp = ref["kind"], ref["input"]
        try:
            if kind == "layer":
                return self.manifest["layers"][str(ref["layer"])][inp]
            if kind in ("embed", "final", "mtp"):
                return self.manifest[kind][inp]
        except KeyError as e:
            raise FileNotFoundError(f"golden record missing for {ref!r}: {e!r}")
        raise JudgeInputError(f"unknown gold kind {kind!r}")

    def tensors(self, ref: dict) -> dict[str, torch.Tensor]:
        rec = self.record(ref)
        f = rec["file"]
        if f not in self._cache:
            p = os.path.join(self.root, f)
            if sha256_file(p) != rec["sha256"]:
                raise ValueError(f"golden file sha256 differs from manifest: {p}")
            if len(self._cache) >= 3:
                self._cache.pop(next(iter(self._cache)))
            self._cache[f] = torch.load(p, weights_only=True)
        return self._cache[f]

    def tensor(self, ref: dict, key: str | None = None) -> torch.Tensor:
        key = key or ref["key"]
        d = self.tensors(ref)
        if key not in d:
            raise KeyError(f"golden tensor {key!r} not in {self.record(ref)['file']}")
        return d[key]


# --------------------------------------------------------------------------------------------- record judging
class Ctx:
    def __init__(self, gate, tol, npu_dir, golden, collective_design, indexer_geometry):
        self.gate, self.tol, self.npu_dir, self.golden = gate, tol, npu_dir, golden
        self.collective_design, self.indexer_geometry = collective_design, indexer_geometry
        self.files: dict[str, dict] = {}  # gold files of kind "file" (path -> tensors), sha checked once


def _select_rows(t: torch.Tensor, rows, dim: int = -2) -> torch.Tensor:
    """rows [a, b] -> slice a:b along `dim` (default -2) of t."""
    if not (isinstance(rows, (list, tuple)) and len(rows) == 2 and isinstance(rows[0], int) and (rows[1] is None or isinstance(rows[1], int))):
        raise JudgeInputError(f"rows must be [a, b|null], got {rows!r}")
    if not (-t.dim() <= dim < t.dim()):
        raise ValueError(f"rows selection along dim {dim} needs a tensor with enough dims, got shape {list(t.shape)}")
    idx = [slice(None)] * t.dim()
    idx[dim] = slice(rows[0], rows[1])
    return t[tuple(idx)]


def _npu_rows(t: torch.Tensor, rec: dict) -> torch.Tensor:
    rows = rec.get("npu_rows")
    return t if rows is None else _select_rows(t, rows, 0)


def gold_tensors(ctx: Ctx, ref: dict) -> dict[str, torch.Tensor]:
    """Golden tensors of a record's "gold" reference: a golden_v1 record (manifest, sha checked) or kind "file" (absolute path + sha256 given in the record)."""
    if ref.get("kind") != "file":
        return ctx.golden.tensors(ref)
    path, sha = ref.get("file"), ref.get("sha256")
    if not (isinstance(path, str) and os.path.isabs(path) and isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
        raise JudgeInputError(f"gold kind 'file' needs an absolute 'file' and a 64-hex 'sha256': {ref!r}")
    if path not in ctx.files:
        if sha256_file(path) != sha:
            raise ValueError(f"gold file sha256 differs from the record: {path}")
        d = torch.load(path, weights_only=True)
        if not isinstance(d, dict) or not all(isinstance(t, torch.Tensor) for t in d.values()):
            raise ValueError(f"{path}: expected a dict of tensors")
        ctx.files[path] = d
    return ctx.files[path]


def gold_tensor(ctx: Ctx, ref: dict, key: str) -> torch.Tensor:
    d = gold_tensors(ctx, ref)
    if key not in d:
        raise KeyError(f"gold tensor {key!r} not found (have {sorted(d)[:12]})")
    t = d[key]
    return t if ref.get("rows") is None else _select_rows(t, ref["rows"], int(ref.get("rows_dim", -2)))


def _npu_path(npu_dir: str, rel) -> str:
    if not isinstance(rel, str) or not rel:
        raise ValueError(f"file path missing: {rel!r}")
    root = os.path.realpath(npu_dir)
    p = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([root, p]) != root:
        raise JudgeInputError(f"file path escapes the npu dir: {rel!r}")
    return p


def _load_pt(npu_dir: str, rel) -> dict[str, torch.Tensor]:
    d = torch.load(_npu_path(npu_dir, rel), weights_only=True)
    if not isinstance(d, dict) or not all(isinstance(t, torch.Tensor) for t in d.values()):
        raise ValueError(f"{rel}: expected a dict of tensors")
    return d


def _merge(items: list[dict]) -> tuple[list[dict], dict]:
    checks, rec = [], {}
    for r in items:
        checks += r["checks"]
        rec.update(r["record"])
    return checks, rec


def _check_meta(declared, cold, hot) -> dict:
    if not isinstance(declared, dict) or not declared:
        return result([check("tensor_meta_declared", 0, ">0", False)])
    bad = []
    for label, files in (("cold", cold), ("hot", hot)):
        if set(files) != set(declared):
            bad.append(f"{label}: tensor names {sorted(files)} != declared {sorted(declared)}")
            continue
        for k, m in declared.items():
            if list(files[k].shape) != list(m.get("shape", [])) or str(files[k].dtype) != m.get("dtype"):
                bad.append(f"{label}:{k} shape/dtype {list(files[k].shape)}/{files[k].dtype} != declared {m}")
    return result([check("tensor_meta_matches_files", len(bad), 0, not bad, mismatches=bad[:8])])


def _collective(rec: dict, ctx: Ctx) -> dict:
    col = rec.get("collective")
    if not isinstance(col, dict):
        return result([check("collective_count", None, "design", False, reason="collective field missing")])
    if col.get("applicable") is False:
        if not (isinstance(col.get("reason"), str) and col["reason"].strip()):
            return result([check("collective_count", None, "n/a", False, reason="applicable=false needs a reason")])
        return result([check("collective_not_applicable", col["reason"], "reason given", True)])
    key = col.get("design_key")
    if key not in ctx.collective_design:
        raise JudgeInputError(f"record {rec.get('id')}: collective design value for key {key!r} not given (--collective-design)")
    if not (isinstance(col.get("counter_source"), str) and col["counter_source"].strip()):
        return result([check("collective_count", col.get("measured"), ctx.collective_design[key], False, reason="counter_source missing")])
    return judge_collective(col.get("measured"), ctx.collective_design[key])


def judge_record(rec: dict, ctx: Ctx) -> dict:
    """Judge one record. JudgeInputError propagates (rc 2); runtime problems with the NPU result (missing/unreadable files, golden mismatch) FAIL the item."""
    rid, typ = rec.get("id"), rec.get("type")
    if not isinstance(rid, str) or typ not in ALLOWED_TYPES[ctx.gate]:
        raise JudgeInputError(f"record id/type invalid for {ctx.gate}: id={rid!r} type={typ!r}")
    item = {"id": rid, "type": typ, "pass": False, "checks": [], "record": {}, "error": None}
    try:
        checks, recd = _judge_record(rec, ctx)
        item["checks"], item["record"] = checks, recd
        item["pass"] = bool(checks) and all(c["pass"] for c in checks)
    except JudgeInputError:
        raise
    except (OSError, KeyError, ValueError, RuntimeError, IndexError, TypeError) as e:
        item["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    return item


def _judge_record(rec: dict, ctx: Ctx) -> tuple[list[dict], dict]:
    typ, gate = rec["type"], ctx.gate
    if rec.get("cold_file") == rec.get("hot_file"):
        return [check("cold_hot_distinct_files", rec.get("cold_file"), "two different files", False)], {}
    cold, hot = _load_pt(ctx.npu_dir, rec.get("cold_file")), _load_pt(ctx.npu_dir, rec.get("hot_file"))
    parts = [judge_finite(cold), judge_finite(hot), judge_cold_hot(cold, hot), judge_compile_fail(rec.get("compile_fail")),
             _check_meta(rec.get("tensors"), cold, hot)]
    if gate in ("p3", "p4"):
        parts.append(_collective(rec, ctx))
        if typ != "state_preserve":
            exempt = rec.get("input_source_exempt_reason")
            if gate == "p3" and typ == "exact" and rec.get("input_source") != "golden" and isinstance(exempt, str) and exempt.strip():
                # units without a data input (state reset): the exact check still compares against an independent reference; the reason is recorded in the check
                parts.append(result([check("input_source_exempt", rec.get("input_source"), "golden or exempt: " + exempt.strip(), True)]))
            else:
                parts.append(result([check("input_source_golden", rec.get("input_source"), "golden", rec.get("input_source") == "golden")]))
    gold_ref = rec.get("gold")
    if typ in ("numeric", "exact"):
        key = rec.get("key") or gold_ref["key"]
        npu = _npu_rows(cold[key], rec)
        gold = gold_tensor(ctx, gold_ref, gold_ref["key"])
        if gold_ref.get("reshape_to_npu") and gold.numel() == npu.numel():
            gold = gold.reshape(npu.shape)
        if typ == "exact":
            parts.append(judge_exact(npu, gold))
        else:
            spec = rec["tol"]
            l2, loose, info = resolve_tol(ctx.tol, gate, spec)
            r_routing, r_sparse = needs_injection(spec)
            if r_routing:
                parts.append(result([check("injected_gold_routing", rec.get("injected_routing"), True, rec.get("injected_routing") is True)]))
            if r_sparse:
                parts.append(result([check("injected_gold_sparse_indices", rec.get("injected_sparse_indices"), True, rec.get("injected_sparse_indices") is True)]))
            r = judge_numeric(npu, gold, l2, loose)
            r["record"].update(info)
            parts.append(r)
    elif typ == "router":
        parts.append(judge_router(gold_tensor(ctx, gold_ref, "router_logits"), gold_tensor(ctx, gold_ref, "router_topk_idx"), _npu_rows(cold[rec.get("key") or "router_topk_idx"], rec)))
    elif typ == "indexer":
        geo = ctx.indexer_geometry
        if not (isinstance(geo, dict) and isinstance(geo.get("ratio"), int) and isinstance(geo.get("k"), int)):
            raise JudgeInputError("indexer record without meta indexer_geometry {ratio,k}")
        delta = float(ctx.tol["p3_op"]["indexer"]["delta_layer"])
        parts.append(judge_indexer(gold_tensor(ctx, gold_ref, "indexer_scores"), _npu_rows(cold[rec.get("key") or "indexer_groups"], rec), geo["ratio"], geo["k"], delta,
                                   int(gold_ref.get("query_offset", 0))))
    elif typ == "logits_margin":
        if gate != "p3":
            raise JudgeInputError("logits_margin is a p3 record type")
        npu = _npu_rows(cold[rec.get("key") or "out0"], rec)
        tv, ti = gold_tensor(ctx, gold_ref, "top_val"), gold_tensor(ctx, gold_ref, "top_idx")
        m = float(ctx.tol["p5_model"]["margin_m"])
        r = judge_margin(tv.reshape(-1, tv.shape[-1]), ti.reshape(-1, ti.shape[-1]), npu.reshape(-1, npu.shape[-1]).argmax(-1), m)
        lk = gold_ref.get("logits_key")
        if lk:
            gl = gold_tensor(ctx, gold_ref, lk)
            if gl.numel() == npu.numel():
                r["record"].update({f"logits_{k}": v for k, v in tensor_metrics(npu, gl.reshape(npu.shape)).items()})
        parts.append(r)
    elif typ == "state_preserve":
        before = gold_tensor(ctx, rec["before_gold"], rec["before_gold"]["key"]) if rec.get("before_gold") else cold[rec.get("before_key", "before")]
        parts.append(judge_slots_preserved(before, cold[rec.get("after_key", "after")], rec["dim"], rec.get("preserve_slots"), rec.get("preserve_except")))
    elif typ == "p5_teacher_forced":
        g = ctx.golden.tensors(gold_ref)
        m = float(ctx.tol["p5_model"]["margin_m"])
        parts.append(judge_margin(g["top_val"], g["top_idx"], cold["argmax"], m, cold.get("nll"), g.get("nll")))
    elif typ == "p5_greedy":
        m = float(ctx.tol["p5_model"]["margin_m"])
        tf = _load_pt(ctx.npu_dir, rec["cpu_tf_file"])
        tf_sha = sha256_file(_npu_path(ctx.npu_dir, rec["cpu_tf_file"]))
        parts.append(result([check("cpu_tf_file_sha", tf_sha, rec.get("cpu_tf_sha256"), tf_sha == rec.get("cpu_tf_sha256"))]))
        parts.append(judge_token_order(cold["tokens"], rec.get("npu_tokens_sha256"), rec.get("npu_tokens_recorded_utc"), rec.get("cpu_tf_started_utc")))
        parts.append(judge_greedy(tf["top_val"], tf["top_idx"], cold["tokens"], m))
    return _merge(parts)


# --------------------------------------------------------------------------------------------- gate driver
def judge_gate(gate: str, tol: dict, golden: Golden | None, npu_dir: str, meta: dict, collective_design: dict | None = None,
               expect_records: list | None = None, rss_limit_gib=None) -> tuple[list[dict], list[dict]]:
    """Returns (items, global_checks)."""
    if meta.get("format") != FORMAT or meta.get("gate") != gate:
        raise JudgeInputError(f"npu_meta format/gate mismatch: {meta.get('format')!r}/{meta.get('gate')!r} (want {FORMAT}/{gate})")
    recs = meta.get("records")
    if not isinstance(recs, list):
        raise JudgeInputError("npu_meta.records missing")
    ids = [r.get("id") for r in recs]
    gchecks = [check("records_present", len(recs), ">0", len(recs) > 0),
               check("record_ids_unique", len(ids) - len(set(ids)), 0, len(ids) == len(set(ids)))]
    if expect_records is not None:
        missing, extra = sorted(set(expect_records) - set(ids)), sorted(set(ids) - set(expect_records))
        gchecks.append(check("record_ids_match_expected", len(missing) + len(extra), 0, not missing and not extra, missing=missing[:16], extra=extra[:16]))
    ctx = Ctx(gate, tol, npu_dir, golden, collective_design or {}, meta.get("indexer_geometry"))
    items = [judge_record(r, ctx) for r in recs]
    if gate == "p5":
        sh = meta.get("shapes") or {}
        gchecks += judge_shapes(sh.get("enumerated") or [], sh.get("compiled") or [])["checks"]
        sr = meta.get("short_run") or {}
        gchecks += judge_rss(sr.get("rss_peak_gib"), rss_limit_gib)["checks"]
        gchecks += judge_compile_fail(sr.get("compile_fail"))["checks"]
        gchecks.append(check("short_run_steps", sr.get("steps"), ">=1", isinstance(sr.get("steps"), int) and sr["steps"] >= 1))
    return items, gchecks


def write_new(path: str, doc: dict) -> None:
    """Write json without ever replacing an existing file."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
        f.write("\n")
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise JudgeInputError(f"output exists, not overwritten: {path}")
    finally:
        os.unlink(tmp)


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gate", required=True, choices=["p3", "p4", "p5"])
    ap.add_argument("--tol", required=True)
    ap.add_argument("--golden-manifest", required=True)
    ap.add_argument("--npu", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--expect-tol-sha", default=TOL_SHA256_EXPECTED)
    ap.add_argument("--collective-design", default=None, help="json object {design_key: positive int} or a path to such a file")
    ap.add_argument("--expect-records", default=None, help="json file with the list of record ids that must be present (exactly)")
    ap.add_argument("--env-freeze-sha", default=None)
    ap.add_argument("--rss-limit-gib", type=float, default=None)
    a = ap.parse_args(argv)

    if os.path.exists(a.out):
        raise JudgeInputError(f"output exists, not overwritten: {a.out}")
    tol, tol_sha = load_tol(a.tol, a.expect_tol_sha)
    golden = Golden(a.golden_manifest, tol["basis"]["golden_manifest_sha256"])
    meta_path = os.path.join(a.npu, "npu_meta.json")
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as e:
        raise JudgeInputError(f"cannot read {meta_path}: {e}")
    design = {}
    if a.collective_design:
        raw = open(a.collective_design, encoding="utf-8").read() if os.path.isfile(a.collective_design) else a.collective_design
        design = json.loads(raw)
    expect = json.load(open(a.expect_records, encoding="utf-8")) if a.expect_records else None
    freeze = meta.get("env_freeze_sha256")
    if not (isinstance(freeze, str) and re.fullmatch(r"[0-9a-f]{64}", freeze)):
        raise JudgeInputError("npu_meta.env_freeze_sha256 missing or not 64 hex")
    if a.env_freeze_sha and a.env_freeze_sha != freeze:
        raise JudgeInputError(f"env freeze sha mismatch: meta {freeze} != --env-freeze-sha {a.env_freeze_sha}")
    if a.gate == "p5" and a.rss_limit_gib is None:
        raise JudgeInputError("--rss-limit-gib is required for p5")
    items, gchecks = judge_gate(a.gate, tol, golden, a.npu, meta, design, expect, a.rss_limit_gib)
    failed = [i["id"] for i in items if not i["pass"]]
    status = "PASS" if not failed and all(c["pass"] for c in gchecks) else "FAIL"
    judge_file = os.path.abspath(__file__)
    doc = {
        "gate": a.gate, "name": a.name or tol["name"], "task": tol.get("task"), "status": status,
        "utc": time.strftime(UTC_FMT, time.gmtime()),
        "tol": {"file": os.path.abspath(a.tol), "sha256": tol_sha},
        "golden": {"manifest": os.path.abspath(a.golden_manifest), "sha256": golden.sha},
        "env": {"freeze_sha256": freeze},
        "judge": {"file": judge_file, "sha256": sha256_file(judge_file)},
        "npu_result": {"dir": os.path.abspath(a.npu), "meta_sha256": sha256_file(meta_path), "format": FORMAT},
        "params": {"collective_design": design, "rss_limit_gib": a.rss_limit_gib, "expect_records": bool(expect)},
        "global_checks": gchecks, "items": items,
        "summary": {"records": len(items), "pass": len(items) - len(failed), "fail": len(failed), "failed_ids": failed[:64],
                    "failed_global_checks": [c["name"] for c in gchecks if not c["pass"]]},
    }
    write_new(a.out, doc)
    print(f"[judge] {a.gate} {status} records={len(items)} fail={len(failed)} -> {a.out}")
    return 0 if status == "PASS" else 1


def main(argv: list[str] | None = None) -> int:
    try:
        return run(sys.argv[1:] if argv is None else argv)
    except JudgeInputError as e:
        print(f"[judge] INPUT ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
