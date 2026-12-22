# Host-simulator check of U9b / U10b (indexer_batch.py), TASK-107 gate B1. CPU only (no NPU). Not executed by the author (no furiosa.tcl on the workstation).
# Server files: kernels/{indexer.py,indexer_batch.py,spec.py,sim_indexer_batch.py} -> /root/ksh/handoff/serving/task107/kernels/, judge/judge.py -> /root/ksh/handoff/serving/task107/judge/.
# Command (P=/root/ksh/env/conda_torch2606b0/bin/python, D=/root/ksh/handoff/serving/task107; env HF_HUB_OFFLINE=1 FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4):
#   host index functions only:  $P $D/kernels/sim_indexer_batch.py --host-only --out $D/out/sim_indexer_batch_host.json
#   quick (B=2 layout 0, 3 faults, no B=1 replay):  $P $D/kernels/sim_indexer_batch.py --quick --out $D/out/sim_indexer_batch_quick.json
#   full, one B per command:    $P $D/kernels/sim_indexer_batch.py --B 2 --out $D/out/sim_indexer_batch_B2.json   (then --B 4 -> _B4.json)
#   UNITS dry run before G2 (real shapes; instantiate + synthetic make_inputs + reference, no kernel call):
#                               $P $D/kernels/sim_indexer_batch.py --units-dry --shapes B2 B4 --out $D/out/sim_indexer_batch_units_dry.json
"""TASK-107 simulator check of the batched-decode indexer kernels U9b ``indexer_qk_pool`` and U10b ``indexer_select_pool`` (DEC-090 section 3, gate B1).

Every kernel is called through ``furiosa.torch.kernel(build(shape))`` on CPU tensors after ``set_multi_chip(2)`` (same pattern as sim_ple_indexer.py). Shapes are reduced like
sim_ple_indexer.py ``sim_*`` (K=4 groups, Gcap=32, A=24; dense regime = c <= 4K+3 = 19 visible tokens, the analogue of c <= 2051). KV slots use the real region size 32769.

Reference (KN-002): each request is a synthetic sequence (seeded, synthetic indexer weights seed 5 as indexer.make_inputs_u9); ONE HF ``Qwen4MoeTextQSAIndexer`` call over
the whole sequence (indexer.hf_indexer_run) gives the decode query of the last position p: q_rot[p], scores[p], HF selection indices[p], compressed keys k_rot of the
complete groups and the raw keys ``index_qk_proj(x)[:, 512:640]`` (the tail state). Every row of a batch is compared on its own against its request's HF values:
  U9b  q (rel_l2), the compressed row of a group the step completes (rel_l2), all other rows of the row's ck region bit-identical to the input state, tail rows
       (kept rows bit-identical, new raw key rel_l2, rest exact zero; completed group -> all four rows exact zero). tol: p4_layer.indexed_attention.block_out.rel_l2.
  U10b dense rows: kv_gather_index / kv_valid / sel_groups / n_valid exactly equal to indexer.reference_u10_runner (HF selection rebuilt in the kernel layout) + b*32769;
       sparse rows: DEC-081 band judge (judge.judge_indexer, p3_op.indexer.delta_layer) + kv entries rebuilt by an explicit host loop from the kernel's own sel_groups;
       all rows: invalid entries == b*32769 (own DUMMY), live entries inside (b*32769, (b+1)*32769), kv_valid == (entry - b*32769 > 0), n_valid == sum(kv_valid) == HF count.
Record only (no verdict): bytes vs the B=1 kernels U9 ``indexer_qk_broadcast`` / U10 ``indexer_select`` run on the same row data; bytes of the same request at a different row
(row 0 <-> highest row layouts, DEC-090 R-B2/R-B5b spirit).
Fault injections (DEC-090 R-B4, must be DETECTED = the clean judgement fails on some row): (b) U10b ``slot_base`` of one row >= 1 + 32769 (gather index +32769);
(d_ck) U9b ``group_idx`` of one row >= 1 without its region base (row completes a group); (d_tail) U9b ``slot_idx``/``tail_idx`` of one row >= 1 without the tail base.
Results are written after every step (atomic). Counters are counted values. Simulator results only: this does not claim NPU correctness.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "judge"))

import judge  # noqa: E402
from spec import KernelInputs, Shape, load_kernel_module  # noqa: E402

TOL_PATH = "/root/ksh/handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json"
TOL_SHA = "6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931"
SNAPSHOT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"

K_SIM, GCAP_SIM, A_SIM = 4, 32, 24
REGION = 32768 + 1  # KV slots per region, written here from DEC-090 section 1 (independent of indexer_batch.REGION_SLOTS)
GRP = 4
# request -> decode position p (sequence length p + 1) and seed. dense: c <= 19; p % 4 == 3 completes a group this step.
REQUESTS = {"S": (14, 101), "M": (11, 102), "L": (103, 103), "L2": (89, 104), "L3": (122, 105)}
LAYOUTS = {2: (("S", "L"), ("L", "S")), 4: (("M", "L", "L2", "L3"), ("L3", "L2", "L", "M"))}

REPORT: dict = {"stage": "sim_indexer_batch", "steps": {}}
OUT = {"path": None}


def flush():
    if OUT["path"]:
        os.makedirs(os.path.dirname(os.path.abspath(OUT["path"])), exist_ok=True)
        with open(OUT["path"] + ".tmp", "w") as f:
            json.dump(REPORT, f, indent=1, default=str)
        os.replace(OUT["path"] + ".tmp", OUT["path"])


def step(name: str, **kw):
    REPORT["steps"][name] = kw
    flush()
    print(f"[sim] {name}: {json.dumps(kw, default=str)[:600]}", flush=True)


def metrics(npu: torch.Tensor, ref: torch.Tensor) -> dict:
    m = judge.tensor_metrics(npu.float(), ref.float())
    m["finite"] = bool(torch.isfinite(npu.float()).all())
    return m


def close(m: dict, tol: float) -> bool:
    return bool(m["finite"] and m["rel_l2"] <= tol)


class Ctx:
    def __init__(self, tol: dict):
        self.ix = load_kernel_module("indexer")
        self.ib = load_kernel_module("indexer_batch")
        self.rel_tol = float(tol["p4_layer"]["indexed_attention"]["block_out.rel_l2"])
        self.delta = float(tol["p3_op"]["indexer"]["delta_layer"])
        self.w = self.ix.synthetic_indexer_weights(5)
        self.qk_w = self.w["self_attn.indexer.index_qk_proj.weight"]
        self.cfg = None
        self.mods: dict = {}
        self.reqs: dict = {}
        self.calls = 0

    def kernel(self, key: str, build, shape: Shape):
        if key not in self.mods:
            from furiosa.torch import kernel

            self.mods[key] = kernel(build(shape))
        return self.mods[key]

    def run(self, key, build, shape, inputs):
        self.calls += 1
        return self.kernel(key, build, shape)(*inputs)

    def request(self, name: str) -> dict:
        if name not in self.reqs:
            if self.cfg is None:
                self.cfg = self.ix._hf_config(K_SIM * GRP)
            p, seed = REQUESTS[name]
            x = torch.randn(p + 1, self.ix.HIDDEN, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
            cap = self.ix.hf_indexer_run(self.cfg, self.w, x)
            raw_k = torch.nn.functional.linear(x, self.qk_w)[:, 512:640].contiguous()
            self.reqs[name] = {"name": name, "p": p, "x": x, "cap": cap, "raw_k": raw_k, "g0": p // GRP, "r0": p % GRP, "done": p % GRP == GRP - 1,
                               "complete": (p + 1) // GRP, "k_rot": cap["k_rot"].to(torch.bfloat16)}
        return self.reqs[name]


# ------------------------------------------------------------------------------------------------ host index functions
def check_host(ctx: Ctx):
    """indexer_batch host helpers vs the B=1 host_indices of each row plus the DEC-090 offsets written here (b*4, b*(Gcap+1), b*32769)."""
    ib, ix = ctx.ib, ctx.ix
    cases = []
    for gcap, pos in ((8192, [0, 3, 4, 14, 103, 32767]), (GCAP_SIM, [14, 103, 11, 122])):
        B = len(pos)
        h = ib.host_indices_batch(pos, gcap)
        bad = []
        for b, p in enumerate(pos):
            h1 = ix.host_indices(p, 1, 1, gcap)
            exp_t = [(B * GRP + int(t) - GRP) if int(t) >= GRP else (b * GRP + int(t)) for t in h1["tail_idx"]]
            if int(h["slot_idx"][b]) != b * GRP + int(h1["slot_idx"][0]):
                bad.append((b, "slot_idx"))
            if int(h["group_idx"][b]) != b * (gcap + 1) + int(h1["group_idx"][0]):
                bad.append((b, "group_idx"))
            if h["tail_idx"][b * GRP:(b + 1) * GRP].tolist() != exp_t:
                bad.append((b, "tail_idx"))
            for k in ("complete", "complete4", "query_counts"):
                if int(h[k][b]) != int(h1[k][0]):
                    bad.append((b, k))
            if int(h["query_counts"][b]) < 1:
                bad.append((b, "query_counts>=1"))
            if int(h["slot_base"][b]) != b * REGION or int(h["kv_scatter_index"][b]) != b * REGION + p + 1 or ib.kv_slot(b, p) != b * REGION + p + 1:
                bad.append((b, "slot"))
        if int(h["group_idx"][B]) != (B - 1) * (gcap + 1) + gcap:
            bad.append((B, "zero_group_trash"))
        idx_all = h["group_idx"].tolist()
        if len(set(idx_all)) != len(idx_all):
            bad.append((-1, "group_idx_duplicates"))
        cases.append({"gcap": gcap, "positions": pos, "mismatches": bad})
    raises = {}
    for label, fn in (("p=32768", lambda: ib.host_indices_batch([5, 32768])), ("p=-1", lambda: ib.host_indices_batch([-1])),
                      ("p=128,gcap=32", lambda: ib.host_indices_batch([128], GCAP_SIM)), ("no_active_row", lambda: ib.decode_rows([3, 4], [7, 8], [False, False], 2))):
        try:
            fn()
            raises[label] = False
        except ValueError:
            raises[label] = True
    pos, tok = ib.decode_rows([10, 7], [55, 66], [True, False], eos_id=2)
    pad_ok = pos == [10, 7] and tok == [55, 2]
    ok = all(not c["mismatches"] for c in cases) and all(raises.values()) and pad_ok
    step("host_index_functions", cases=cases, out_of_range_raises=raises, padding_row_eos_fixed_p=pad_ok, **{"pass": ok})


# ------------------------------------------------------------------------------------------------ U9b
def u9b_inputs(ctx: Ctx, reqs: list[dict]) -> tuple[list, dict]:
    ix, ib = ctx.ix, ctx.ib
    B, gc = len(reqs), GCAP_SIM + 1
    idx = ib.host_indices_batch([r["p"] for r in reqs], GCAP_SIM)
    x = torch.stack([r["x"][r["p"]] for r in reqs])
    cos = torch.stack([r["cap"]["cos"][r["p"]] for r in reqs])
    sin = torch.stack([r["cap"]["sin"][r["p"]] for r in reqs])
    z = torch.zeros(1, cos.shape[-1], dtype=cos.dtype)
    gcos = torch.cat([torch.stack([r["cap"]["cos"][r["g0"] * GRP] for r in reqs]), z])
    gsin = torch.cat([torch.stack([r["cap"]["sin"][r["g0"] * GRP] for r in reqs]), z])
    tail = torch.zeros(B * GRP, ix.DIX, dtype=torch.bfloat16)
    ck = torch.zeros(B * gc, ix.DIX, dtype=torch.bfloat16)
    for b, r in enumerate(reqs):
        g0, p = r["g0"], r["p"]
        tail[b * GRP: b * GRP + r["r0"]] = r["raw_k"][g0 * GRP: p]
        ck[b * gc: b * gc + g0] = r["k_rot"][:g0]
    args = [x.contiguous(), ctx.qk_w.reshape(ix.HN, ix.DIX, ix.HIDDEN).contiguous(), ctx.w["self_attn.indexer.q_layernorm.weight"].contiguous(),
            ctx.w["self_attn.indexer.k_layernorm.weight"].contiguous(), ix.rope_val_from_cos_sin(cos, sin).contiguous(), ix.rope_val_from_cos_sin(gcos, gsin).contiguous(),
            idx["slot_idx"].clone(), idx["group_idx"].clone(), idx["tail_idx"].clone(), tail, ck]
    return args, idx


def judge_u9b_row(ctx: Ctx, r: dict, b: int, q_out, ck_before, ck_after, tail_after) -> dict:
    gc, g0, r0, p = GCAP_SIM + 1, r["g0"], r["r0"], r["p"]
    reg_a, reg_b = ck_after[b * gc: b * gc + GCAP_SIM], ck_before[b * gc: b * gc + GCAP_SIM]
    keep = [g for g in range(GCAP_SIM) if g != g0]
    chk, met = {}, {}
    met["q"] = metrics(q_out[b], r["cap"]["q_rot"][p])
    chk["q_rel_l2"] = close(met["q"], ctx.rel_tol)
    chk["ck_other_rows_unchanged"] = judge.bit_identical(reg_a[keep], reg_b[keep])
    if r["done"]:
        met["ck_new_group"] = metrics(reg_a[g0], r["k_rot"][g0])
        chk["ck_new_group_rel_l2"] = close(met["ck_new_group"], ctx.rel_tol)
    tb = tail_after[b * GRP:(b + 1) * GRP]
    if r["done"]:
        chk["tail_zero_after_complete"] = bool((tb.float() == 0).all())
    else:
        chk["tail_kept_rows_exact"] = judge.bit_identical(tb[:r0], r["raw_k"][g0 * GRP: p])
        met["tail_new_key"] = metrics(tb[r0], r["raw_k"][p])
        chk["tail_new_key_rel_l2"] = close(met["tail_new_key"], ctx.rel_tol)
        chk["tail_rest_zero"] = bool((tb[r0 + 1:].float() == 0).all())
    return {"request": r["name"], "p": p, "checks": chk, "metrics": met, "pass": all(chk.values())}


def run_u9b(ctx: Ctx, reqs: list[dict], fault: str | None = None, fault_row: int = -1):
    B = len(reqs)
    args, idx = u9b_inputs(ctx, reqs)
    if fault == "d_ck":
        args[7][fault_row] -= fault_row * (GCAP_SIM + 1)
    elif fault == "d_tail":
        args[6][fault_row] -= fault_row * GRP
        args[8][fault_row * GRP:(fault_row + 1) * GRP] -= fault_row * GRP
    ck_before, tail_before = args[10].clone(), args[9].clone()
    q_out = ctx.run(f"u9b_B{B}", ctx.ib.build_u9b, Shape(f"u9b_B{B}", {"B": B, "Gcap": GCAP_SIM}), args)
    rows = [judge_u9b_row(ctx, r, b, q_out, ck_before, args[10], args[9]) for b, r in enumerate(reqs)]
    return rows, {"q": q_out, "ck_before": ck_before, "tail_before": tail_before, "ck": args[10], "tail": args[9], "args": args}


def b1_u9_record(ctx: Ctx, reqs: list[dict], res: dict) -> list[dict]:
    """Record only: B=1 U9 (indexer_qk_broadcast, T=1) on each row's own data vs the U9b bytes of that row."""
    ix, gc, out = ctx.ix, GCAP_SIM + 1, []
    a = res["args"]
    for b, r in enumerate(reqs):
        h1 = ix.host_indices(r["p"], 1, 1, GCAP_SIM)
        rope_g = torch.stack([a[5][b], torch.zeros_like(a[5][b])])  # group g0 row, zero second window group (its key is 0)
        tail1 = res["tail_before"][b * GRP:(b + 1) * GRP].clone()
        ck1 = res["ck_before"][b * gc:(b + 1) * gc].clone()
        q1 = ctx.run("u9_T1", ix.build_u9, Shape("u9_T1", {"T": 1, "chips": 1, "Gcap": GCAP_SIM}),
                     (a[0][b:b + 1].contiguous(), a[1], a[2], a[3], a[4][b:b + 1].contiguous(), rope_g.contiguous(), h1["slot_idx"], h1["group_idx"], h1["tail_idx"], tail1, ck1))
        rows = [g for g in range(GCAP_SIM) if g != r["g0"] + 1]  # B=1 also writes the zero window group into row g0+1 (indexer_batch docstring)
        out.append({"row": b, "request": r["name"], "q_bytes_equal": judge.bit_identical(q1[0], res["q"][b]),
                    "ck_region_bytes_equal": judge.bit_identical(ck1[rows], res["ck"][b * gc: b * gc + GCAP_SIM][rows]),
                    "tail_bytes_equal": judge.bit_identical(tail1, res["tail"][b * GRP:(b + 1) * GRP])})
    return out


# ------------------------------------------------------------------------------------------------ U10b
def u10b_inputs(ctx: Ctx, reqs: list[dict]) -> tuple[list, dict]:
    ix, ib = ctx.ix, ctx.ib
    B, gc = len(reqs), GCAP_SIM + 1
    idx = ib.host_indices_batch([r["p"] for r in reqs], GCAP_SIM)
    q = torch.stack([r["cap"]["q_rot"][r["p"]] for r in reqs]).to(torch.bfloat16).contiguous()
    junk = (4.0 * torch.randn(B * gc, ix.DIX, generator=torch.Generator().manual_seed(77))).to(torch.bfloat16)  # rows >= complete and trash: never scored
    ck = junk.clone()
    for b, r in enumerate(reqs):
        ck[b * gc: b * gc + r["complete"]] = r["k_rot"][: r["complete"]]
    return [q, ck, idx["complete"].clone(), idx["complete4"].clone(), idx["query_counts"].clone(), idx["slot_base"].clone()], idx


def own_sel_layout(sel_row: torch.Tensor, complete: int, qc: int) -> torch.Tensor:
    """Explicit loop: row-local kv layout implied by the kernel's own sel_groups (tokens 4g+q+1 of every valid group, then the <= 3 tail slots, 0 elsewhere)."""
    e = torch.zeros(A_SIM, dtype=torch.int32)
    for i, g in enumerate(sel_row.tolist()):
        if g >= 0:
            for q in range(GRP):
                e[GRP * i + q] = GRP * g + q + 1
    for j in range(3):
        t = GRP * complete + j
        if t < qc:
            e[GRP * K_SIM + j] = t + 1
    return e


def judge_u10b_row(ctx: Ctx, r: dict, b: int, outs) -> dict:
    kv, valid, sel, nval = (o.to(torch.int32) for o in outs)
    p, comp = r["p"], r["complete"]
    hf_row = r["cap"]["indices"][p:p + 1].to(torch.int32)
    ref = ctx.ix.reference_u10_runner(Shape("ref", {"K": K_SIM, "A": A_SIM}), KernelInputs((None, None, torch.tensor([comp], dtype=torch.int32), None, None),
                                                                                          reference_extra={"indices": hf_row}))
    base = b * REGION
    kvb, vb = kv[b], valid[b]
    live, dead = kvb[vb == 1], kvb[vb == 0]
    chk = {"dummy_is_own_region_base": bool((dead == base).all()), "live_inside_own_region": bool(((live > base) & (live < base + REGION)).all()),
           "kv_valid_is_local_positive": bool(torch.equal(vb, ((kvb - base) > 0).to(torch.int32))),
           "n_valid_sum": int(nval[b]) == int(vb.sum()), "n_valid_equals_hf_count": int(nval[b]) == int((hf_row >= 0).sum()),
           "kv_matches_own_sel": bool(torch.equal(kvb - base, own_sel_layout(sel[b], comp, p + 1)))}
    exact = {"kv": bool(torch.equal(kvb, ref["out0"][0] + base)), "valid": bool(torch.equal(vb, ref["out1"][0])), "sel": bool(torch.equal(sel[b], ref["out2"][0])),
             "n_valid": int(nval[b]) == int(ref["out3"][0])}
    dense = comp <= K_SIM
    rec = {"request": r["name"], "p": p, "regime": "dense" if dense else "sparse", "exact_vs_hf_layout": exact}
    if dense:
        chk["dense_exact_vs_hf"] = all(exact.values())
    else:
        band = judge.judge_indexer(r["cap"]["scores"][p:p + 1], sel[b:b + 1], GRP, K_SIM, ctx.delta, query_offset=p)
        chk["sparse_band_judge"] = bool(band["pass"])
        rec["band_record"] = band["record"]
    rec["checks"] = chk
    rec["pass"] = all(chk.values())
    return rec


def run_u10b(ctx: Ctx, reqs: list[dict], fault: str | None = None, fault_row: int = -1):
    B = len(reqs)
    args, idx = u10b_inputs(ctx, reqs)
    if fault == "b":
        args[5][fault_row] += REGION
    outs = ctx.run(f"u10b_B{B}", ctx.ib.build_u10b, Shape(f"u10b_B{B}", {"B": B, "Gcap": GCAP_SIM, "K": K_SIM, "A": A_SIM}), args)
    rows = [judge_u10b_row(ctx, r, b, outs) for b, r in enumerate(reqs)]
    return rows, {"outs": outs, "args": args}


def b1_u10_record(ctx: Ctx, reqs: list[dict], res: dict) -> list[dict]:
    ix, gc, out = ctx.ix, GCAP_SIM + 1, []
    kv, valid, sel, nval = (o.to(torch.int32) for o in res["outs"])
    for b, r in enumerate(reqs):
        h1 = ix.host_indices(r["p"], 1, 1, GCAP_SIM)
        o1 = ctx.run("u10_T1", ix.build_u10, Shape("u10_T1", {"T": 1, "K": K_SIM, "Gcap": GCAP_SIM, "A": A_SIM}),
                     (res["args"][0][b:b + 1].contiguous(), res["args"][1][b * gc:(b + 1) * gc].contiguous(), h1["complete"], h1["complete4"], h1["query_counts"]))
        o1 = [o.to(torch.int32) for o in o1]
        out.append({"row": b, "request": r["name"], "kv_local_bytes_equal": bool(torch.equal(o1[0][0], kv[b] - b * REGION)),
                    "valid_bytes_equal": bool(torch.equal(o1[1][0], valid[b])), "sel_bytes_equal": bool(torch.equal(o1[2][0], sel[b])),
                    "n_valid_equal": int(o1[3][0]) == int(nval[b])})
    return out


# ------------------------------------------------------------------------------------------------ driver
def fault_row(layout: tuple, cond) -> int:
    rows = [b for b in range(1, len(layout)) if cond(REQUESTS[layout[b]][0])]
    return rows[-1] if rows else -1


def failed(rows: list[dict]) -> dict:
    return {str(b): [k for k, v in r["checks"].items() if not v] for b, r in enumerate(rows) if not r["pass"]}


def check_batch(ctx: Ctx, B: int, layouts: list[int], b1: bool, faults: bool):
    per_request: dict = {}
    for li in layouts:
        layout = LAYOUTS[B][li]
        reqs = [ctx.request(n) for n in layout]
        t0 = time.time()
        rows9, res9 = run_u9b(ctx, reqs)
        rec = {}
        if b1:
            rec["b1_record"] = b1_u9_record(ctx, reqs, res9)
        step(f"U9b_B{B}_L{li}", layout=list(layout), rows=rows9, seconds=round(time.time() - t0, 1), **rec, **{"pass": all(r["pass"] for r in rows9)})
        t0 = time.time()
        rows10, res10 = run_u10b(ctx, reqs)
        rec = {"b1_record": b1_u10_record(ctx, reqs, res10)} if b1 else {}
        step(f"U10b_B{B}_L{li}", layout=list(layout), rows=rows10, seconds=round(time.time() - t0, 1), **rec, **{"pass": all(r["pass"] for r in rows10)})
        kv = res10["outs"][0].to(torch.int32)
        for b, n in enumerate(layout):
            r = ctx.request(n)
            per_request.setdefault(n, []).append({"row": b, "q": res9["q"][b].clone(), "ck_g0": res9["ck"][b * (GCAP_SIM + 1) + r["g0"]].clone(),
                                                  "tail": res9["tail"][b * GRP:(b + 1) * GRP].clone(), "kv_local": kv[b] - b * REGION,
                                                  "sel": res10["outs"][2][b].clone()})
    moved = {}
    for n, occ in per_request.items():
        if len(occ) > 1 and occ[0]["row"] != occ[1]["row"]:
            a, c = occ[0], occ[1]
            moved[n] = {"rows": [a["row"], c["row"]], "q": judge.bit_identical(a["q"], c["q"]), "ck_g0": judge.bit_identical(a["ck_g0"], c["ck_g0"]),
                        "tail": judge.bit_identical(a["tail"], c["tail"]), "kv_local": bool(torch.equal(a["kv_local"], c["kv_local"])),
                        "sel": bool(torch.equal(a["sel"].to(torch.int32), c["sel"].to(torch.int32)))}
    if moved:
        step(f"row_move_record_B{B}", note="record only: same request at a different row (bytes)", requests=moved)
    if not faults:
        return
    specs = (("b", "U10b", lambda p: True), ("d_ck", "U9b", lambda p: p % GRP == GRP - 1), ("d_tail", "U9b", lambda p: p % GRP != GRP - 1))
    for name, unit, cond in specs:
        # faults search every layout of this B (not only the selected ones), so --quick still finds a row for each fault
        pick = next(((li, fault_row(LAYOUTS[B][li], cond)) for li in range(len(LAYOUTS[B])) if fault_row(LAYOUTS[B][li], cond) >= 1), None)
        if pick is None:
            step(f"fault_{name}_B{B}", error="no layout row >= 1 of this B satisfies the fault condition", **{"pass": False})
            continue
        li, fr = pick
        reqs = [ctx.request(n) for n in LAYOUTS[B][li]]
        rows = (run_u10b if unit == "U10b" else run_u9b)(ctx, reqs, fault=name, fault_row=fr)[0]
        fl = failed(rows)
        step(f"fault_{name}_B{B}", unit=unit, layout=list(LAYOUTS[B][li]), fault_row=fr, failed_rows_checks=fl, detected=bool(fl), **{"pass": bool(fl)})


# ------------------------------------------------------------------------------------------------ UNITS dry run (runner contract, no kernel call)
def check_units_dry(ctx: Ctx, names: list[str]):
    """For every UNITS shape of indexer_batch (real sizes Gcap 8192, K 512, A 2056): TCL ``instantiate`` (no compile, no call), make_inputs (synthetic, HF per row) and
    reference, then shape/consistency checks of the reference against the inputs and the row positions (what the runner will compare the NPU outputs with)."""
    ib = ctx.ib
    for uname, spec in ib.UNITS.items():
        for sh in spec.shapes:
            if names and sh.name not in names:
                continue
            t0 = time.time()
            spec.build(sh)
            t_build = time.time() - t0
            inp = spec.make_inputs(sh, None, None)
            ref = spec.reference(sh, inp)
            t_ref = time.time() - t0 - t_build
            pos, B = list(sh.params["rows"]), int(sh.params["B"])
            gc, chk = int(sh.params["Gcap"]) + 1, {}
            chk["rows_match_B"] = len(pos) == B and sh.params["Nb"] == B * REGION
            chk["collectives_zero"] = spec.collectives_for(sh.name)[0] == 0
            if uname == "U9b":
                chk["n_inputs_11"] = len(inp) == 11
                chk["out0_shape"] = tuple(ref["out0"].shape) == (B, 4, 128)
                chk["pool_shapes"] = ref["mut__ck_pool"].shape == inp[10].shape == (B * gc, 128) and ref["mut__tail_pool"].shape == inp[9].shape == (B * GRP, 128)
                changed = sorted(int(i) for i in (ref["mut__ck_pool"] != inp[10]).any(-1).nonzero().flatten())
                chk["ck_changes_only_row_g0_of_each_region"] = set(changed) <= {b * gc + p // GRP for b, p in enumerate(pos)} and len(changed) == B
                chk["tail_zero_iff_group_completes"] = all(bool((ref["mut__tail_pool"][b * GRP:(b + 1) * GRP] == 0).all()) == (p % GRP == GRP - 1) for b, p in enumerate(pos))
            else:
                kv, valid, sel, nval = (ref[f"out{i}"] for i in range(4))
                chk["n_inputs_6"] = len(inp) == 6
                chk["out_shapes"] = tuple(kv.shape) == (B, int(sh.params["A"])) and tuple(sel.shape) == (B, int(sh.params["K"])) and tuple(nval.shape) == (B,)
                ok = True
                for b, p in enumerate(pos):
                    base, comp = b * REGION, (p + 1) // GRP
                    tail = min(3, p + 1 - GRP * comp)
                    want = GRP * min(comp, int(sh.params["K"])) + tail  # dense: every visible token; sparse: K groups + tail
                    ok &= bool((kv[b][valid[b] == 0] == base).all()) and bool(((kv[b][valid[b] == 1] > base) & (kv[b][valid[b] == 1] <= base + p + 1)).all())
                    ok &= int(nval[b]) == int(valid[b].sum()) == want
                chk["rows_in_own_region_and_counts"] = ok
            step(f"units_dry_{uname}_{sh.name}", rows=pos, input_source=inp.reference_extra.get("input_source"), build_s=round(t_build, 1),
                 inputs_reference_s=round(t_ref, 1), checks=chk, **{"pass": all(chk.values())})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, nargs="+", default=[2, 4], choices=[2, 4])
    ap.add_argument("--layouts", default="all", choices=["all", "0", "1"])
    ap.add_argument("--no-b1", action="store_true", help="skip the record-only B=1 U9/U10 replay of every row")
    ap.add_argument("--no-faults", action="store_true")
    ap.add_argument("--quick", action="store_true", help="B=2, layout 0, no B=1 replay; the 3 faults still run (each on the first B=2 layout that has a candidate row)")
    ap.add_argument("--host-only", action="store_true", help="host index functions only (no kernel)")
    ap.add_argument("--units-dry", action="store_true", help="indexer_batch.UNITS: instantiate + make_inputs + reference at the real shapes, no kernel call")
    ap.add_argument("--shapes", nargs="*", default=["B2", "B4"], help="UNITS shape names for --units-dry (all: B2 B2_swap B4 B4_swap)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="sim_indexer_batch.json")
    ap.add_argument("--snapshot", default=SNAPSHOT)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.environ["T103_SNAPSHOT"] = args.snapshot
    OUT["path"] = args.out
    tol, sha = judge.load_tol(TOL_PATH, TOL_SHA)
    REPORT.update({"tol_sha256": sha, "args": vars(args), "torch": torch.__version__, "shapes": {"K": K_SIM, "Gcap": GCAP_SIM, "A": A_SIM, "region": REGION}})
    flush()
    failures = []
    t_all = time.time()
    if not args.host_only:
        from furiosa.torch import set_multi_chip

        set_multi_chip(2)  # before any kernel is built (sim_ple_indexer.py:296)
    ctx = Ctx(tol)
    runs = [("host", lambda: check_host(ctx))]
    if args.units_dry:
        runs = [("units_dry", lambda: check_units_dry(ctx, args.shapes))]
    elif not args.host_only:
        bs = [2] if args.quick else args.B
        lay = [0] if args.quick else ([0, 1] if args.layouts == "all" else [int(args.layouts)])
        b1 = not (args.no_b1 or args.quick)
        for B in bs:
            runs.append((f"B{B}", lambda B=B: check_batch(ctx, B, lay, b1, not args.no_faults)))
    for name, fn in runs:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failures.append(name)
            step(f"{name}_ERROR", error=repr(e)[:6000], traceback=traceback.format_exc()[-3000:])
    judged = [bool(v["pass"]) for v in REPORT["steps"].values() if isinstance(v, dict) and isinstance(v.get("pass"), bool)]
    REPORT["summary"] = {"failures": failures, "judged_steps": len(judged), "judged_pass": int(sum(judged)), "kernel_calls": ctx.calls,
                         "seconds": round(time.time() - t_all, 1), "all_pass": bool(judged) and all(judged) and not failures}
    flush()
    print(json.dumps(REPORT["summary"]))
    return 0 if REPORT["summary"]["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
