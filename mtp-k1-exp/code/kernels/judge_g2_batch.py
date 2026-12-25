# G2 judge (CPU only, no NPU) of the batched-decode units: indexer_batch U9b / U10b, every batch_units unit, batch_groups groups and migration kernels. NOT executed by the author.
# Server files: kernels/{spec,hc,bf16_variants,sdk_units,attention,relayout,indexer,indexer_batch,batch_units,batch_groups,migrate_batch,judge_g2_batch}.py in /root/ksh/handoff/serving/task107/kernels/,
#   judge/judge.py in /root/ksh/handoff/serving/task107/judge/, runner = /root/ksh/handoff/serving/task103/code/runner/run_unit.py (loaded by file path, not run).
# Command (P=/root/ksh/env/conda_torch2606b0/bin/python, D=/root/ksh/handoff/serving/task107), one or more run dirs of one code root:
#   cd $D && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 $P kernels/judge_g2_batch.py --out out/judge_g2_<tag>.json --run-dir out/g2_runs/<unit>__<shape>__golden__<utc> [...]
"""TASK-107 G2 judge of batched-decode unit results (runner format qwen4_npu_result_v1: <run dir>/{npu_meta.json, cold.pt, hot.pt}).

Why: the runner check of a unit (runner/run_unit.py:700-742) is one rel_l2 over the whole tensor, so a wrong row or a wrong pool slot can hide in it, and a unit whose
tol key has no rel_l2 (U10b: p3_op.indexer.delta_layer) gets no verdict (runner_check_pass null). This judge compares every ROW of the NPU cold output with the
per-row reference of the unit module (HF on that row alone, KN-002) and checks the pool-region rules of DEC-090 sections 1 and 3.

Per run dir:
  1. npu_meta.json: run_status OK or CHECK_FAILED (a runner check result is not a verdict here), compile_fail total 0, cold / hot bit-identical (recomputed from the
     files, judge.judge_cold_hot), finite (judge.judge_finite).
  2. Inputs rebuilt with the RUN's own arguments (npu_meta run.args: module, unit, shape, layer, golden, golden_kind, input_set, state_prefix, sdk_layout,
     golden_manifest, tol, seed) through the runner's own loaders (run_unit.load_layer_state / load_golden, sha-checked) and spec.make_inputs; every input tensor
     sha256 must equal the sha the runner recorded at stage "inputs" (tensors > 1 GiB are skipped by the runner and here). Reference = spec.reference.
  3. Row judgement:
     U9b   per row b: q (out0[b]) rel_l2 <= tol p4_layer.indexed_attention.block_out.rel_l2 (the U9 block value the simulator check uses); ck_pool region b rows
           except g0 bit-identical to the input; row g0 rel_l2 vs the reference; tail rows of b: group completed -> all zero, else kept rows bit-identical to the
           input, new key rel_l2, rest zero.
     U10b  per row b (same rules as the B=1 U10 judgement: judge.judge_indexer, DEC-081 band, delta = tol p3_op.indexer.delta_layer, query_offset = p; dense rows
           complete <= K exact against the reference layout) plus the region rules: DUMMY entries == b*32769, live entries in (b*32769, b*32769 + p + 1],
           kv_valid == (entry - b*32769 > 0) (computed before slot_base), n_valid == sum(kv_valid) == 4*min(complete, K) + tail count, kv entries == the
           row-local layout of the kernel's own sel_groups.
     batch_units (batch_units.row_rule): numeric rows judge.judge_numeric with rel_l2 / rel_max_loose of the unit tol_keys for the run's layer type; R1 / R2
           exact (judge.judge_exact); U16 p5 margin rule (judge.judge_margin, margin_m) against the reference logits of the row; pools (U5 ssm / conv, U8 k / v):
           own slot of every row judged (numeric, conv exact), every other slot bit-identical to the reference (judge.judge_slots_preserved); U13a rows in the
           router gap band are recorded and not judged.
     batch_groups (batch_groups.row_rule): groups ('parts'): every output judged per row by the member that produces it (M_GDN_B / M_ATT_B layer output with the
           hc_out tolerance of the layer type, router-gap band rows recorded only; M_ATT_A inj = HC tolerance, q / gate / KV pools = the U8 rules above, qi / ck /
           tail pools = the U9b rules above); migration (R-B6): region b bit-identical to the staging rows, sha256 of every other region (and every row outside the
           regions, GDN slot 0) unchanged, whole pool bit-identical to the reference, out0 == the first destination row.
Output: --out JSON (refused if it exists), rewritten atomically after every run dir. rc 0 every judged run passes, 1 a run fails, 2 input / setup error.
Synthetic runs are judged by the same rules and marked input_source synthetic (record only, as judge.py treats synthetic records).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "judge"))

import torch  # noqa: E402

import judge  # noqa: E402
from spec import KernelInputs, Shape  # noqa: E402

RUNNER_DEFAULT = "/root/ksh/handoff/serving/task103/code/runner/run_unit.py"
REGION = 32768 + 1  # KV slots per region (DEC-090 section 1), written here independently of the kernel modules
GRP = 4
LAYER_TYPES = ("indexed_attention", "linear_attention", "linear_attention_ple")


# ------------------------------------------------------------------------------------------------ tolerance
def thresholds(tol: dict, tol_keys, layer_type: str | None) -> dict:
    """rel_l2 / rel_max_loose / margin_m of the tol_keys tuples of one layer type (tuples of another layer type are skipped, as runner resolve_tol_keys).
    Two different values of one kind are an input error (no silent pick)."""
    vals: dict[str, set] = {"rel_l2": set(), "rel_max_loose": set(), "margin_m": set()}
    for keys in tol_keys:
        typed = [k for k in keys if k in LAYER_TYPES]
        if typed and typed[0] != layer_type:
            continue
        node = tol
        try:
            for k in keys:
                node = node[k]
        except (KeyError, TypeError) as e:
            raise judge.JudgeInputError(f"tol key {'.'.join(keys)} unresolved: {e!r}")
        if isinstance(node, bool) or not isinstance(node, (int, float)):
            continue
        if keys[-1] == "margin_m":
            vals["margin_m"].add(float(node))
        elif "rel_max_loose" in keys:
            vals["rel_max_loose"].add(float(node))
        elif str(keys[-1]).endswith("rel_l2"):
            vals["rel_l2"].add(float(node))
    out = {}
    for k, v in vals.items():
        if len(v) > 1:
            raise judge.JudgeInputError(f"ambiguous {k} thresholds {sorted(v)} for layer type {layer_type}")
        if v:
            out[k] = v.pop()
    return out


def _prefixed(res: dict, prefix: str) -> list[dict]:
    return [dict(c, name=f"{prefix}{c['name']}") for c in res["checks"]]


def _row(b: int, p: int, checks: list[dict], excluded: bool = False, **rec) -> dict:
    ok = bool(checks) and all(c["pass"] for c in checks)
    return {"row": b, "position": p, "pass": ok, "excluded": excluded, "checks": checks, **rec}


def _verdict(rows: list[dict], glob: list[dict]) -> dict:
    judged = [r for r in rows if not r["excluded"]]
    ok = all(c["pass"] for c in glob) and all(r["pass"] for r in judged) and bool(judged)
    return {"pass": ok, "rows": rows, "global_checks": glob, "judged_rows": len(judged), "failed_rows": [r["row"] for r in judged if not r["pass"]]}


# ------------------------------------------------------------------------------------------------ U9b
def judge_u9b(shape: Shape, inputs, ref: dict, out: dict, rel_tol: float) -> dict:
    rows = inputs.reference_extra["rows"]
    gcap = int(shape.params.get("Gcap", 8192))
    gc = gcap + 1
    q, ck, tail = out.get("out0"), out.get("mut__ck_pool"), out.get("mut__tail_pool")
    ck0, tail0 = inputs[10], inputs[9]
    glob = [judge.check("shapes", [None if t is None else list(t.shape) for t in (q, ck, tail)], [list(ref["out0"].shape), list(ck0.shape), list(tail0.shape)],
                        q is not None and ck is not None and tail is not None and q.shape == ref["out0"].shape and ck.shape == ck0.shape and tail.shape == tail0.shape)]
    if not glob[0]["pass"]:
        return _verdict([], glob)
    res = []
    for b, r in enumerate(rows):
        g0, r0, done = int(r["g0"]), int(r["r0"]), bool(r["done"])
        lo = b * gc
        c = _prefixed(judge.judge_numeric(q[b], ref["out0"][b], rel_tol), "q.")
        keep = judge.bit_identical(ck[lo:lo + g0], ck0[lo:lo + g0]) and judge.bit_identical(ck[lo + g0 + 1: lo + gcap], ck0[lo + g0 + 1: lo + gcap])
        c.append(judge.check("ck_region_rows_except_g0_unchanged", keep, True, keep, region=[lo, lo + gcap], g0_row=lo + g0))
        c += _prefixed(judge.judge_numeric(ck[lo + g0], ref["mut__ck_pool"][lo + g0], rel_tol), "ck_g0.")
        tb = tail[b * GRP:(b + 1) * GRP]
        if done:
            z = bool((tb.float() == 0).all())
            c.append(judge.check("tail_zero_after_group_completes", z, True, z))
        else:
            kept = judge.bit_identical(tb[:r0], tail0[b * GRP: b * GRP + r0])
            c.append(judge.check("tail_kept_rows_bit_identical", kept, True, kept, kept_rows=r0))
            c += _prefixed(judge.judge_numeric(tb[r0], ref["mut__tail_pool"][b * GRP + r0], rel_tol), "tail_new_key.")
            z = bool((tb[r0 + 1:].float() == 0).all())
            c.append(judge.check("tail_rest_zero", z, True, z))
        res.append(_row(b, int(r["p"]), c, group_completes=done))
    trash = {b: bool((ck[b * gc + gcap].float() == 0).all()) for b in range(len(rows))}
    glob.append(judge.check("trash_rows_record_only", trash, "record", True))
    return _verdict(res, glob)


# ------------------------------------------------------------------------------------------------ U10b
def own_sel_layout(sel_row: torch.Tensor, complete: int, qc: int, k: int, a: int) -> torch.Tensor:
    """Row-local kv layout implied by the kernel's own sel_groups (explicit loop): entry 4i+q = 4g+q+1 for the i-th valid group g, entries 4K+j (j < 3) = the tail
    slots 4*complete + j + 1 below qc, 0 elsewhere."""
    e = torch.zeros(a, dtype=torch.int64)
    for i, g in enumerate(sel_row.tolist()):
        if g >= 0:
            for q in range(GRP):
                e[GRP * i + q] = GRP * g + q + 1
    for j in range(3):
        t = GRP * complete + j
        if t < qc:
            e[GRP * k + j] = t + 1
    return e


def judge_u10b(shape: Shape, inputs, ref: dict, out: dict, delta: float) -> dict:
    rows = inputs.reference_extra["rows"]
    k, a = int(shape.params.get("K", 512)), int(shape.params.get("A", 2056))
    B = len(rows)
    outs = [out.get(f"out{i}") for i in range(4)]
    want = [(B, a), (B, a), (B, k), (B,)]
    ok_shape = all(t is not None and t.numel() == math.prod(w) for t, w in zip(outs, want))
    glob = [judge.check("shapes", [None if t is None else list(t.shape) for t in outs], [list(w) for w in want], ok_shape)]
    if not ok_shape:
        return _verdict([], glob)
    kv, valid, sel, nval = (t.reshape(w).to(torch.int64) for t, w in zip(outs, want))
    refs = [ref[f"out{i}"].reshape(w).to(torch.int64) for i, w in enumerate(want)]
    res = []
    for b, r in enumerate(rows):
        p, comp = int(r["p"]), int(r["complete"])
        base = b * REGION
        kvb, vb = kv[b], valid[b]
        live, dead = kvb[vb == 1], kvb[vb == 0]
        n_tail = (p + 1) - GRP * comp
        c = [judge.check("kv_valid_is_0_1", int(((vb != 0) & (vb != 1)).sum()), 0, bool(((vb == 0) | (vb == 1)).all())),
             judge.check("dummy_is_own_region_base", int((dead != base).sum()), 0, bool((dead == base).all()), base=base),
             judge.check("live_inside_own_region_causal", int(((live <= base) | (live > base + p + 1)).sum()), 0, bool(((live > base) & (live <= base + p + 1)).all())),
             judge.check("kv_valid_before_slot_base", int((vb != ((kvb - base) > 0).to(torch.int64)).sum()), 0, bool(torch.equal(vb, ((kvb - base) > 0).to(torch.int64)))),
             judge.check("n_valid_is_sum", int(nval[b]), int(vb.sum()), int(nval[b]) == int(vb.sum())),
             judge.check("n_valid_count", int(nval[b]), GRP * min(comp, k) + n_tail, int(nval[b]) == GRP * min(comp, k) + n_tail),
             judge.check("kv_matches_own_sel_layout", None, None, bool(torch.equal(kvb - base, own_sel_layout(sel[b], comp, p + 1, k, a))))]
        dense = comp <= k
        rec = {"regime": "dense" if dense else "sparse"}
        if dense:
            ex = {f"out{i}": bool(torch.equal(t[b], rr[b])) for i, (t, rr) in enumerate(zip((kv, valid, sel, nval), refs))}
            c.append(judge.check("dense_exact_vs_reference", ex, True, all(ex.values())))
        else:
            band = judge.judge_indexer(r["scores"], sel[b:b + 1], GRP, k, delta, query_offset=p)
            c += _prefixed(band, "band.")
            rec["band_record"] = band["record"]
        res.append(_row(b, p, c, **rec))
    return _verdict(res, glob)


# ------------------------------------------------------------------------------------------------ batch_units
def _positions(shape: Shape, inputs) -> list[int]:
    """Row positions: make_inputs' reference_extra['rows'] (golden MoE rows are chosen above the router band, batch_units.gap_rows), else the shape's rows."""
    ex = getattr(inputs, "reference_extra", None) or {}
    return [int(p) for p in ex.get("rows", shape.params["rows"])]


def judge_generic(shape: Shape, inputs, ref: dict, out: dict, rule: dict, thr: dict) -> dict:
    rows = _positions(shape, inputs)
    B, mode = len(rows), rule["mode"]
    if mode == "numeric" and "rel_l2" not in thr:
        raise judge.JudgeInputError(f"no rel_l2 threshold for shape {shape.name}: {thr}")
    if mode == "margin" and "margin_m" not in thr:
        raise judge.JudgeInputError(f"no margin_m threshold for shape {shape.name}: {thr}")
    checks: list[list[dict]] = [[] for _ in range(B)]
    recs: list[dict] = [{} for _ in range(B)]
    glob: list[dict] = []
    for key, gold in ref.items():
        if key in rule["pools"]:
            continue
        npu = out.get(key)
        if npu is not None and npu.shape != gold.shape and npu.dim() > 0 and npu.shape[0] == B and npu.numel() == gold.numel():
            npu = npu.reshape(gold.shape)  # host form with split chip axes (e.g. [B, 2, 2048]) -> the reference form; the row axis stays dim 0
            recs[0].setdefault("reshaped_keys", []).append(key)
        ok = npu is not None and npu.shape == gold.shape and gold.shape[0] == B
        glob.append(judge.check(f"{key}.shape", None if npu is None else list(npu.shape), list(gold.shape), ok))
        if not ok:
            continue
        for b in range(B):
            n, g = npu[b], gold[b]
            if mode == "exact":
                checks[b] += _prefixed(judge.judge_exact(n, g), f"{key}.")
            elif mode == "margin":
                top = g.float().reshape(1, -1).topk(2, dim=-1)
                checks[b] += _prefixed(judge.judge_margin(top.values, top.indices, n.float().reshape(1, -1).argmax(-1), thr["margin_m"]), f"{key}.")
                recs[b][f"{key}.rel_l2_record"] = judge.tensor_metrics(n, g)["rel_l2"]
            else:
                checks[b] += _prefixed(judge.judge_numeric(n, g, thr["rel_l2"], thr.get("rel_max_loose")), f"{key}.")
    for key, (slots, how) in rule["pools"].items():
        npu, gold = out.get(key), ref[key]
        ok = npu is not None and npu.shape == gold.shape and npu.dtype == gold.dtype
        glob.append(judge.check(f"{key}.shape", None if npu is None else [list(npu.shape), str(npu.dtype)], [list(gold.shape), str(gold.dtype)], ok))
        if not ok:
            continue
        glob.append(judge.check(f"{key}.own_slots_distinct", slots, "distinct", len(set(slots)) == len(slots)))
        glob += _prefixed(judge.judge_slots_preserved(gold, npu, 0, None, except_slots=list(slots)), f"{key}.foreign_")
        for b, s in enumerate(slots):
            res = judge.judge_exact(npu[s], gold[s]) if how == "exact" else judge.judge_numeric(npu[s], gold[s], thr["rel_l2"], thr.get("rel_max_loose"))
            checks[b] += _prefixed(res, f"{key}[{s}].")
    excl = set(rule.get("excluded_rows", []))
    res_rows = [_row(b, rows[b], checks[b], b in excl, **recs[b]) for b in range(B)]
    v = _verdict(res_rows, glob)
    if "router_gap" in rule:
        v["router_gap"] = rule["router_gap"]
    return v


# ------------------------------------------------------------------------------------------------ batch_groups
def judge_parts(shape: Shape, inputs, ref: dict, out: dict, rule: dict, tol: dict, layer_type: str | None) -> dict:
    """Group verdict: every part judged on its own outputs (judge_generic with the part's thresholds, or judge_u9b on a view of the U9b arguments / outputs), the
    checks of row b of every part merged into row b (prefixed with the part name); rule excluded_rows are recorded, not judged."""
    rows = _positions(shape, inputs)
    B = len(rows)
    row_checks: list[list[dict]] = [[] for _ in range(B)]
    glob: list[dict] = []
    for part in rule["parts"]:
        name = part["name"]
        if "u9b" in part:
            m = part["u9b"]
            view = KernelInputs((None,) * 9 + (inputs[part["tail_arg"]], inputs[part["ck_arg"]]), reference_extra={"rows": part["rows"]})
            v = judge_u9b(shape, view, {k: ref[g] for k, g in m.items()}, {k: out.get(g) for k, g in m.items()},
                          float(tol["p4_layer"]["indexed_attention"]["block_out.rel_l2"]))
        else:
            keys = list(part["keys"]) + list(part["pools"])
            v = judge_generic(shape, inputs, {k: ref[k] for k in keys}, {k: out[k] for k in keys if k in out},
                              {"mode": "numeric", "pools": part["pools"], "excluded_rows": []}, thresholds(tol, part["tol_keys"], layer_type))
        glob += _prefixed({"checks": v["global_checks"]}, f"{name}.")
        for r in v["rows"]:
            row_checks[r["row"]] += _prefixed(r, f"{name}.")
    excl = set(rule.get("excluded_rows", []))
    v = _verdict([_row(b, rows[b], row_checks[b], b in excl) for b in range(B)], glob)
    if "router_gap" in rule:
        v["router_gap"] = rule["router_gap"]
    return v


def _sha_rows(t: torch.Tensor, lo: int, hi: int) -> str:
    return hashlib.sha256(t[lo:hi].contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def judge_migration(shape: Shape, inputs, ref: dict, out: dict, rule: dict) -> dict:
    """DEC-090 R-B6 for one migration call into region b: per pool, region b bytes == staging rows, sha256 of every other region unchanged, rows outside every
    region bit-identical to the input, whole pool bit-identical to the reference; out0 == first destination row."""
    b = int(rule["b"])
    glob, checks, rec = [], [], {"region_sha": {}}
    for key, (si, pi, (slo, shi), regions) in rule["pools"].items():
        npu, before, stage = out.get(key), inputs[pi], inputs[si]
        ok = npu is not None and npu.shape == before.shape and npu.dtype == before.dtype
        glob.append(judge.check(f"{key}.shape", None if npu is None else [list(npu.shape), str(npu.dtype)], [list(before.shape), str(before.dtype)], ok))
        if not ok:
            continue
        lo, hi = regions[b]
        same = judge.bit_identical(npu[lo:hi], stage[slo:shi])
        checks.append(judge.check(f"{key}.region_b_equals_staging", same, True, same, region=[lo, hi], staging_rows=[slo, shi]))
        others = {}
        for bb, (l2, h2) in enumerate(regions):
            if bb != b:
                s0, s1 = _sha_rows(before, l2, h2), _sha_rows(npu, l2, h2)
                others[bb] = {"before": s0, "after": s1}
                checks.append(judge.check(f"{key}.region{bb}_sha_unchanged", s1, s0, s1 == s0))
        mask = torch.ones(before.shape[0], dtype=torch.bool)
        for l2, h2 in regions:
            mask[l2:h2] = False
        outside = mask.nonzero().reshape(-1).tolist()
        if outside:
            checks += _prefixed(judge.judge_slots_preserved(before, npu, 0, outside), f"{key}.outside_regions_")
        checks += _prefixed(judge.judge_exact(npu, ref[key]), f"{key}.vs_reference_")
        rec["region_sha"][key] = {"region_b": _sha_rows(npu, lo, hi), "staging": _sha_rows(stage, slo, shi), "other_regions": others, "outside_rows": len(outside)}
    first = out.get("out0")
    exp = int(rule["first_dst"])
    okf = first is not None and first.numel() == 1 and int(first.reshape(-1)[0]) == exp
    checks.append(judge.check("out0_first_destination_row", None if first is None else first.reshape(-1).tolist()[:4], exp, okf))
    return _verdict([_row(b, b, checks, **rec)], glob)


def judge_rows(module_name: str, mod, unit: str, shape: Shape, inputs, ref: dict, out: dict, tol: dict, layer_type: str | None) -> dict:
    """Row verdict of one call of `unit` (module `module_name`, loaded module `mod`) from its inputs, reference and output dicts (runner keys)."""
    if module_name == "indexer_batch" and unit == "U9b":
        return judge_u9b(shape, inputs, ref, out, float(tol["p4_layer"]["indexed_attention"]["block_out.rel_l2"]))
    if module_name == "indexer_batch" and unit == "U10b":
        return judge_u10b(shape, inputs, ref, out, float(tol["p3_op"]["indexer"]["delta_layer"]))
    if module_name == "batch_units":
        return judge_generic(shape, inputs, ref, out, mod.row_rule(unit, shape, inputs), thresholds(tol, mod.UNITS[unit].tol_keys, layer_type))
    if module_name == "batch_groups":
        rule = mod.row_rule(unit, shape, inputs)
        if rule["kind"] == "migration":
            return judge_migration(shape, inputs, ref, out, rule)
        return judge_parts(shape, inputs, ref, out, rule, tol, layer_type)
    raise judge.JudgeInputError(f"no row rules for module {module_name!r} unit {unit!r}")


# ------------------------------------------------------------------------------------------------ run dirs
def _load_module_from_path(name: str, path: str):
    import importlib.util

    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


def judge_run(run_dir: str, RU, threads: int) -> dict:
    t0 = time.time()
    with open(os.path.join(run_dir, "npu_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    run = meta["run"]
    args = run.get("args") or {}
    item = {"run_dir": os.path.abspath(run_dir), "unit": run.get("unit"), "shape": run.get("shape"), "module": run.get("module"), "run_status": meta.get("run_status"),
            "runner_check_pass": (run.get("runner_check") or {}).get("pass"), "input_source": "golden" if args.get("golden") else "synthetic"}
    glob = [judge.check("run_status", meta.get("run_status"), "OK|CHECK_FAILED", meta.get("run_status") in ("OK", "CHECK_FAILED"))]
    if not glob[0]["pass"]:
        item.update({"pass": False, "global_checks": glob})
        return item
    glob += judge.judge_compile_fail((run.get("compile_fail") or {}).get("total"))["checks"]
    cold = torch.load(os.path.join(run_dir, "cold.pt"), weights_only=True)
    hot = torch.load(os.path.join(run_dir, "hot.pt"), weights_only=True)
    glob += judge.judge_cold_hot(cold, hot)["checks"]
    glob += judge.judge_finite({k: v for k, v in cold.items() if v.is_floating_point()})["checks"]
    del hot

    code_root = args["code_root"]
    kdir = os.path.join(code_root, "kernels")
    RU.import_from_path("spec", os.path.join(kdir, "spec.py"))  # SetupError if this judge's `spec` comes from another file
    mod = RU.import_from_path(f"t103_kernel_{args['module']}", os.path.join(kdir, f"{args['module']}.py"))
    spec = mod.UNITS[args["unit"]]
    shape = {s.name: s for s in spec.shapes}[args["shape"]]
    tol, tol_sha = judge.load_tol(args["tol"])
    layer_state = golden = None
    if args.get("layer") is not None:
        layer_state, _ = RU.load_layer_state(args["sdk_layout"], args["layer"], [p for p in (args.get("state_prefix") or "").split(",") if p], not args.get("no_verify_sha"))
    if args.get("golden"):
        golden, _ = RU.load_golden(args["golden_manifest"], tol["basis"]["golden_manifest_sha256"], args["golden_kind"], args["input_set"], args["layer"])
    torch.manual_seed(int(args.get("seed", 0)))
    torch.set_num_threads(threads)
    inputs = spec.make_inputs(shape, layer_state, golden)
    layer_state = golden = None
    recorded = next((s for s in run["stages"] if s.get("stage") == "inputs"), {}).get("inputs", [])
    diff = []
    for m in recorded:
        t = inputs[m["i"]] if m["i"] < len(inputs) else None
        if isinstance(t, torch.Tensor) and m.get("sha256") not in (None, "skipped_gt_1GiB") and RU.tensor_sha256(t) != m["sha256"]:
            diff.append(m["i"])
    glob.append(judge.check("inputs_rebuilt_sha_equal", diff, [], bool(recorded) and len(recorded) == len(inputs) and not diff, compared=len(recorded)))
    ref = RU.flatten_outputs(spec.reference(shape, inputs))
    v = judge_rows(args["module"], mod, args["unit"], shape, inputs, ref, cold, tol, args.get("layer_type"))
    v["global_checks"] = glob + v["global_checks"]
    v["pass"] = v["pass"] and all(c["pass"] for c in glob)
    item.update(v, tol_sha256=tol_sha, layer_type=args.get("layer_type"), seconds=round(time.time() - t0, 1))
    return item


def write_atomic(path: str, doc: dict) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runner", default=RUNNER_DEFAULT, help="runner/run_unit.py whose loaders rebuild the inputs (same file as the run)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"refusing to overwrite {a.out}", file=sys.stderr)
        return 2
    os.environ.setdefault("FURIOSA_TORCH_PROFILE", "warn")
    RU = _load_module_from_path("t107_judge_run_unit", a.runner)
    with open(__file__, "rb") as f:
        me = hashlib.sha256(f.read()).hexdigest()
    doc = {"stage": "judge_g2_batch", "judge_file": os.path.abspath(__file__), "judge_sha256": me, "runner": os.path.abspath(a.runner), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "items": []}
    rc = 0
    for d in a.run_dir:
        try:
            item = judge_run(d, RU, a.threads)
        except (judge.JudgeInputError, RU.SetupError, KeyError, FileNotFoundError) as e:
            item, rc = {"run_dir": os.path.abspath(d), "pass": False, "input_error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}, 2
        doc["items"].append(item)
        doc["summary"] = {"runs": len(doc["items"]), "passed": sum(bool(i.get("pass")) for i in doc["items"]),
                          "failed": [i["run_dir"] for i in doc["items"] if not i.get("pass")], "all_pass": all(bool(i.get("pass")) for i in doc["items"])}
        write_atomic(a.out, doc)
        print(json.dumps({"run_dir": item["run_dir"], "pass": item.get("pass"), "failed_rows": item.get("failed_rows"),
                          "failed_global": [c["name"] for c in item.get("global_checks", []) if not c["pass"]], "input_error": item.get("input_error")}), flush=True)
    if rc == 0 and not doc["summary"]["all_pass"]:
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
