#!/usr/bin/env python3
# Run (CPU, stdlib only, < 10 s; inputs = byte copies of the server files below, read-only):
#   python3 serving/qwen4_port/bench/s2_predict.py --summary <p1r_summary.json> --bench <p1r_b10_bA/bench.jsonl> --out handoff/serving/task108/PRED_v1.json
"""TASK-108 DEC-092 Selected Approach 1 / 6 / 7: S2 prediction file by dry simulation (design draft sections 2 and 6).

The real s2_scheduler.S2Scheduler (S1 policy and S2 / S2-A policies) drives the real batch_engine_a.BatchEngineA over a FakeBackend whose kernels advance a
VIRTUAL clock by measured durations (no sleep; batch_engine_a's `time` and the scheduler's clock / sleep are the virtual clock), so admission slices,
batched steps and per-row picks cost what TASK-107 measured. Parameters are read from the TASK-107 files at run time (sources in the output):
  p1r_b10_bA/bench.jsonl (batchA S1, slots 4, cells A@4 = 1K and B@4 = 4K, L_out 128): per measured request ttft_parts_ns (reset_U22, prefill, migration,
    first_pick), prefill_phases.prefill_chunks[].seconds (chunk classes P1024 chunk 0, P2048 chunk 0 dense, P2048 chunk 1 sparse), steps.wall_ns /
    pick_ns (cumulative from the step end in slot order) / step ids;
  p1r_summary.json: mu = cells[on14|A|C4|S1_fixed_cohort/slotsA4|...].throughput.req_s.median (open-loop lambda = 0.5 mu, 0.8 mu) and the S1 measured
    values of the in-sample check.
Cells: A@4, B@4 closed loop L_out 128 (C 4 clients, N_req 20 + one warm-up cohort, DEC-089 section 3); A@4v, B@4v the same with max_tokens drawn from
U[16, 240] (random.Random(VAR_SEED), list sha in the file); open loop A lambda = 0.5 mu / 0.8 mu (N 40, Poisson random.Random(seed)), L_out 128.
Arms: S1 (fixed cohort), S2-A (k 0, whole admission, no eager reset), S2 k in {1, 2, 4} (pieces, eager reset).
Metrics (DEC-089 section 1 / 2 definitions; quantile = bench_stats.quantile): TTFT P50 / P95, TPOT P50 and TPOT_x1 P50, E2E P50, ITL max, output tok/s =
sum N / W (W = first measured arrival .. last token), interleaved_decode mean. k rule (DEC-092 section 1): among k in {1, 2, 4} with the 4K cell (B@4)
output tok/s >= 0.99 x the S1 arm's, the k with the lowest B@4 TTFT P50 (ties: smaller k).
Deterministic: virtual time only, sorted JSON, values rounded; the same command writes the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(os.path.dirname(HERE), "engine")
sys.path.insert(0, ENGINE)
sys.path.insert(0, HERE)
import batch_engine_a as BA  # noqa: E402
import bench_stats as bs  # noqa: E402
import engine as eng  # noqa: E402  (no torch at module level; state.py by path)
import s2_scheduler as SS  # noqa: E402

S = eng.S
SRC_SUMMARY = "/root/ksh/handoff/serving/task107/out/serve_bench/p1r_summary.json"
SRC_BENCH = "/root/ksh/handoff/serving/task107/out/serve_bench/p1r_b10_bA/bench.jsonl"
C, N_REQ, L_OUT, SLOTS = 4, 20, 128, 4
VAR_SEED, VAR_LO, VAR_HI = 108, 16, 240
OPEN_N, OPEN_SEED = 40, 1081
KS = (1, 2, 4)
LEN = {"A": 1024, "B": 4096}
MEASURED_S1 = {"A": {"ttft_p50_ms": 964.0, "tok_s": 106.95, "tpot_x1_p50_ms": 25.70}, "B": {"ttft_p50_ms": 4196.0, "tok_s": 51.74, "tpot_x1_p50_ms": 25.12}}


def sha_file(p: str) -> str:
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def r4(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    return x


# ---------------------------------------------------------------------------------------------------- parameters from the TASK-107 records
def extract(summary_path: str, bench_path: str) -> dict:
    with open(bench_path, encoding="utf-8") as f:
        recs = [json.loads(ln) for ln in f if ln.strip()]
    hdr = recs[0]
    cells = {c["cell_id"]: c["entry"] for c in hdr["cells"]}
    med = statistics.median
    out = {"policy": hdr["schedule"]["policy"], "slots": hdr["schedule"].get("slots"), "cells": {}}
    for cid, entry in cells.items():
        rs = [r for r in recs if r["kind"] == "request" and r["cell_id"] == cid and not r["warmup"] and r["failure"] is None]
        part = lambda k: med([r["ttft_parts_ns"][k] / 1e6 for r in rs])  # noqa: E731
        chunks = {}
        for r in rs:
            for c in r["prefill_phases"]["prefill_chunks"]:
                chunks.setdefault((c["chunk"], c["P"]), []).append(c["seconds"] * 1e3)
        ch_med = {k: med(v) for k, v in chunks.items()}
        prefill = part("prefill")
        host = (prefill - sum(ch_med.values())) / len(ch_med)
        # steps: s1 (step end) = t_tok - pick_ns; cumulative pick_ns in slot order -> per-row pick; host loop time o = s1_{k+1} - s1_k - wall_{k+1} - last pick_k
        by_step = {}
        for r in rs:
            st = r["steps"]
            for i, sid in enumerate(st["step"]):
                by_step.setdefault(sid, []).append((r["slot"], st["pick_ns"][i] / 1e6, st["wall_ns"][i] / 1e6, (r["t_tok_ns"][i + 1] - st["pick_ns"][i]) / 1e6,
                                                    st["active_rows"][i]))
        picks, walls, o_list, actives = [], [], [], set()
        sids = sorted(by_step)
        for sid in sids:
            rows = sorted(by_step[sid])
            prev = 0.0
            for _slot, cum, _w, _s1, _a in rows:
                picks.append(cum - prev)
                prev = cum
            walls.append(rows[0][2])
            actives.add(rows[0][4])
        for a, b in zip(sids, sids[1:]):
            ra, rb = by_step[a], by_step[b]
            if b == a + 1 and len(ra) == len(rb) == SLOTS:  # consecutive steps of one full cohort
                o_list.append(rb[0][3] - ra[0][3] - rb[0][2] - max(x[1] for x in ra))
        mig = [r["ttft_parts_ns"]["migration"] / 1e6 for r in rs]
        out["cells"][entry] = {
            "cell_id": cid, "n_requests": len(rs), "prompt_len": rs[0]["prompt_len"],
            "reset_ms": part("reset_U22"), "prefill_ms": prefill, "first_pick_ms": part("first_pick"),
            "migration_ms": med(mig), "migration_ms_min": min(mig), "migration_ms_max": max(mig),
            "chunk_phase_ms": {f"chunk{k[0]}_P{k[1]}": v for k, v in sorted(ch_med.items())}, "chunk_host_ms": host,
            "step_wall_ms": med(walls), "step_active_rows_seen": sorted(actives), "pick_row_ms": med(picks), "step_host_ms": med(o_list), "n_steps": len(walls)}
    with open(summary_path, encoding="utf-8") as f:
        summ = json.load(f)
    s1 = {}
    for key, c in summ["cells"].items():
        if "|S1_fixed_cohort/slotsA4|" in key and c.get("status") == "ok":
            s1[c["entry"]] = {"key": key, "req_s_median": c["throughput"]["req_s"]["median"], "ttft_p50_ms": c["latency"]["ttft"]["p50"]["median"],
                              "tpot_x1_p50_ms": c["latency"]["tpot_x1"]["p50"]["median"], "tok_s": c["throughput"]["output_tok_s"]["median"]}
    out["summary_s1"] = s1
    out["mu_1k_req_s"] = s1["A"]["req_s_median"]
    return out


# ---------------------------------------------------------------------------------------------------- virtual clock + timed fake device
class VirtualTime:
    def __init__(self):
        self.t = 0

    def perf_counter_ns(self) -> int:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += int(round(s * 1e9))

    def ms(self, x: float) -> None:
        self.t += int(round(x * 1e6))


class TimedFake(BA.FakeBackend):
    """FakeBackend whose kernels cost the measured durations on the virtual clock (its own sleep amounts are the virtual 2 ms reset / 1 ms migration,
    compensated; prefill / decode sleep rates are 0)."""

    def __init__(self, vt: VirtualTime, cp: dict, step_cell: str, params: dict):
        super().__init__(BA.POOL_SPLIT[SLOTS], S, decode_ms=0.0, prefill_us_per_tok=0.0, row_us=0.0)
        self.vt, self.cp, self.p = vt, cp, params
        self.step_ms = params["cells"][step_cell]["step_wall_ms"] + params["cells"][step_cell]["step_host_ms"]

    def reset_staging(self):
        self.vt.ms(self.cp["reset_ms"] - 2.0)
        super().reset_staging()

    def prefill_chunk(self, ids, ci, ch, row_cb=None):
        self.vt.ms(chunk_ms(self.p, ch))
        return super().prefill_chunk(ids, ci, ch, row_cb)

    def migrate(self, pi, b, check=False):
        self.vt.ms(self.cp["migration_ms"] - 1.0)
        return super().migrate(pi, b, check)

    def step(self, pi, toks, poss, active, reqs):
        self.vt.ms(self.step_ms)
        return super().step(pi, toks, poss, active, reqs)


def chunk_ms(p: dict, ch) -> float:
    """Measured phase time of the chunk class + host time per chunk of the cell that measured it."""
    if ch.P == 1024 and ch.p0 == 0:
        c = p["cells"]["A"]
        return c["chunk_phase_ms"]["chunk0_P1024"] + c["chunk_host_ms"]
    if ch.P == 2048:
        c = p["cells"]["B"]
        return c["chunk_phase_ms"]["chunk0_P2048" if ch.p0 == 0 else "chunk1_P2048"] + c["chunk_host_ms"]
    raise KeyError(f"chunk class P{ch.P} p0={ch.p0}: not measured in TASK-107 (no cell of this prediction uses it)")


# ---------------------------------------------------------------------------------------------------- one simulated run
ARMS = {"S1": SS.S1, "S2A_k0": SS.Policy("S2", 0, False, False), **{f"S2_k{k}": SS.Policy("S2", k, True, True) for k in KS}}


def ids_of(n: int, seed: int) -> list[int]:
    return [(seed * 7919 + i * 104729) % 200000 + 1000 for i in range(n)]


def simulate(arm: str, cell: dict, params: dict) -> dict:
    vt = VirtualTime()
    saved = BA.time
    BA.time = vt  # batch_engine_a.ns() / sleeps -> the virtual clock
    try:
        cls = cell["class"]
        cp = params["cells"][cls]
        bea = BA.BatchEngineA(None, SLOTS, backend=TimedFake(vt, cp, cls, params))
        state = {"arrivals": 0}

        def picker():
            first = [True]

            def pk(lg):
                vt.ms(cp["first_pick_ms"] if first[0] else cp["pick_row_ms"])
                first[0] = False
                return int(lg)
            return pk

        prompts = [ids_of(LEN[cls], 11 + i) for i in range(8)]
        lens = cell.get("max_tokens")

        def submit(rid, t_arr, mt, meta):
            sch.submit(SS.Request(rid, prompts[state["arrivals"] % len(prompts)], t_arr, mt, meta=meta, picker=picker()))
            state["arrivals"] += 1

        def on_done(req):
            m = req.meta
            if cell["loop"] == "closed" and not m["warmup"] and m["k"] + 1 < N_REQ // C:
                i = state["arrivals"] - C  # measured arrival index (warm-up excluded)
                submit(f"r{i}", vt.t, lens[i] if lens else L_OUT, {"warmup": False, "client": m["client"], "k": m["k"] + 1})

        sch = SS.S2Scheduler(bea, ARMS[arm], on_done=on_done, clock=vt.perf_counter_ns, sleep=vt.sleep, timeout_s=1e9)
        if cell["loop"] == "closed":
            for j in range(C):  # one warm-up cohort (run_cell_batch / run_cell_s2)
                submit(f"w{j}", vt.t, L_OUT, {"warmup": True, "client": -1, "k": 0})
            sch.run()
            for c in range(C):
                submit(f"r{state['arrivals'] - C}", vt.t, lens[state["arrivals"] - C] if lens else L_OUT, {"warmup": False, "client": c, "k": 0})
            sch.run()
        else:
            t0 = vt.t
            for i, t in enumerate(cell["arrivals_s"]):
                submit(f"r{i}", t0 + int(round(t * 1e9)), L_OUT, {"warmup": False, "client": -1, "k": 0})
            sch.run()
        done = [r for r in sch.done if not r.meta["warmup"]]
        assert all(r.failure is None for r in done), [r.failure for r in done if r.failure]
        return metrics(done)
    finally:
        BA.time = saved


def metrics(done) -> dict:
    q = bs.quantile
    ttft = [(r.t_tok[0] - r.t_arr) / 1e6 for r in done]
    tpot = [(r.t_tok[-1] - r.t_tok[0]) / (len(r.t_tok) - 1) / 1e6 for r in done if len(r.t_tok) >= 2]
    tpx1 = [(r.t_tok[-1] - r.t_tok[1]) / (len(r.t_tok) - 2) / 1e6 for r in done if len(r.t_tok) >= 3]
    e2e = [(r.t_tok[-1] - r.t_arr) / 1e6 for r in done]
    itl = [(b - a) / 1e6 for r in done for a, b in zip(r.t_tok, r.t_tok[1:])]
    W = (max(r.t_tok[-1] for r in done) - min(r.t_arr for r in done)) / 1e9
    ntok = sum(len(r.t_tok) for r in done)
    return {"n": len(done), "ttft_p50_ms": q(ttft, 0.5), "ttft_p95_ms": q(ttft, 0.95), "tpot_p50_ms": q(tpot, 0.5), "tpot_x1_p50_ms": q(tpx1, 0.5),
            "e2e_p50_ms": q(e2e, 0.5), "itl_max_ms": max(itl), "output_tok_s": ntok / W, "window_s": W, "output_tokens": ntok,
            "interleaved_decode_mean": statistics.fmean(r.interleaved_decode for r in done)}


# ---------------------------------------------------------------------------------------------------- cells, k rule, file
def build_cells(params: dict) -> dict:
    rv = random.Random(VAR_SEED)
    var = [rv.randint(VAR_LO, VAR_HI) for _ in range(N_REQ)]
    mu = params["mu_1k_req_s"]
    cells = {"A@4": {"class": "A", "loop": "closed"}, "B@4": {"class": "B", "loop": "closed"},
             "A@4v": {"class": "A", "loop": "closed", "max_tokens": var}, "B@4v": {"class": "B", "loop": "closed", "max_tokens": var}}
    for name, f, seed in (("A_open_0.5mu", 0.5, OPEN_SEED), ("A_open_0.8mu", 0.8, OPEN_SEED + 1)):
        lam, rng, t, arr = f * mu, random.Random(seed), 0.0, []
        for _ in range(OPEN_N):
            t += rng.expovariate(lam)
            arr.append(round(t, 6))
        cells[name] = {"class": "A", "loop": "open", "lambda_req_s": lam, "lambda_over_mu": f, "seed": seed, "arrivals_s": arr}
    return cells


def choose_k(table: dict) -> dict:
    base = table["S1"]["B@4"]["output_tok_s"]
    rows = []
    for k in KS:
        m = table[f"S2_k{k}"]["B@4"]
        loss = 1 - m["output_tok_s"] / base
        rows.append({"k": k, "B@4_output_tok_s": m["output_tok_s"], "S1_B@4_output_tok_s": base, "throughput_loss": loss, "loss_ok": loss <= 0.01,
                     "B@4_ttft_p50_ms": m["ttft_p50_ms"]})
    ok = [r for r in rows if r["loss_ok"]]
    pick = min(ok, key=lambda r: (r["B@4_ttft_p50_ms"], r["k"]))["k"] if ok else None
    return {"rule": "DEC-092 section 1: among k in {1,2,4} with B@4 (4K) predicted output tok/s loss <= 1 % vs S1, the lowest B@4 TTFT P50 (ties: smaller k)",
            "table": rows, "k": pick, "note": None if ok else "no k meets the 1 % loss bound: k not fixed by the rule"}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--v2":
        return main_v2(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", required=True, help=f"byte copy of {SRC_SUMMARY}")
    ap.add_argument("--bench", required=True, help=f"byte copy of {SRC_BENCH}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    params = extract(a.summary, a.bench)
    cells = build_cells(params)
    table = {arm: {name: simulate(arm, c, params) for name, c in cells.items()} for arm in ARMS}
    kdec = choose_k(table)
    check = {}
    for cls, cell in (("A", "A@4"), ("B", "B@4")):
        p, m = table["S1"][cell], MEASURED_S1[cls]
        check[cell] = {k: {"predicted": p[pk], "measured": m[k], "rel_error": p[pk] / m[k] - 1}
                       for k, pk in (("ttft_p50_ms", "ttft_p50_ms"), ("tok_s", "output_tok_s"), ("tpot_x1_p50_ms", "tpot_x1_p50_ms"))}
    pc = params["cells"]
    ptab = {
        "reset_U22_ms": {c: pc[c]["reset_ms"] for c in "AB"},
        "prefill_chunk_phase_ms": {"P1024_chunk0_dense(A)": pc["A"]["chunk_phase_ms"]["chunk0_P1024"], "P2048_chunk0_dense(B)": pc["B"]["chunk_phase_ms"]["chunk0_P2048"],
                                   "P2048_chunk1_sparse(B)": pc["B"]["chunk_phase_ms"]["chunk1_P2048"], "P256": "not measured (no cell uses it)"},
        "prefill_host_per_chunk_ms": {c: pc[c]["chunk_host_ms"] for c in "AB"},
        "migration_ms": {c: {"median": pc[c]["migration_ms"], "min": pc[c]["migration_ms_min"], "max": pc[c]["migration_ms_max"]} for c in "AB"},
        "step_wall_ms(B=4)": {c: pc[c]["step_wall_ms"] for c in "AB"}, "step_host_ms": {c: pc[c]["step_host_ms"] for c in "AB"},
        "pick_row_ms": {c: pc[c]["pick_row_ms"] for c in "AB"}, "first_pick_ms": {c: pc[c]["first_pick_ms"] for c in "AB"},
        "mu_1k_req_s": params["mu_1k_req_s"]}
    src = {
        "bench": {"server_path": SRC_BENCH, "sha256": sha_file(a.bench), "policy": params["policy"], "slots": params["slots"],
                  "keys": "request.ttft_parts_ns.{reset_U22,prefill,migration,first_pick}; request.prefill_phases.prefill_chunks[].{chunk,P,seconds}; "
                          "request.steps.{step,wall_ns,pick_ns,active_rows}; request.t_tok_ns; request.slot (measured = warmup false, failure null)"},
        "summary": {"server_path": SRC_SUMMARY, "sha256": sha_file(a.summary),
                    "keys": "cells[<on14|A|C4|S1_fixed_cohort/slotsA4|...>].throughput.req_s.median (mu); latency.ttft.p50.median, latency.tpot_x1.p50.median, "
                            "throughput.output_tok_s.median (S1 measured, in-sample check)"},
        "per_cell": {c: {k: pc[c][k] for k in ("cell_id", "n_requests", "prompt_len", "n_steps", "step_active_rows_seen")} for c in "AB"}}
    assumptions = [
        "step time depends on the cell (dense 1K vs sparse 4K positions) and B only, not on the number of active rows: TASK-107 S1 steps all ran 4 active "
        "rows (step_active_rows_seen), so no per-active-row measurement exists; the B=4 pool computes every row (padding rows included) [unmeasured: PLE U14 "
        "per active row]",
        "prefill chunk time = median phase seconds of the chunk class + the cell's host time outside the phases split equally per chunk (prefill_ms - sum of "
        "chunk phases) / chunks; P2048 chunk 0 dense and chunk 1 sparse measured in B@4 (4096 = 2 chunks), P1024 chunk 0 in A@4; the same per-chunk costs "
        "when chunks are split by batched steps (S2) [unmeasured: cache / clock effects of interleaving]",
        "migration = median host time (no device sync) of the cell; reset = median U22 of the cell",
        "per-row host pick = median difference of S1's cumulative pick_ns (step end -> row pick) in slot order; first pick = median ttft_parts first_pick; "
        "S2 picks cost the same [S2 sampling not modelled: greedy]",
        "host loop time per batched step = median (s1_{k+1} - s1_k - wall_{k+1} - last pick_k) over consecutive full-cohort S1 steps, added to every "
        "batched step of every arm; the S2 scheduler's own host time per piece is not modelled",
        "closed loop: C 4, N_req 20 per cell after one warm-up cohort; variable length: max_tokens U[16, 240] (random.Random(108)), same list for A@4v / B@4v; "
        "open loop: A (1K) prompts, L_out 128, N 40 Poisson arrivals, lambda from mu = the 1K S1 measured req/s",
        "in-sample check: the S1 parameters come from one TASK-107 S1 process (p1r_b10_bA) of the same job whose pooled summary is the comparison; agreement "
        "is a consistency check of the accounting, not a validation (circular)",
    ]
    doc = {"format": "qwen4_s2_pred_v1", "task": "TASK-108", "decision": "DEC-092", "arms": {k: list(v) for k, v in ARMS.items()},
           "cells": {k: {kk: vv for kk, vv in v.items() if kk not in ("arrivals_s", "max_tokens")} | (
               {"max_tokens_sha256": sha_obj(v["max_tokens"]), "max_tokens_mean": statistics.fmean(v["max_tokens"])} if "max_tokens" in v else {}) | (
               {"arrivals_sha256": sha_obj(v["arrivals_s"]), "n": len(v["arrivals_s"])} if "arrivals_s" in v else {}) for k, v in cells.items()},
           "predictions": table, "k_decision": kdec, "s1_in_sample_check": {"note": "IN-SAMPLE (circular): parameters and comparison values come from the same TASK-107 job",
                                                                            "cells": check},
           "parameters": ptab, "sources": src, "assumptions": assumptions,
           "code_sha256": {f: sha_file(os.path.join(d, f)) for d, f in ((HERE, "s2_predict.py"), (ENGINE, "s2_scheduler.py"), (ENGINE, "batch_engine_a.py"))},
           "command": "python3 serving/qwen4_port/bench/s2_predict.py " + " ".join(sys.argv[1:] if argv is None else argv)}
    txt = json.dumps(r4(doc), sort_keys=True, indent=1, ensure_ascii=False) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(json.dumps({"out": a.out, "sha256": hashlib.sha256(txt.encode()).hexdigest(), "k": kdec["k"]}))
    return 0


# ==================================================================================================== PRED_v2 (TASK-109 DEC-094: S2 vs S2-T109 = L0 + L1 + L2 + L2b)
# python3 serving/qwen4_port/bench/s2_predict.py --v2 [--out handoff/serving/task109/PRED_v2.json] [--device-reset-ms 6] [--sensitivity 2,6,10]
# Inputs (local files, sha256 in the output): TASK-108 PRED_v1.json (TASK-107 per-row pick / first pick / host step time), TASK-109 itl_attrib_n4r.json
# (TASK-108 n4r S2 arm: slice medians reset / chunk classes / migrate, decode share of ITL per cell), t109_m0 / t109_m5 results (layer costs ->
# staging_split.load_costs). Requests: TASK-108 make_requests.py rules, seed 108: closed C 4 N_req 20 + one warm-up cohort, A@4v / B@4v max_tokens
# U[16, 240] from random.Random(108), A_open_0.8mu = serve_bench.gen_poisson('0.668,40,108', max tokens 128, A0..A7).
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
T109 = os.path.join(REPO, "handoff", "serving", "task109")
V2_SEED, V2_LAMBDA = 108, "0.668"  # make_requests.py SEED, LAMBDAS A_open_0p8mu (PREREG v1 section 2)
V2_CELLS = ("A@4", "B@4", "A@4v", "B@4v", "A_open_0.8mu")


def v2_requests() -> dict:
    import tempfile  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    import serve_bench as sb  # noqa: PLC0415 - stdlib-only at import; gen_poisson is the generator of the TASK-108 request files

    rng = random.Random(V2_SEED)
    var = [rng.randint(VAR_LO, VAR_HI) for _ in range(N_REQ)]  # make_requests.py: one list for A_4v and B_4v
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "A_open_0p8mu.jsonl")
        rc = sb.gen_poisson(SimpleNamespace(gen_poisson=f"{V2_LAMBDA},40,{V2_SEED}", gen_max_tokens="128", gen_entries=",".join(f"A{i}" for i in range(8)),
                                            requests=[p]))
        if rc:
            raise RuntimeError(f"gen_poisson rc {rc}")
        with open(p, encoding="utf-8") as f:
            lines = [json.loads(ln) for ln in f if ln.strip()]
    reqs = [r for r in lines if r.get("kind") == "request"]
    return {"A@4": {"class": "A", "loop": "closed"}, "B@4": {"class": "B", "loop": "closed"},
            "A@4v": {"class": "A", "loop": "closed", "max_tokens": var}, "B@4v": {"class": "B", "loop": "closed", "max_tokens": var},
            "A_open_0.8mu": {"class": "A", "loop": "open", "lambda_req_s": float(V2_LAMBDA), "seed": V2_SEED, "arrivals_s": [r["t_arr_s"] for r in reqs],
                             "open_max_tokens": [r["max_tokens"] for r in reqs]}}


def v2_params(a) -> dict:
    sys.path.insert(0, ENGINE)
    import staging_split as SP  # noqa: PLC0415

    with open(a.pred_v1, encoding="utf-8") as f:
        p1 = json.load(f)["parameters"]
    with open(a.attrib, encoding="utf-8") as f:
        att = json.load(f)
    with open(a.m0, encoding="utf-8") as f:
        empty_phase = json.load(f)["stages"]["M1"]["summary"]["empty_phase_ms"]["mean"]
    costs = SP.load_costs(a.m0, a.m5, S)
    sl = {k: v["median"] for k, v in att["slice_ms_S2"].items()}
    bench = {"P1024/dense": sl["chunk0_P1024"], "P2048/dense": sl["chunk0_P2048"], "P2048/sparse": sl["chunk1_P2048"]}
    unsplit = {k: c["pre"] + sum(c["layers"][:S.PLE_LAYER]) + c["ple_full"] + sum(c["layers"][S.PLE_LAYER + 1:]) + c["post"] for k, c in costs.items()}
    scale = {k: bench[k] / (unsplit[k] + empty_phase) for k in bench}  # measured cost table -> TASK-108 bench chunk medians (design v2 section B note)
    base_cost = SP.piece_cost_ms(costs, S)
    dec = {c: att["cells"][f"S2|{cell}"]["bins"]["<=P50"]["mean_contrib_ms"]["decode"] for c, cell in (("A", "A@4"), ("B", "B@4"))}
    return {"SP": SP, "piece_ms": lambda pc: base_cost(pc) * scale.get(SP.class_key(pc.ch), 1.0), "chunk_ms": bench, "reset_ms": sl["reset"],
            "migration_ms": sl["migrate"], "step_ms": {c: dec[c] + p1["step_host_ms"][c] for c in "AB"}, "pick_row_ms": p1["pick_row_ms"],
            "first_pick_ms": p1["first_pick_ms"], "scale": scale, "empty_phase_ms": empty_phase, "unsplit_ms": unsplit,
            "table": {"reset_host_ms(S2)": sl["reset"], "chunk_ms(S2)": bench, "migration_ms": sl["migrate"], "decode_step_ms": dec,
                      "step_host_ms": p1["step_host_ms"], "pick_row_ms": p1["pick_row_ms"], "first_pick_ms": p1["first_pick_ms"],
                      "t109_scale_to_bench": scale, "empty_phase_ms(L0 removes)": empty_phase, "split_plan_sha256": SP.plan_sha()}}


class TimedFakeV2(BA.FakeBackend):
    """S2 arm: host reset / whole chunks / migration at the TASK-108 bench medians. T109 arm: pieces at staging_split.piece_cost_ms scaled to the bench
    chunk medians (L0: no phase walk), device reset dr_ms attached to the migration (BatchEngineA.finish). Batched step = the cell's decode share."""

    def __init__(self, vt: VirtualTime, prm: dict, cls: str, t109: bool, dr_ms: float):
        super().__init__(BA.POOL_SPLIT[SLOTS], S, decode_ms=0.0, prefill_us_per_tok=0.0, row_us=0.0, piece_ms=prm["piece_ms"] if t109 else None,
                         device_reset_ms=dr_ms if t109 else None)
        self.vt, self.prm, self.cls = vt, prm, cls

    def reset_staging(self):
        if not self.device_reset:
            self.vt.ms(self.prm["reset_ms"] - 2.0)  # FakeBackend's host reset sleeps 2 ms on the virtual clock
        super().reset_staging()

    def prefill_chunk(self, ids, ci, ch, row_cb=None):
        self.vt.ms(self.prm["chunk_ms"][self.prm["SP"].class_key(ch)])
        return super().prefill_chunk(ids, ci, ch, row_cb)

    def migrate(self, pi, b, check=False):
        self.vt.ms(self.prm["migration_ms"] - 1.0)  # FakeBackend.migrate sleeps 1 ms
        return super().migrate(pi, b, check)

    def step(self, pi, toks, poss, active, reqs):
        self.vt.ms(self.prm["step_ms"][self.cls])
        return super().step(pi, toks, poss, active, reqs)


V2_POLICY = {"S2": SS.Policy("S2", 1, True, True), "T109": SS.Policy("S2", 1, True, True, "layers")}


def simulate_v2(arm: str, cell: dict, prm: dict, dr_ms: float) -> dict:
    vt = VirtualTime()
    saved = BA.time
    BA.time = vt
    try:
        cls = cell["class"]
        bea = BA.BatchEngineA(None, SLOTS, backend=TimedFakeV2(vt, prm, cls, arm == "T109", dr_ms))
        state = {"arrivals": 0}

        def picker():
            first = [True]

            def pk(lg):
                vt.ms(prm["first_pick_ms"][cls] if first[0] else prm["pick_row_ms"][cls])
                first[0] = False
                return int(lg)
            return pk

        prompts = [ids_of(LEN[cls], 11 + i) for i in range(8)]
        lens = cell.get("max_tokens")

        def submit(rid, t_arr, mt, meta):
            sch.submit(SS.Request(rid, prompts[state["arrivals"] % len(prompts)], t_arr, mt, meta=meta, picker=picker()))
            state["arrivals"] += 1

        def on_done(req):
            m = req.meta
            if cell["loop"] == "closed" and not m["warmup"] and m["k"] + 1 < N_REQ // C:
                i = state["arrivals"] - C
                submit(f"r{i}", vt.t, lens[i] if lens else L_OUT, {"warmup": False, "client": m["client"], "k": m["k"] + 1})

        sch = SS.S2Scheduler(bea, V2_POLICY[arm], on_done=on_done, clock=vt.perf_counter_ns, sleep=vt.sleep, timeout_s=1e9)
        if cell["loop"] == "closed":
            for j in range(C):
                submit(f"w{j}", vt.t, L_OUT, {"warmup": True, "client": -1, "k": 0})
            sch.run()
            for c in range(C):
                submit(f"r{state['arrivals'] - C}", vt.t, lens[state["arrivals"] - C] if lens else L_OUT, {"warmup": False, "client": c, "k": 0})
            sch.run()
        else:
            t0 = vt.t
            for i, (t, mt) in enumerate(zip(cell["arrivals_s"], cell["open_max_tokens"])):
                submit(f"r{i}", t0 + int(round(t * 1e9)), mt, {"warmup": False, "client": -1, "k": 0})
            sch.run()
        done = [r for r in sch.done if not r.meta["warmup"]]
        assert all(r.failure is None for r in done), [r.failure for r in done if r.failure]
        out = metrics(done)
        itl = [(b - a) / 1e6 for r in done for a, b in zip(r.t_tok, r.t_tok[1:])]
        q = bs.quantile
        out |= {"itl_p50_ms": q(itl, 0.5), "itl_p95_ms": q(itl, 0.95), "itl_p99_ms": q(itl, 0.99), "itl_n": len(itl),
                "pieces_per_admission": statistics.fmean(len(r.slices) for r in done)}
        return out
    finally:
        BA.time = saved


def main_v2(argv) -> int:
    ap = argparse.ArgumentParser(description="TASK-109 PRED_v2: S2 (TASK-108) vs S2-T109 (L0 + L1 + L2 + L2b) by dry simulation")
    ap.add_argument("--out", default=os.path.join(T109, "PRED_v2.json"))
    ap.add_argument("--pred-v1", default=os.path.join(REPO, "handoff", "serving", "task108", "PRED_v1.json"))
    ap.add_argument("--attrib", default=os.path.join(T109, "out", "itl_attrib_n4r.json"))
    ap.add_argument("--m0", default=os.path.join(T109, "out", "m0_m0.json"))
    ap.add_argument("--m5", default=os.path.join(T109, "out", "m0_m5.json"))
    ap.add_argument("--device-reset-ms", type=float, default=6.0, help="L1 device reset time (DEC-094: 2-10 ms estimated, middle 6; G2 measures it)")
    ap.add_argument("--sensitivity", default="2,6,10", help="device reset ms values of the sensitivity table")
    a = ap.parse_args(argv)
    prm = v2_params(a)
    cells = v2_requests()
    table = {"S2": {n: simulate_v2("S2", cells[n], prm, 0.0) for n in V2_CELLS},
             "S2-T109": {n: simulate_v2("T109", cells[n], prm, a.device_reset_ms) for n in V2_CELLS}}
    sens = {f"dr{x:g}ms": {n: {k: m[k] for k in ("itl_p95_ms", "itl_p99_ms", "ttft_p50_ms", "tpot_p50_ms", "output_tok_s")}
                           for n, m in ((n, simulate_v2("T109", cells[n], prm, float(x))) for n in V2_CELLS)}
            for x in (float(s) for s in a.sensitivity.split(",") if s)}
    with open(a.attrib, encoding="utf-8") as f:
        att = json.load(f)
    check = {n: {k: {"predicted": table["S2"][n][f"itl_{k}_ms"], "measured": att["cells"][f"S2|{n}"][k]} for k in ("p50", "p95", "p99")} | {
        "max": {"predicted": table["S2"][n]["itl_max_ms"], "measured": att["cells"][f"S2|{n}"]["max"]}} for n in V2_CELLS}
    src = {k: {"path": os.path.relpath(p, REPO), "sha256": sha_file(p)} for k, p in (("pred_v1", a.pred_v1), ("itl_attrib", a.attrib), ("m0", a.m0), ("m5", a.m5))}
    assumptions = [
        "S2 arm = TASK-108 DEC-093 setting (k 1, eager reset, fragments on, host U22 reset): reset / chunk / migration = medians of the TASK-108 n4r S2 "
        "slices (itl_attrib slice_ms_S2), batched step = the cell's decode share of ITL at or below its median (itl_attrib bins <=P50) + TASK-107 host loop "
        "time; picks = TASK-107 medians (PRED_v1 parameters)",
        "S2-T109 arm: pieces of staging_split.SPLIT_PLAN; piece cost = staging_split.piece_cost_ms (t109_m0 M2 synced per-layer ms, pre without the phase "
        "entry walk, PLE layer split by t109_m5 M5) x per-class scale = bench chunk median / (unsplit cost + empty phase), so a whole chunk costs the bench "
        "median minus the scaled phase walk (L0); device reset = --device-reset-ms attached to the migration piece (L1), no host reset, no eager reset piece",
        "per-piece bookkeeping of the lite phase recorder and the scheduler loop are not modelled; layer-group jitter unmeasured (chunk p99/median 1.12 dense, "
        "1.30 sparse in TASK-108); cost table from one prompt per length (m0 seeds 163 / 193)",
        "A = 1024-token prompts (1 chunk P1024), B = 4096 (P2048 dense + P2048 sparse); open loop prompts A only; greedy picks",
        "S2 baseline check vs the measured TASK-108 n4r ITL quantiles is in-sample for the slice costs (same runs) and a consistency check only",
    ]
    doc = {"format": "qwen4_s2_pred_v2", "task": "TASK-109", "decision": "DEC-094 (Proposed)", "arms": {"S2": list(V2_POLICY["S2"]) + ["host_reset"],
                                                                                                       "S2-T109": list(V2_POLICY["T109"]) + ["lite", f"device_reset_{a.device_reset_ms:g}ms"]},
           "cells": {k: {kk: vv for kk, vv in v.items() if kk not in ("arrivals_s", "max_tokens", "open_max_tokens")} | (
               {"max_tokens_sha256": sha_obj(v["max_tokens"]), "max_tokens_mean": statistics.fmean(v["max_tokens"])} if "max_tokens" in v else {}) | (
               {"arrivals_sha256": sha_obj(v["arrivals_s"]), "n": len(v["arrivals_s"])} if "arrivals_s" in v else {}) for k, v in cells.items()},
           "predictions": table, "device_reset_sensitivity": sens, "s2_baseline_check": check, "parameters": prm["table"], "sources": src,
           "assumptions": assumptions,
           "code_sha256": {f: sha_file(os.path.join(d, f)) for d, f in ((HERE, "s2_predict.py"), (ENGINE, "s2_scheduler.py"), (ENGINE, "batch_engine_a.py"),
                                                                        (ENGINE, "staging_split.py"))},
           "command": "python3 serving/qwen4_port/bench/s2_predict.py --v2 " + " ".join(argv)}
    txt = json.dumps(r4(doc), sort_keys=True, indent=1, ensure_ascii=False) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(json.dumps({"out": a.out, "sha256": hashlib.sha256(txt.encode()).hexdigest()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
