#!/usr/bin/env python3
# TASK-170 (b) records and statistics of the b1 vs batchA slots 2 paired blocks (PREREG_b.md). CPU, stdlib, < 1 s per call.
#   b_pair_stats.py proc --bench <process>/bench.jsonl --arm A|B --tag T --rc N [--block K --pos I --order AB|BA] [--t0 S --t1 S]
#                        [--cache-files N0 N1] [--record-only] [--dry]      -> one JSON line on stdout; exit 1 when the process is not valid
#   b_pair_stats.py smoke <lines.jsonl> --out <summary.json> [--blocks 12]  -> exit 1 unless both arms are valid
#   b_pair_stats.py stats <blocks.jsonl> --out <stats.json> [--expect-blocks 12]
"""One serve_bench process -> one summary line (proc), smoke summary (smoke), paired block statistics (stats).

proc (used by run_b_fill.sh, run_b_smoke.sh, run_b_pair.sh): reads the bench.jsonl that serve_bench.py wrote (task108/code_s2/bench/serve_bench.py record kinds
header / load / cell_start / request / cell_end / warmup / warmup_end / abort / end). Counters are read from the records, never assumed:
  flush_calls   FIRST (KN-001): programs first called after the warm-up + new traces, summed over cell_end.warm (serve_bench.py:1225-1232). Only --engine batchA
                writes cell_end.warm; for --engine b1 the value is null with flush_counted false (serve_bench.py:955 has no warm field), not 0.
  cache_miss    compile cache file change + new compile-failure entries + failed requests (the TASK-108 run_smoke.sh:46-57 notion). File change = the larger of
                |load.compile_state.cache_files -> last cell_end| (engine count) and |--cache-files N0 -> N1| (counted by the job script with find, an independent count).
  per cell      measured requests only (warmup false): n, failed; ITL (the estimand's process value, itl_med_ms) = t_tok_ns[k+1] - t_tok_ns[k] for k >= 2 (token 2
                onward) of the non-failed requests pooled in the process, median / mean. The first interval (token 1 -> token 2) is left out in both arms: in an
                S1 cohort row 0 picks token 1 before row 1 is admitted (serve_bench.py:1096-1113), so that interval holds a prefill + migration.
                itl_all_med_ms = every interval (DEC-089:33, for comparison with earlier jobs); TPOT_i = (t_tokN - t_tok1) / (N - 1), median over requests
                (DEC-089:32; in cell A0@2 row 0's value contains row 1's admission); decode step wall = steps.wall_ns per distinct step id, median (b1: decode +
                host pick, serve_bench.py:895-905; batchA: decode_batch only, pick excluded, :1148-1162, so the step walls of the two engines are not the same
                quantity and are reported per arm only); active rows per step; distinct tokens_sha256 of the requests.
A process is valid when: rc 0, end run_status OK, no abort, --ensure, the arm's engine / slots / cells in the PREREG order, every cell attempted == planned with
0 failed, every step of cell ENTRY@C ran with C active rows, 0 non-finite logits on active rows, cache_miss 0, 0 engine exceptions, no other process on the
device before the load (furiosa-smi ps rows in the header); arm B also: flush counted and 0, warmup_end valid, --warm-ref op order equal.
stats: block k has d2 = ITL_B(A0@2) - ITL_A(A0@1), d1 = ITL_B(A0@1) - ITL_A(A0@1), r2 = ITL_B(A0@2) / ITL_A(A0@1), r1 likewise, e21 = d2 - d1 (ms, process
medians). Mean, sd, Student t 95 % CI, median; MDE = 0.888 * sd_d only for n = 12 (KN-044:28, the constant is n = 12 only); first half vs second half block
means; AB vs BA order means. No block is excluded: a stopped run gives complete false and exit 1.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import statistics
import sys

ARMS = {"A": {"engine": "b1", "slots": 1, "cells": ["A0@1"]}, "B": {"engine": "batchA", "slots": 2, "cells": ["A0@1", "A0@2"]}}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
        28: 2.048, 29: 2.045, 30: 2.042}  # t(0.975, df)
MDE_K12 = 0.888  # (t0.975,11 + t0.80,11) / sqrt(12), KN-044:28


def read_jsonl(path: str) -> tuple[list[dict], int]:
    """Records and the number of unreadable lines (a killed process can leave a cut last line)."""
    recs, bad = [], 0
    if not os.path.exists(path):
        return recs, bad
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                try:
                    recs.append(json.loads(ln))
                except ValueError:
                    bad += 1
    return recs, bad


def ms(ns) -> float | None:
    return None if ns is None else round(ns / 1e6, 4)


def med(v):
    return statistics.median(v) if v else None


def cell_row(c: dict, reqs: list[dict], starts: dict, ends: dict) -> dict:
    cid = c["cell_id"]
    rq = [r for r in reqs if r.get("cell_id") == cid and not r.get("warmup")]
    ok = [r for r in rq if r.get("failure") is None]
    itl_all = [b - a for r in ok for a, b in zip(r["t_tok_ns"], r["t_tok_ns"][1:])]
    itl = [b - a for r in ok for a, b in zip(r["t_tok_ns"][1:], r["t_tok_ns"][2:])]  # token 2 onward
    tpot = [(r["t_tok_ns"][-1] - r["t_tok_ns"][0]) / (len(r["t_tok_ns"]) - 1) for r in ok if len(r["t_tok_ns"]) > 1]
    ttft = [r["t_tok_ns"][0] - r["t_arr_ns"] for r in ok if r["t_tok_ns"]]
    steps, nf_active, nf_pad = {}, 0, 0
    for r in ok:
        st = r.get("steps") or {}
        for sid, rows, w in zip(st.get("step") or [], st.get("active_rows") or [], st.get("wall_ns") or []):
            steps[sid] = (rows, w)  # the rows of one batched step carry the same step id and wall
        nf_active += (r.get("nonfinite_prefill") or 0) + sum(n or 0 for n in st.get("nonfinite") or [])
        nf_pad = max(nf_pad, max((n or 0 for n in st.get("pad_nonfinite") or []), default=0))
    e = ends.get(cid) or {}
    return {"cell_id": cid, "C": c.get("C"), "planned": c.get("n_req"), "n_req_rule": c.get("n_req_rule"), "attempted": e.get("attempted"), "n": len(rq),
            "failed": len(rq) - len(ok), "cell_end": bool(e), "itl_n": len(itl), "itl_med_ms": ms(med(itl)), "itl_mean_ms": ms(statistics.fmean(itl)) if itl else None,
            "itl_all_n": len(itl_all), "itl_all_med_ms": ms(med(itl_all)), "tpot_med_ms": ms(med(tpot)), "ttft_med_ms": ms(med(ttft)),
            "step_n": len(steps), "step_wall_med_ms": ms(med([w for _, w in steps.values()])), "tokens_sha256": sorted({r.get("tokens_sha256") for r in ok}),
            "step_rows": {str(k): v for k, v in sorted(collections.Counter(rows for rows, _ in steps.values()).items())},
            "nonfinite_active": nf_active, "nonfinite_pad_max": nf_pad, "load1_start": (starts.get(cid) or {}).get("load1"),
            "inputs": [i.get("name") for i in (starts.get(cid) or {}).get("inputs") or []]}


def proc_row(a) -> dict:
    spec = ARMS[a.arm]
    recs, bad_lines = read_jsonl(a.bench)
    kind = lambda k: [r for r in recs if r.get("kind") == k]  # noqa: E731
    hdr, load, end = ((kind(k) or [{}])[0] for k in ("header", "load", "end"))
    args, reqs = hdr.get("args") or {}, kind("request")
    starts = {r["cell_id"]: r for r in kind("cell_start")}
    ends = {r["cell_id"]: r for r in kind("cell_end")}
    batch = args.get("engine") == "batchA"
    # flush count first (KN-001); null when the engine does not record it
    flush_cells = [{"cell": cid, **e["warm"]} for cid, e in ends.items() if isinstance(e.get("warm"), dict)]
    flush_counted = batch and bool(ends) and len(flush_cells) == len(ends)
    flush = sum(len(w.get("new_programs") or []) + (w.get("new_traces") or 0) for w in flush_cells) if flush_counted else None
    last = list(ends.values())[-1] if ends else {}
    cs0, cs1 = load.get("compile_state") or {}, last.get("compile_state") or {}
    d_bench = cs1["cache_files"] - cs0["cache_files"] if cs0.get("cache_files") is not None and cs1.get("cache_files") is not None else None
    d_script = a.cache_files[1] - a.cache_files[0] if a.cache_files else None
    file_changes = max(abs(d_bench or 0), abs(d_script or 0))
    nfe, exc = cs1.get("new_failure_entries"), cs1.get("engine_exceptions")
    measured = [r for r in reqs if not r.get("warmup")]
    failed = sum(r.get("failure") is not None for r in reqs)  # warm-up requests included: a failed warm-up request is a miss too
    we, wl = (kind("warmup_end") or [{}])[0], (kind("warmup") or [{}])[0]
    cells = {f"{c.get('entry')}@{c.get('C')}": cell_row(c, reqs, starts, ends) for c in hdr.get("cells") or []}
    smi = ((hdr.get("env") or {}).get("furiosa_smi") or {}).get("ps_at_start")
    smi_rows = sum(bool(re.match(r"\s*\|\s*\d+\s*\|", ln)) for ln in smi.splitlines()) if isinstance(smi, str) else None
    why = []
    if not recs:
        why.append("no bench.jsonl records")
    if a.rc != 0:
        why.append(f"rc {a.rc}")
    if bad_lines:
        why.append(f"{bad_lines} unreadable line(s)")
    if recs and (args.get("engine") != spec["engine"] or args.get("slots") != spec["slots"] or list(cells) != spec["cells"]):
        why.append(f"arm {a.arm} expects {spec}, got engine {args.get('engine')} slots {args.get('slots')} cells {list(cells)}")
    if recs and not args.get("ensure"):
        why.append("ran without --ensure")
    if recs and bool(hdr.get("dry")) != a.dry:
        why.append(f"dry record {hdr.get('dry')} but --dry {a.dry}")
    if kind("abort"):
        why.append("abort line")
    if recs and end.get("run_status") != "OK":
        why.append(f"end run_status {end.get('run_status')}")
    for lab, c in cells.items():
        if not c["cell_end"] or c["failed"] or c["attempted"] != c["planned"] or c["n"] != c["planned"]:
            why.append(f"cell {lab}: planned {c['planned']} attempted {c['attempted']} recorded {c['n']} failed {c['failed']} cell_end {c['cell_end']}")
        if set(c["step_rows"]) != {str(c["C"])}:
            why.append(f"cell {lab}: steps by active rows {c['step_rows']}, expected only {c['C']}")
        if c["nonfinite_active"]:
            why.append(f"cell {lab}: {c['nonfinite_active']} non-finite logits on active rows")
    if failed:
        why.append(f"{failed} failed request(s)")
    if batch:
        if not flush_counted:
            why.append("flush not recorded (cell_end.warm missing)")
        elif flush:
            why.append(f"flush {flush} (programs / traces after the warm-up)")
        if not we.get("valid"):
            why.append(f"warmup_end not valid: {we.get('reasons')}")
        if a.arm == "B" and args.get("ensure") and (wl.get("verify") or {}).get("op_order_equal") is not True:
            why.append("--warm-ref op order not verified equal")
    if file_changes:
        why.append(f"compile cache files changed (engine count {d_bench}, script count {d_script})")
    if nfe:
        why.append(f"{nfe} new compile-failure entries")
    if exc:
        why.append(f"{exc} engine exceptions")
    if smi_rows:
        why.append(f"{smi_rows} process(es) on the device before the load (furiosa-smi ps)")
    return {"kind": "process", "tag": a.tag, "arm": a.arm, "block": a.block, "pos": a.pos, "order": a.order, "rc": a.rc,
            "valid": None if a.record_only else not why, "stop_reasons": why,
            "flush_calls": flush, "flush_counted": flush_counted,
            "flush_note": None if flush_counted else "serve_bench records cell_end.warm for --engine batchA only; not counted for this process",
            "flush_per_cell": flush_cells, "cache_miss": file_changes + (nfe or 0) + failed, "cache_file_delta_engine": d_bench, "cache_file_delta_script": d_script,
            "cache_files_script": a.cache_files, "new_failure_entries": nfe, "engine_exceptions": exc, "failed_requests": failed, "requests": len(reqs),
            "measured_requests": len(measured), "warmup_end_valid": we.get("valid") if batch else None, "warmup_end_reasons": we.get("reasons") if batch else None,
            "warm_ref_op_order_equal": (wl.get("verify") or {}).get("op_order_equal") if batch else None, "run_status": end.get("run_status"),
            "ensure": args.get("ensure"), "dry": hdr.get("dry"), "engine": args.get("engine"), "slots": args.get("slots"), "schedule": args.get("schedule"),
            "nan_check": args.get("nan_check"), "out_len": args.get("out_len"), "idle_s": args.get("idle_s"), "post_load_s": args.get("post_load_s"),
            "wall_s_bench": round((end["t_ns"] - hdr["t_ns"]) / 1e9, 3) if "t_ns" in end and "t_ns" in hdr else None,  # longjob_check.py:109-139 definition
            "wall_s_script": round(a.t1 - a.t0, 3) if a.t0 is not None and a.t1 is not None else None, "load_s": load.get("seconds"),
            "smi_ps_rows_at_start": smi_rows, "cells": cells, "code_root": args.get("code_root"), "cache_dir": args.get("cache_dir"),
            "engine_py_sha256": (((hdr.get("env") or {}).get("code")) or {}).get("engine_py_sha256"),
            "levers": (((hdr.get("env") or {}).get("levers")) or {}).get("config"), "bench": a.bench}


def cmd_proc(a) -> int:
    row = proc_row(a)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if row["valid"] is False:
        print(f"STOP {a.tag}: " + "; ".join(row["stop_reasons"]), file=sys.stderr, flush=True)
        return 1
    return 0


def write_json(path: str, doc: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def cmd_smoke(a) -> int:
    rows = [r for r in read_jsonl(a.lines)[0] if r.get("kind") == "process"]
    by_arm = {r["arm"]: r for r in rows}
    walls = {arm: {"bench": r["wall_s_bench"], "script": r["wall_s_script"]} for arm, r in by_arm.items()}
    pair_s = sum(w["script"] for w in walls.values()) if set(walls) == set(ARMS) and all(w["script"] is not None for w in walls.values()) else None
    doc = {"format": "t170_b_smoke_v1", "processes": rows,
           "flush_calls_total": sum(r["flush_calls"] for r in rows if r["flush_calls"] is not None),
           "flush_counted": {arm: r["flush_counted"] for arm, r in by_arm.items()},
           "cache_miss_total": sum(r["cache_miss"] for r in rows), "new_failure_entries_total": sum(r["new_failure_entries"] or 0 for r in rows),
           "failed_requests_total": sum(r["failed_requests"] for r in rows), "warmup_end_valid": {arm: r["warmup_end_valid"] for arm, r in by_arm.items()},
           "miss0_claim_allowed": {arm: (r["flush_calls"] == 0 and r["cache_miss"] == 0) if r["flush_counted"] else None for arm, r in by_arm.items()},
           "arm_wall_s": walls, "pair_wall_s_script": pair_s, "blocks": a.blocks,
           "expected_job_min": round(pair_s * a.blocks * 1.25 / 60, 1) if pair_s is not None else None,
           "pass": len(rows) == len(ARMS) and set(by_arm) == set(ARMS) and all(r["valid"] is True for r in rows),
           "rule": "flush counted first (KN-001; arm A = b1 has no flush record: null, miss 0 for it rests on --ensure + cache file counts); pass = both arms "
                   "valid (b_pair_stats.py proc); expected_job_min = (arm A wall + arm B wall, script) x blocks x 1.25 (FAIL-067)"}
    write_json(a.out, doc)
    print(json.dumps({k: doc[k] for k in ("flush_calls_total", "flush_counted", "cache_miss_total", "failed_requests_total", "warmup_end_valid",
                                          "miss0_claim_allowed", "arm_wall_s", "expected_job_min", "pass")}))
    return 0 if doc["pass"] else 1


def desc(v: list[float], mde: bool = False) -> dict:
    n = len(v)
    out = {"n": n, "mean": statistics.fmean(v) if n else None, "median": med(v), "min": min(v) if n else None, "max": max(v) if n else None,
           "sd": None, "se": None, "ci95": None, "ci95_half_width": None}
    if n >= 2:
        sd = statistics.stdev(v)
        out |= {"sd": sd, "se": sd / math.sqrt(n)}
        if n - 1 in T975:
            hw = T975[n - 1] * sd / math.sqrt(n)
            out |= {"ci95": [out["mean"] - hw, out["mean"] + hw], "ci95_half_width": hw}
        if mde:
            out |= {"mde": MDE_K12 * sd if n == 12 else None, "mde_note": "0.888 * sd_d, n = 12 only (KN-044:28)"}
    return out


def cmd_stats(a) -> int:
    recs, bad_lines = read_jsonl(a.blocks)
    rows = [r for r in recs if r.get("kind") == "process"]
    stops = [r for r in recs if r.get("kind") == "stop"]
    blocks, dup = {}, []
    for r in rows:
        b = blocks.setdefault(r["block"], {})
        if r["arm"] in b:
            dup.append(r["tag"])
        b[r["arm"]] = r
    invalid = [{"tag": r["tag"], "stop_reasons": r["stop_reasons"]} for r in rows if r["valid"] is not True]
    per = []
    for k in sorted(blocks):
        b = blocks[k]
        if set(b) != set(ARMS) or any(r["valid"] is not True for r in b.values()):
            continue
        ia, ib1, ib2 = b["A"]["cells"]["A0@1"]["itl_med_ms"], b["B"]["cells"]["A0@1"]["itl_med_ms"], b["B"]["cells"]["A0@2"]["itl_med_ms"]
        per.append({"block": k, "order": b["A"]["order"], "itl_A_1": ia, "itl_B_1": ib1, "itl_B_2": ib2, "d2": ib2 - ia, "d1": ib1 - ia, "e21": ib2 - ib1,
                    "r2": ib2 / ia, "r1": ib1 / ia})
    n = len(per)
    half = n // 2

    def split(key: str) -> dict:
        v = [p[key] for p in per]
        first, second = v[:half], v[half:]
        ab, ba = [p[key] for p in per if p["order"] == "AB"], [p[key] for p in per if p["order"] == "BA"]
        m = lambda x: statistics.fmean(x) if x else None  # noqa: E731
        d = lambda x, y: m(x) - m(y) if x and y else None  # noqa: E731
        return {"halves": {"first_mean": m(first), "second_mean": m(second), "second_minus_first": d(second, first), "n": [len(first), len(second)]},
                "order": {"AB_mean": m(ab), "BA_mean": m(ba), "AB_minus_BA": d(ab, ba), "n": [len(ab), len(ba)]}}

    arms = {}
    for arm, spec in ARMS.items():
        for lab in spec["cells"]:
            got = [blocks[p["block"]][arm]["cells"][lab] for p in per]
            arms[f"{arm}:{lab}"] = {m: desc([c[m] for c in got if c[m] is not None])
                                    for m in ("itl_med_ms", "itl_all_med_ms", "tpot_med_ms", "step_wall_med_ms", "ttft_med_ms")}
    complete = n == a.expect_blocks and not invalid and not stops and not dup and not bad_lines and len(rows) == 2 * a.expect_blocks
    doc = {"format": "t170_b_pair_stats_v1", "blocks_file": os.path.abspath(a.blocks), "expect_blocks": a.expect_blocks, "n_blocks": n, "complete": complete,
           "invalid_processes": invalid, "stops": stops, "duplicate_tags": dup, "unreadable_lines": bad_lines,
           "orders": [p["order"] for p in per], "order_balance": dict(collections.Counter(p["order"] for p in per)),
           "metric": "process value = median ITL (ms) over the decode intervals (token 2 onward) of the measured requests of the cell; d2 = B(A0@2) - A(A0@1), d1 = B(A0@1) - A(A0@1), "
                     "e21 = d2 - d1, r2 = B(A0@2) / A(A0@1), r1 = B(A0@1) / A(A0@1); A = --engine b1, B = --engine batchA --slots 2 --schedule S1; "
                     "Student t 95 % CI over blocks; no block excluded",
           "per_block": per, "d2": desc([p["d2"] for p in per], True) | split("d2"), "d1": desc([p["d1"] for p in per], True) | split("d1"),
           "e21": desc([p["e21"] for p in per], True) | split("e21"), "r2": desc([p["r2"] for p in per]) | split("r2"),
           "r1": desc([p["r1"] for p in per]) | split("r1"),
           "arms": arms, "arms_note": "across-process description of the process medians; step_wall of A (decode + pick) and B (decode_batch only) differ in definition"}
    write_json(a.out, doc)
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    for key in ("d2", "d1", "e21", "r2", "r1"):
        s = doc[key]
        ci = s["ci95"] or [None, None]
        print(f"{key:>3}: n {s['n']} mean {f(s['mean'])} sd {f(s['sd'])} CI95 [{f(ci[0])}, {f(ci[1])}] median {f(s['median'])} MDE {f(s.get('mde'))}")
    print(f"complete {complete} (blocks {n}/{a.expect_blocks}, invalid {len(invalid)}, stops {len(stops)}) -> {a.out}")
    return 0 if complete else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("proc")
    p.add_argument("--bench", required=True)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--tag", required=True)
    p.add_argument("--rc", type=int, required=True)
    p.add_argument("--block", type=int, default=None)
    p.add_argument("--pos", type=int, default=None, help="1 = first process of the block, 2 = second")
    p.add_argument("--order", choices=["AB", "BA"], default=None)
    p.add_argument("--t0", type=float, default=None, help="epoch seconds before the process started (job script)")
    p.add_argument("--t1", type=float, default=None, help="epoch seconds after it exited")
    p.add_argument("--cache-files", type=int, nargs=2, default=None, metavar=("N0", "N1"), help="cache file count before / after the process (job script, find)")
    p.add_argument("--record-only", action="store_true", help="fill processes: record the same fields, no validity verdict (valid null), exit 0")
    p.add_argument("--dry", action="store_true", help="the record must be a --dry-schedule run (and must not be one without this flag)")
    p.set_defaults(fn=cmd_proc)
    p = sub.add_parser("smoke")
    p.add_argument("lines")
    p.add_argument("--out", required=True)
    p.add_argument("--blocks", type=int, default=12)
    p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("stats")
    p.add_argument("blocks")
    p.add_argument("--out", required=True)
    p.add_argument("--expect-blocks", type=int, default=12)
    p.set_defaults(fn=cmd_stats)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
