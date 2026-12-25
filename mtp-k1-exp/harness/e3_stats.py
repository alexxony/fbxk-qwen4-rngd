#!/usr/bin/env python3
# TASK-172 slice 1 E3 (PREREG_slice1.md section 3.2 + PREREG_E3_ADDENDUM.md): process records and the verdict. CPU, stdlib only, < 1 s per call.
#   e3_stats.py proc  --arm A|B --cell A0@1 --bench <process bench.jsonl | e3.jsonl> --tag T --rc N [--block K --pos I --order AB|BA] [--t0 S --t1 S]
#                     [--cache-files N0 N1] [--dry]                -> one JSON line on stdout; exit 1 when the process is not valid
#   e3_stats.py stats <blocks.jsonl> --out <stats.json> [--expect-blocks 12] [--primary A0@1] [--rerun-of <first stats.json>]
#   e3_stats.py wall  <pilot blocks.jsonl> --cells A0@1,B0@1       -> summed script wall (s) of a valid pilot block, for the wall check of run_e3_pair.sh
#   e3_stats.py short --cold <e3.jsonl> --hot <e3.jsonl>           -> KN-025 4-round short-run verdict line (exit 1 unless ok)
#   e3_stats.py --selftest
"""E3 records and verdict.

proc A (sealed b1 process of serve_bench, TASK-170 (b) arm A): b_pair_stats.py proc_row with the arm's cell list set to --cell (read from task170, not edited);
  value = the cell's itl_med_ms (PB section 3: pooled median of the decode intervals from token 2 on, 20 measured requests). Validity is b_pair_stats's (rc 0, run_status OK,
  --ensure, cells planned = attempted = 20, 0 failed, cache files unchanged, 0 new compile failures, 0 engine exceptions, no other process on the device).
proc B (e3_bench.py, verify-only V2): judged from the records, not from the process's own summary:
  value RW_B = median over the pooled measured requests of t_done[j] - t_done[j-1] (ms) for the n=2 rounds j = 2 .. n2 (1-based) of a request: the first n=2 round
  (its predecessor is the prefill) and its interval are left out, and so is the final n=1 round. 63 n=2 rounds give 61 intervals per request.
  valid iff: rc 0, end run_status OK, no abort / error line, header cell = --cell, ensure on, max_rounds 0, measured requests = planned, warm-up requests = planned, every request
  without failure, per request counted n=2 rounds (recounted from the round records) == planned n=2 == the request line's own count, every round's n == plan n,
  rounds in order i = 0..k-1, >= 60 intervals per request, compile cache files unchanged (engine count and the script's find count), 0 new compile failures,
  0 engine exceptions, V2Model counters: nonfinite_rows 0 and commits.accepted == n=2 rounds run (warm-up included) when the keys exist (recorded as null otherwise).
  The forced comparison (d1 == a0, a1 == stored token, first token == stored) is recorded only, never judged.
stats: block k of a cell: D_k = RW_B,k - ITL_A,k (ms). Dbar, sd (n-1), s_d = max(sd, 0.65). For n = 12 blocks only (t constant of 0.5185):
  form D     Dbar + 0.5185 s_d + 3.17 <= 9.7729
  form R     (mean RW_B + 0.5185 s_d + 3.17) / mean ITL_A <= 1.590435
  PASS iff both; MISS iff Dbar + 3.17 > 9.7729; otherwise STRADDLE. First run: STRADDLE or sd (raw) > 2.0 -> STRADDLE_RERUN (one independent re-run, 12 blocks, new name).
  Re-run (--rerun-of first.json, whose status must be STRADDLE_RERUN): the re-run value alone is representative (KN-034); both forms -> PASS, otherwise (including a second
  straddle) MISS; s_d > 2.0 in the re-run does not trigger another re-run. INVALID: some process invalid or a stop line (no block is excluded: the run is void, a new name
  is needed). INCOMPLETE: no invalid process but fewer than the expected blocks (budget stop, crash). Only the primary cell decides; other cells get the same numbers marked
  record_only (their own would_be status, never the run's status). Exit: 0 PASS / MISS / STRADDLE_RERUN (a verdict), 4 INVALID, 5 INCOMPLETE, 2 usage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SEALED_ENGINE_SHA256 = "a01e4c8d8831ea15aece5a27993c6aad51f75851579edc1ccebaa1b8a90cb6bb"
DSTAR_MS = 9.7729
UA_MS = 3.17
UB_MS = 2.70  # PREREG_U5V section 3 (PREREG_slice1 3.2 "안 B는 3.17 대신 2.70"): used when the arm-B header says gdn = u5v
UA_BY_GDN = {"u5x2": UA_MS, "u5v": UB_MS}
T_N12 = 0.5185  # t(0.95, 11) / sqrt(12) = 1.796 / 3.464, one-sided 95 %
RATIO_MAX = 1.590435
SD_FLOOR_MS = 0.65
SD_RERUN_MS = 2.0
MIN_INTERVALS = 60
N_BLOCKS = 12
STATUSES = ("PASS", "MISS", "STRADDLE_RERUN", "INVALID", "INCOMPLETE")


def read_jsonl(path: str) -> tuple[list[dict], int]:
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


def find_key(obj, key):
    """First value of `key` anywhere in a nested dict (V2Model.counters layout is not fixed by the contract); None when absent."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None


# ------------------------------------------------------------------------------------------------------ proc
def proc_a(a) -> dict:
    sys.path.insert(0, os.path.join(HERE, "..", "task170"))
    import b_pair_stats as bps  # noqa: PLC0415 - read only, sha in PREREG_E3_ADDENDUM

    bps.ARMS["A"] = {"engine": "b1", "slots": 1, "cells": [a.cell]}
    ns = argparse.Namespace(bench=a.bench, arm="A", tag=a.tag, rc=a.rc, block=a.block, pos=a.pos, order=a.order, t0=a.t0, t1=a.t1, cache_files=a.cache_files,
                            record_only=False, dry=a.dry)
    row = bps.proc_row(ns)
    c = (row.get("cells") or {}).get(a.cell) or {}
    row["kind"], row["cell"] = "process", a.cell
    row["value_ms"] = c.get("itl_med_ms")
    row["value_n"] = c.get("itl_n")
    if row["value_ms"] is None:
        row["valid"] = False
        row["stop_reasons"] = list(row["stop_reasons"]) + ["no ITL value"]
    return row


def proc_b(a) -> dict:
    recs, bad_lines = read_jsonl(a.bench)
    kind = lambda k: [r for r in recs if r.get("kind") == k]  # noqa: E731
    hdr, load, end = ((kind(k) or [{}])[0] for k in ("header", "load", "end"))
    args = hdr.get("args") or {}
    why = []
    if not recs:
        why.append("no e3.jsonl records")
    if a.rc != 0:
        why.append(f"rc {a.rc}")
    if bad_lines:
        why.append(f"{bad_lines} unreadable line(s)")
    if recs and hdr.get("cell") != a.cell:
        why.append(f"header cell {hdr.get('cell')} != {a.cell}")
    if recs and bool(hdr.get("dry")) != a.dry:
        why.append(f"dry record {hdr.get('dry')} but --dry {a.dry}")
    if recs and not hdr.get("ensure"):
        why.append("ran without --ensure")
    if recs and hdr.get("max_rounds"):
        why.append(f"--max-rounds {hdr.get('max_rounds')} (short run, not a measurement)")
    if recs and not a.dry and (hdr.get("sha256") or {}).get("engine.py") != SEALED_ENGINE_SHA256:
        why.append("engine.py sha is not the sealed one")
    if kind("abort"):
        why.append("abort line")
    if kind("error"):
        why.append(f"error line: {kind('error')[0].get('text', '')[:200]}")
    if recs and end.get("run_status") != "OK":
        why.append(f"end run_status {end.get('run_status')}")
    rounds_by_req: dict = {}
    for r in kind("round"):
        rounds_by_req.setdefault(r["req_id"], []).append(r)
    reqs = kind("request")
    measured = [r for r in reqs if not r.get("warmup")]
    warm = [r for r in reqs if r.get("warmup")]
    if recs and (len(measured) != hdr.get("n_req") or len(warm) != hdr.get("warmup")):
        why.append(f"requests measured {len(measured)}/{hdr.get('n_req')} warm-up {len(warm)}/{hdr.get('warmup')}")
    intervals, per_req, n2_total, planned_total, n2_all = [], [], 0, 0, 0
    for r in reqs:
        rid = r["req_id"]
        rs = sorted(rounds_by_req.get(rid, []), key=lambda x: x["i"])
        n2 = [x for x in rs if x["n"] == 2]
        n2_all += len(n2)
        if r.get("failure") is not None:
            why.append(f"request {rid} failed: {r['failure'].get('text', '')[:160]}")
            continue
        if [x["i"] for x in rs] != list(range(len(rs))) or len(rs) != r["planned_rounds"]:
            why.append(f"request {rid}: rounds {len(rs)} of planned {r['planned_rounds']} (or not in order)")
        if any(x["n"] != x["plan_n"] for x in rs):
            why.append(f"request {rid}: a round ran another n than planned")
        if not (len(n2) == r["planned_n2"] == r["counted_n2"]):
            why.append(f"request {rid}: n=2 rounds recounted {len(n2)}, request line {r['counted_n2']}, planned {r['planned_n2']}")
        if r.get("warmup"):
            continue
        n2_total += len(n2)
        planned_total += r["planned_n2"]
        times = [x["t_done_ns"] for x in n2]
        iv = [(t1 - t0) / 1e6 for t0, t1 in zip(times[1:], times[2:])]  # first n=2 round left out (its predecessor is the prefill)
        if len(iv) < MIN_INTERVALS:
            why.append(f"request {rid}: {len(iv)} intervals < {MIN_INTERVALS}")
        intervals += iv
        per_req.append({"req_id": rid, "n2": len(n2), "intervals": len(iv), "first_match": r.get("first_match"), "forced_cmp": r.get("forced_cmp")})
    ends_cs, load_cs = end.get("compile_state") or {}, load.get("compile_state") or {}
    d_bench = ends_cs["cache_files"] - load_cs["cache_files"] if ends_cs.get("cache_files") is not None and load_cs.get("cache_files") is not None else None
    d_script = a.cache_files[1] - a.cache_files[0] if a.cache_files else None
    changes = max(abs(d_bench or 0), abs(d_script or 0))
    if changes:
        why.append(f"compile cache files changed (engine count {d_bench}, script count {d_script})")
    if ends_cs.get("new_failure_entries"):
        why.append(f"{ends_cs['new_failure_entries']} new compile-failure entries")
    if ends_cs.get("engine_exceptions"):
        why.append(f"{ends_cs['engine_exceptions']} engine exceptions")
    counters = end.get("counters")
    gdn = hdr.get("gdn", "u5x2")  # no key = a header before --gdn
    if recs and gdn not in UA_BY_GDN:
        why.append(f"header gdn {gdn!r} not in {sorted(UA_BY_GDN)}")
    if recs and gdn == "u5v" and not a.dry:  # FAIL-101 form: the real engine counters must show the U5v path and no u5x2 leftovers
        u5v_calls = find_key(counters, "u5v_calls")
        zero = {k: find_key(counters, k) for k in ("u5_calls", "core_join_calls", "r1s_view_rows")}
        if not (isinstance(u5v_calls, (int, float)) and u5v_calls > 0) or any(not isinstance(v, (int, float)) or v != 0 for v in zero.values()):
            why.append(f"gdn u5v but counters u5v_calls={u5v_calls} {zero} (need u5v_calls > 0 and 0 for the others)")
    nf, commits = find_key(counters, "nonfinite_rows"), find_key(counters, "commits")
    if nf:
        why.append(f"{nf} non-finite logits rows (V2Model counters)")
    acc = commits.get("accepted") if isinstance(commits, dict) else None
    if acc is not None and acc != n2_all:
        why.append(f"V2Model commits.accepted {acc} != n=2 rounds run {n2_all}")
    if n2_total != planned_total:
        why.append(f"counted n=2 rounds {n2_total} != planned {planned_total} (measured requests)")
    value = statistics.median(intervals) if intervals else None
    if value is None:
        why.append("no interval")
    cmp_tot = {k: sum((p["forced_cmp"] or {}).get(k, 0) for p in per_req) for k in ("d1_eq_a0", "a1_eq_g", "n2_rounds")}
    return {"kind": "process", "tag": a.tag, "arm": "B", "cell": a.cell, "gdn": gdn, "block": a.block, "pos": a.pos, "order": a.order, "rc": a.rc, "valid": not why, "stop_reasons": why,
            "value_ms": value, "value_n": len(intervals), "value_mean_ms": statistics.fmean(intervals) if intervals else None,
            "n2_counted": n2_total, "n2_planned": planned_total, "n2_all_requests": n2_all, "commits_accepted": acc, "nonfinite_rows": nf, "counters": counters,
            "forced_comparison_record_only": {**cmp_tot, "first_token_match": sum(bool(p["first_match"]) for p in per_req), "requests": len(per_req)},
            "cache_file_delta_engine": d_bench, "cache_file_delta_script": d_script, "cache_files_script": a.cache_files,
            "wall_s_bench": round((end["t_ns"] - hdr["t_ns"]) / 1e9, 3) if "t_ns" in end and "t_ns" in hdr else None,
            "wall_s_script": round(a.t1 - a.t0, 3) if a.t0 is not None and a.t1 is not None else None, "load_s": load.get("seconds"), "bench": a.bench}


def cmd_proc(a) -> int:
    row = proc_a(a) if a.arm == "A" else proc_b(a)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if row["valid"] is False:
        print(f"STOP {a.tag}: " + "; ".join(row["stop_reasons"]), file=sys.stderr, flush=True)
        return 1
    return 0


# ------------------------------------------------------------------------------------------------------ statistics
def verdict_numbers(rw: list[float], itl: list[float], ua: float = UA_MS) -> dict:
    """The two inequality forms for paired lists (same length, block order). ua = U_A (3.17) or, arm B with gdn u5v, U_B (2.70)."""
    n = len(rw)
    d = [x - y for x, y in zip(rw, itl)]
    dbar = statistics.fmean(d)
    sd = statistics.stdev(d) if n >= 2 else None
    s_used = max(sd, SD_FLOOR_MS) if sd is not None else None
    out = {"n": n, "dbar_ms": dbar, "sd_d_raw_ms": sd, "s_d_used_ms": s_used, "sd_floor_applied": sd is not None and sd < SD_FLOOR_MS, "mean_rw_b_ms": statistics.fmean(rw),
           "mean_itl_a_ms": statistics.fmean(itl), "d": d}
    if s_used is None:
        return out | {"lhs_form_d_ms": None, "lhs_form_r": None, "pass_form_d": None, "pass_form_r": None, "miss": None, "straddle": None}
    t = T_N12 if n == N_BLOCKS else None
    out["t_const"] = t
    if t is None:
        return out | {"lhs_form_d_ms": None, "lhs_form_r": None, "pass_form_d": None, "pass_form_r": None, "miss": None, "straddle": None}
    lhs_d = dbar + t * s_used + ua
    lhs_r = (out["mean_rw_b_ms"] + t * s_used + ua) / out["mean_itl_a_ms"]
    out |= {"u_ms": ua, "lhs_form_d_ms": lhs_d, "rhs_form_d_ms": DSTAR_MS, "lhs_form_r": lhs_r, "rhs_form_r": RATIO_MAX, "pass_form_d": lhs_d <= DSTAR_MS, "pass_form_r": lhs_r <= RATIO_MAX,
            "point_dbar_plus_ua_ms": dbar + ua, "miss": dbar + ua > DSTAR_MS}
    out["pass"] = out["pass_form_d"] and out["pass_form_r"]
    out["straddle"] = not out["pass"] and not out["miss"]
    return out


def classify(num: dict, rerun: bool) -> str:
    if num["pass"]:
        status = "PASS"
    elif num["miss"]:
        status = "MISS"
    else:
        status = "STRADDLE_RERUN"
    if not rerun:
        if status != "STRADDLE_RERUN" and num["sd_d_raw_ms"] is not None and num["sd_d_raw_ms"] > SD_RERUN_MS:
            return "STRADDLE_RERUN"
        return status
    return "MISS" if status == "STRADDLE_RERUN" else status  # a re-run that still straddles counts as a miss (PREREG 3.2 / BANDS rule 3)


def desc(v):
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v), "min": min(v), "max": max(v), "sd": statistics.stdev(v) if len(v) > 1 else None}


def cmd_stats(a) -> int:
    recs, bad_lines = read_jsonl(a.blocks)
    rows = [r for r in recs if r.get("kind") == "process"]
    stops = [r for r in recs if r.get("kind") == "stop"]
    rerun_of = None
    if a.rerun_of:
        with open(a.rerun_of, encoding="utf-8") as f:
            rerun_of = json.load(f)
        if rerun_of.get("status") != "STRADDLE_RERUN":
            print(f"--rerun-of {a.rerun_of}: its status is {rerun_of.get('status')}, a re-run is only for STRADDLE_RERUN (PREREG 3.2)", file=sys.stderr)
            return 2
    gdns = sorted({r.get("gdn", "u5x2") for r in rows if r.get("arm") == "B"})
    if len(gdns) > 1:
        print(f"mixed GDN modes among the arm-B processes {gdns}: refused", file=sys.stderr)
        return 2
    gdn = gdns[0] if gdns else "u5x2"
    if gdn not in UA_BY_GDN:
        print(f"arm-B gdn {gdn!r} not in {sorted(UA_BY_GDN)}: refused", file=sys.stderr)
        return 2
    if a.expect_gdn and gdn != a.expect_gdn:
        print(f"arm-B gdn {gdn!r} != --expect-gdn {a.expect_gdn!r}: refused", file=sys.stderr)
        return 2
    if rerun_of is not None and rerun_of.get("gdn", "u5x2") != gdn:
        print(f"--rerun-of is a {rerun_of.get('gdn', 'u5x2')} run, this one {gdn}: refused", file=sys.stderr)
        return 2
    ua = UA_BY_GDN[gdn]
    blocks: dict = {}
    dup = []
    for r in rows:
        b = blocks.setdefault((r["block"], r["cell"]), {})
        if r["arm"] in b:
            dup.append(r["tag"])
        b[r["arm"]] = r
    invalid = [{"tag": r["tag"], "stop_reasons": r["stop_reasons"]} for r in rows if r["valid"] is not True]
    cells = sorted({c for _, c in blocks})
    per_cell, any_incomplete = {}, False
    for cell in cells:
        per = []
        for (k, c), b in sorted(blocks.items()):
            if c != cell or set(b) != {"A", "B"} or any(r["valid"] is not True for r in b.values()):
                continue
            per.append({"block": k, "order": b["A"]["order"], "itl_a_ms": b["A"]["value_ms"], "rw_b_ms": b["B"]["value_ms"], "d_ms": b["B"]["value_ms"] - b["A"]["value_ms"]})
        complete_cell = len(per) == a.expect_blocks
        any_incomplete |= not complete_cell
        num = verdict_numbers([p["rw_b_ms"] for p in per], [p["itl_a_ms"] for p in per], ua) if per else None
        half = len(per) // 2
        splits = None
        if per:
            d = [p["d_ms"] for p in per]
            m = lambda x: statistics.fmean(x) if x else None  # noqa: E731
            ab, ba = [p["d_ms"] for p in per if p["order"] == "AB"], [p["d_ms"] for p in per if p["order"] == "BA"]
            splits = {"first_half_mean": m(d[:half]), "second_half_mean": m(d[half:]), "AB_mean": m(ab), "BA_mean": m(ba), "n_AB": len(ab), "n_BA": len(ba)}
        arms = {"ITL_A": desc([p["itl_a_ms"] for p in per]), "RW_B": desc([p["rw_b_ms"] for p in per])}
        per_cell[cell] = {"blocks": len(per), "complete": complete_cell, "numbers": num, "splits": splits, "per_block": per, "arms": arms}
    prim = per_cell.get(a.primary)
    if invalid or stops and any(s.get("reason") == "invalid_process" for s in stops) or dup or bad_lines:
        status = "INVALID"
    elif prim is None or not prim["complete"] or any_incomplete or stops:
        status = "INCOMPLETE"
    elif prim["numbers"].get("pass") is None:
        status = "INCOMPLETE"
    else:
        status = classify(prim["numbers"], rerun_of is not None)
    for cell, c in per_cell.items():
        n = c["numbers"]
        c["role"] = "primary" if cell == a.primary else "record_only"
        c["would_be_status"] = classify(n, rerun_of is not None) if n and n.get("pass") is not None and c["complete"] else None
    doc = {"format": "t172_e3_stats_v1", "status": status, "gdn": gdn, "primary": a.primary, "rerun": rerun_of is not None, "blocks_file": os.path.abspath(a.blocks),
           "expect_blocks": a.expect_blocks, "invalid_processes": invalid, "stops": stops, "duplicate_tags": dup, "unreadable_lines": bad_lines,
           "constants": {"D_star_ms": DSTAR_MS, "U_A_ms": UA_MS, "U_B_ms": UB_MS, "U_used_ms": ua, "t_n12": T_N12, "ratio_max": RATIO_MAX, "sd_floor_ms": SD_FLOOR_MS, "sd_rerun_ms": SD_RERUN_MS},
           "cells": per_cell,
           "representative": "rerun" if rerun_of is not None else "first_run",
           "first_run": None if rerun_of is None else {"stats": rerun_of.get("blocks_file"), "status": rerun_of["status"], "numbers": (rerun_of["cells"][rerun_of["primary"]]["numbers"])},
           "rule": f"PASS iff form D and form R both hold; MISS iff Dbar + {ua} > 9.7729; else STRADDLE -> one independent re-run (12 blocks, new name); first-run sd_d > 2.0 also "
                   "re-runs; the re-run value is representative and a second straddle is a MISS; INVALID / INCOMPLETE never reach a verdict"}
    tmp = a.out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    os.replace(tmp, a.out)
    f3 = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    for cell, c in per_cell.items():
        n = c["numbers"] or {}
        print(f"{cell} [{c['role']}] blocks {c['blocks']}/{a.expect_blocks} Dbar {f3(n.get('dbar_ms'))} s_d {f3(n.get('s_d_used_ms'))} (raw {f3(n.get('sd_d_raw_ms'))}) "
              f"formD {f3(n.get('lhs_form_d_ms'))} <= {DSTAR_MS} {n.get('pass_form_d')}  formR {f3(n.get('lhs_form_r'))} <= {RATIO_MAX} {n.get('pass_form_r')}  -> {c['would_be_status']}")
    print(f"E3_STATUS {status} (primary {a.primary}, {'re-run' if rerun_of else 'first run'}) -> {a.out}")
    return {"INVALID": 4, "INCOMPLETE": 5}.get(status, 0)


def cmd_wall(a) -> int:
    """Pilot gate of run_e3_pair.sh measure: every process valid, no stop line, every (cell, arm) once; prints the summed script wall (s)."""
    recs = read_jsonl(a.blocks)[0]
    rows = [r for r in recs if r.get("kind") == "process"]
    cells = [c for c in a.cells.split(",") if c]
    want = sorted((c, arm) for c in cells for arm in "AB")
    got = sorted((r["cell"], r["arm"]) for r in rows)
    bad = []
    if got != want:
        bad.append(f"processes {got} != expected {want}")
    bad += [f"{r['tag']} not valid: {r['stop_reasons']}" for r in rows if r.get("valid") is not True]
    bad += ["stop line present"] if any(r.get("kind") == "stop" for r in recs) else []
    bad += [f"{r['tag']}: no wall_s_script" for r in rows if r.get("wall_s_script") is None]
    if bad:
        print("wall: " + "; ".join(bad), file=sys.stderr)
        return 2
    print(f"{sum(r['wall_s_script'] for r in rows):.3f}")
    return 0


def cmd_short(a) -> int:
    """KN-025 / FAIL-031 4-round short run of arm B: cold (compiles) then hot (--ensure): both ran every planned round without failure, the hot process left the cache
    unchanged, no compile failure, no engine exception, RSS recorded."""
    why, out = [], {"kind": "short", "dry": a.dry}
    for lab, path in (("cold", a.cold), ("hot", a.hot)):
        recs, bad = read_jsonl(path)
        hdr, load, end = (next((r for r in recs if r.get("kind") == k), {}) for k in ("header", "load", "end"))
        reqs = [r for r in recs if r.get("kind") == "request"]
        rounds = [r for r in recs if r.get("kind") == "round"]
        cs0, cs1 = load.get("compile_state") or {}, end.get("compile_state") or {}
        delta = cs1["cache_files"] - cs0["cache_files"] if cs0.get("cache_files") is not None and cs1.get("cache_files") is not None else None
        out[lab] = {"bench": path, "requests": len(reqs), "rounds": len(rounds), "cache_files_delta": delta, "new_failure_entries": cs1.get("new_failure_entries"),
                    "engine_exceptions": cs1.get("engine_exceptions"), "rss_hwm_kb": (end.get("mem") or {}).get("vmhwm_kb"), "rss_hwm_gib_rt": load.get("rss_hwm_gib"),
                    "run_status": end.get("run_status"), "load_s": load.get("seconds")}
        if bad or not recs:
            why.append(f"{lab}: unreadable / empty record")
        if end.get("run_status") != "OK":
            why.append(f"{lab}: run_status {end.get('run_status')}")
        if hdr.get("max_rounds") != 4:
            why.append(f"{lab}: header max_rounds {hdr.get('max_rounds')} != 4")
        if not reqs or any(r.get("failure") is not None or r["counted_n2"] + r["counted_n1"] != r["planned_rounds"] or r["planned_rounds"] != 4 for r in reqs):
            why.append(f"{lab}: a request failed or did not run its 4 planned rounds")
        if sum(x["n"] == 2 for x in rounds) == 0:
            why.append(f"{lab}: no n=2 round ran")
        if cs1.get("new_failure_entries") or cs1.get("engine_exceptions"):
            why.append(f"{lab}: compile failures {cs1.get('new_failure_entries')} / engine exceptions {cs1.get('engine_exceptions')}")
        if lab == "hot" and (not hdr.get("ensure") or (delta != 0 and not (a.dry and delta is None))):
            why.append(f"hot: ensure {hdr.get('ensure')}, cache file delta {delta} (must be 0)")
    out["ok"], out["reasons"] = not why, why
    print(json.dumps(out, ensure_ascii=False))
    return 0 if not why else 1


# ------------------------------------------------------------------------------------------------------ selftest
def _blocks_file(path, d_list, itl_list, orders=None, invalid_at=None, stop=None, cells=("A0@1",), n_blocks=None):
    n = len(d_list) if n_blocks is None else n_blocks
    with open(path, "w", encoding="utf-8") as f:
        for k in range(1, n + 1):
            for cell in cells:
                itl = itl_list[k - 1]
                for pos, arm in enumerate(("A", "B"), 1):
                    val = itl if arm == "A" else itl + d_list[k - 1]
                    row = {"kind": "process", "tag": f"t_b{k}_{cell}_{arm}", "arm": arm, "cell": cell, "block": k, "pos": pos, "order": (orders or ["AB"] * n)[k - 1],
                           "valid": invalid_at != (k, arm), "stop_reasons": [] if invalid_at != (k, arm) else ["selftest invalid"], "value_ms": val}
                    f.write(json.dumps(row) + "\n")
        if stop:
            f.write(json.dumps({"kind": "stop", "reason": stop, "block": n}) + "\n")


def _fake_e3(path, n_req=3, n2=63, drop_round=False, fail_req=None, files=(10, 10), accepted_off=0, start_gap=14.0):
    """Synthetic e3.jsonl: rounds every `start_gap` ms; request r1 optionally loses a round (a count the request line still claims)."""
    recs = [{"kind": "header", "cell": "A0@1", "dry": True, "ensure": True, "max_rounds": 0, "n_req": n_req, "warmup": 1, "t_ns": 1_000_000_000},
            {"kind": "load", "seconds": 1.0, "compile_state": {"cache_files": files[0], "new_failure_entries": 0, "engine_exceptions": 0}}]
    t, n2_all = 5_000_000_000, 0
    for ri, (rid, wu) in enumerate([("w0", True)] + [(f"r{j}", False) for j in range(n_req)]):
        plan = [2] * n2 + [1]
        t_req = t
        for i, pn in enumerate(plan):
            if drop_round and rid == "r1" and i == 7:
                continue
            t += int(start_gap * 1e6)
            recs.append({"kind": "round", "req_id": rid, "i": i - (1 if drop_round and rid == "r1" and i > 7 else 0), "n": pn, "plan_n": pn, "t_done_ns": t})
            n2_all += pn == 2
        recs.append({"kind": "request", "req_id": rid, "warmup": wu, "planned_rounds": len(plan), "planned_n2": n2, "counted_n2": n2, "first_match": True,
                     "forced_cmp": {"d1_eq_a0": n2, "a1_eq_g": n2, "n2_rounds": n2}, "failure": None if rid != fail_req else {"type": "X", "text": "boom"}})
    recs.append({"kind": "end", "run_status": "OK", "t_ns": 9_000_000_000, "compile_state": {"cache_files": files[1], "new_failure_entries": 0, "engine_exceptions": 0},
                 "counters": {"nonfinite_rows": 0, "commits": {"accepted": n2_all + accepted_off, "rejected": n_req + 1}}})
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def selftest() -> int:
    import contextlib
    import io

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + name + (f"  {extra}" if extra and not cond else ""))
        ok &= bool(cond)

    # deterministic zero-mean noise with exact sd: alternating +-s (n = 12 -> sd = s * sqrt(12/11))
    def noisy(mean, sd, n=12):
        base = [(-1) ** i for i in range(n)]
        sc = sd / statistics.stdev(base)
        return [mean + b * sc for b in base]

    itl16 = [16.55] * 12
    cases = [("pass_mean4.96_sd0.78", noisy(4.96, 0.78), itl16, "PASS"),
             ("miss_mean7.71_sd0.78", noisy(7.71, 0.78), itl16, "MISS"),
             ("straddle_point_ok_upper_over", noisy(6.20, 0.80), itl16, "STRADDLE_RERUN"),
             ("small_sd_pass", noisy(5.9, 0.10), itl16, "PASS"),  # 5.9 + 0.5185 * 0.65 + 3.17 = 9.407
             ("floor_still_pass", noisy(6.2, 0.10), itl16, "PASS"),  # 6.2 + .337 + 3.17 = 9.707 <= 9.7729 with the floor 0.65
             ("floor_flips_to_straddle", noisy(6.28, 0.10), itl16, "STRADDLE_RERUN"),  # 6.28 + 0.337 + 3.17 = 9.787 > 9.7729 (raw sd 0.1 would pass at 9.50)
             ("sd_over_2_reruns_even_if_pass", noisy(3.0, 2.5), itl16, "STRADDLE_RERUN"),
             ("form_r_only_fails_low_itl", noisy(5.5, 0.78), [15.0] * 12, "STRADDLE_RERUN")]  # form D 9.07 <= 9.7729 passes, form R 1.5x > 1.5904 fails
    with tempfile.TemporaryDirectory() as td:
        for name, d, itl, want in cases:
            p, out = os.path.join(td, f"{name}.jsonl"), os.path.join(td, f"{name}.json")
            _blocks_file(p, d, itl)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main(["stats", p, "--out", out])
            got = json.load(open(out))
            check(f"stats {name} -> {want}", got["status"] == want and rc == 0, f"got {got['status']} rc {rc} {got['cells']['A0@1']['numbers'].get('lhs_form_d_ms')}")
        # the floor is used in the arithmetic
        p, out = os.path.join(td, "fl.jsonl"), os.path.join(td, "fl.json")
        _blocks_file(p, noisy(6.28, 0.10), itl16)
        with contextlib.redirect_stdout(io.StringIO()):
            main(["stats", p, "--out", out])
        nm = json.load(open(out))["cells"]["A0@1"]["numbers"]
        check("sd floor applied (raw 0.10 -> used 0.65)", nm["sd_floor_applied"] and abs(nm["s_d_used_ms"] - 0.65) < 1e-9 and abs(nm["lhs_form_d_ms"] - (nm["dbar_ms"] + 0.5185 * 0.65 + 3.17)) < 1e-9)
        # only form R failing: form D passes, form R fails -> not PASS
        p, out = os.path.join(td, "r.jsonl"), os.path.join(td, "r.json")
        _blocks_file(p, noisy(5.5, 0.78), [15.0] * 12)
        with contextlib.redirect_stdout(io.StringIO()):
            main(["stats", p, "--out", out])
        nm = json.load(open(out))["cells"]["A0@1"]["numbers"]
        check("form D pass, form R fail recorded", nm["pass_form_d"] is True and nm["pass_form_r"] is False and nm["straddle"] is True)
        # first run straddle -> re-run: pass / still straddle -> MISS / re-run sd > 2 does not re-trigger
        first = os.path.join(td, "first.json")
        _blocks_file(os.path.join(td, "s1.jsonl"), noisy(6.20, 0.80), itl16)
        with contextlib.redirect_stdout(io.StringIO()):
            main(["stats", os.path.join(td, "s1.jsonl"), "--out", first])
        for name, d, want in (("rerun_pass", noisy(5.0, 0.8), "PASS"), ("rerun_straddle_is_miss", noisy(6.20, 0.80), "MISS"), ("rerun_sd2.5_pass_no_retrigger", noisy(3.0, 2.5), "PASS"),
                              ("rerun_miss", noisy(8.0, 0.8), "MISS")):
            p, out = os.path.join(td, f"{name}.jsonl"), os.path.join(td, f"{name}.json")
            _blocks_file(p, d, itl16)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main(["stats", p, "--out", out, "--rerun-of", first])
            got = json.load(open(out))
            check(f"stats {name} -> {want}", got["status"] == want and got["representative"] == "rerun", f"got {got['status']}")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc_bad = main(["stats", os.path.join(td, "s1.jsonl"), "--out", os.path.join(td, "x.json"), "--rerun-of", os.path.join(td, "rerun_pass.json")])
        check("re-run refused unless first status is STRADDLE_RERUN", rc_bad == 2)
        # INVALID / INCOMPLETE / stop / sparse record-only
        _blocks_file(os.path.join(td, "i.jsonl"), noisy(4.96, 0.78), itl16, invalid_at=(5, "B"))
        _blocks_file(os.path.join(td, "c.jsonl"), noisy(4.96, 0.78, 8), itl16, n_blocks=8)
        _blocks_file(os.path.join(td, "b.jsonl"), noisy(4.96, 0.78, 6), itl16, stop="budget", n_blocks=6)
        _blocks_file(os.path.join(td, "m.jsonl"), noisy(4.96, 0.78), itl16, cells=("A0@1", "B0@1"))
        for nm_, want, rc_want in (("i", "INVALID", 4), ("c", "INCOMPLETE", 5), ("b", "INCOMPLETE", 5), ("m", "PASS", 0)):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = main(["stats", os.path.join(td, f"{nm_}.jsonl"), "--out", os.path.join(td, f"{nm_}.json")])
            got = json.load(open(os.path.join(td, f"{nm_}.json")))
            check(f"stats {nm_} -> {want} rc {rc_want}", got["status"] == want and rc == rc_want, f"got {got['status']} rc {rc}")
        mm = json.load(open(os.path.join(td, "m.json")))
        check("sparse cell is record_only with its own would_be_status", mm["cells"]["B0@1"]["role"] == "record_only" and mm["cells"]["B0@1"]["would_be_status"] == "PASS")
        # sparse cell invalid does not rescue / is still INVALID (no exclusion)
        # proc B from synthetic records
        ns = lambda p, **kw: argparse.Namespace(bench=p, arm="B", cell="A0@1", tag="t", rc=0, block=1, pos=2, order="AB", t0=None, t1=None, cache_files=[10, 10], dry=True, **kw)  # noqa: E731
        pth = os.path.join(td, "e3.jsonl")
        _fake_e3(pth)
        row = proc_b(ns(pth))
        check("proc B valid: 3 requests x 61 intervals, median = gap", row["valid"] and row["value_n"] == 3 * 61 and abs(row["value_ms"] - 14.0) < 1e-6, str(row["stop_reasons"]))
        _fake_e3(pth, drop_round=True)
        row = proc_b(ns(pth))
        check("proc B: a lost round (n=2 count != planned) is invalid", not row["valid"] and any("planned" in s or "recounted" in s for s in row["stop_reasons"]), str(row["stop_reasons"]))
        _fake_e3(pth, fail_req="r2")
        check("proc B: a failed request is invalid", not proc_b(ns(pth))["valid"])
        _fake_e3(pth, files=(10, 11))
        check("proc B: cache file growth is invalid", not proc_b(ns(pth))["valid"])
        _fake_e3(pth, accepted_off=1)
        check("proc B: engine commits.accepted != counted n=2 rounds is invalid", not proc_b(ns(pth))["valid"])
        _fake_e3(pth, n2=50)
        row = proc_b(ns(pth))
        check("proc B: short request (48 intervals < 60) is invalid", not row["valid"])
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("proc")
    p.add_argument("--arm", required=True, choices=["A", "B"])
    p.add_argument("--cell", required=True)
    p.add_argument("--bench", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--rc", type=int, required=True)
    p.add_argument("--block", type=int, default=None)
    p.add_argument("--pos", type=int, default=None)
    p.add_argument("--order", choices=["AB", "BA"], default=None)
    p.add_argument("--t0", type=float, default=None)
    p.add_argument("--t1", type=float, default=None)
    p.add_argument("--cache-files", type=int, nargs=2, default=None, metavar=("N0", "N1"))
    p.add_argument("--dry", action="store_true")
    p.set_defaults(fn=cmd_proc)
    p = sub.add_parser("stats")
    p.add_argument("blocks")
    p.add_argument("--out", required=True)
    p.add_argument("--expect-blocks", type=int, default=N_BLOCKS)
    p.add_argument("--primary", default="A0@1")
    p.add_argument("--rerun-of", default=None)
    p.add_argument("--expect-gdn", default=None, choices=["u5x2", "u5v"], help="refuse the stats when the recorded arm-B GDN mode differs")
    p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("wall")
    p.add_argument("blocks")
    p.add_argument("--cells", required=True, help="comma list of the cells every pilot block must hold (A and B each)")
    p.set_defaults(fn=cmd_wall)
    p = sub.add_parser("short")
    p.add_argument("--cold", required=True)
    p.add_argument("--hot", required=True)
    p.add_argument("--dry", action="store_true")
    p.set_defaults(fn=cmd_short)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
