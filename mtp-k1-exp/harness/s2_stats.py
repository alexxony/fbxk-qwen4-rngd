#!/usr/bin/env python3
# TASK-172 slice 2 S2-T (PREREG_slice2.md section 2 "S2-T"): process records and the verdict of the live-MTP timing pair. CPU, stdlib only, < 1 s per call.
#   s2_stats.py proc  --arm A|B --cell A0@1 --bench <serve_bench bench.jsonl | s2.jsonl> --tag T --rc N --out-len N [--off-ref F] [--block K --pos I --order AB|BA]
#                     [--t0 S --t1 S] [--cache-files N0 N1] [--require-shapes] [--dry]                      -> one JSON line on stdout; exit 1 when the process is not valid
#   s2_stats.py stats <blocks.jsonl> --out <stats.json> [--expect-blocks 12] [--primary A0@1] [--rerun-of <first stats.json>] [--dry]
#   s2_stats.py wall  <pilot blocks.jsonl> --cells A0@1,B0@1,H@1   -> summed script wall (s) of a valid pilot block (wall check of run_s2_pair.sh)
#   s2_stats.py short --cold <s2.jsonl> --hot <s2.jsonl> --cell C --off-ref F [--dry]                      -> 4-round short-run verdict line (KN-025; exit 1 unless ok)
#   s2_stats.py record-off --bench <s2.jsonl of a --mtp off process> --cell C --out out/s2_off_tokens.json [--sealed-greedy out/e3_greedy.json] [--dry]
#   s2_stats.py offcheck --off-ref F --cell C --out-len N          -> exit 0 iff F holds the cell with that out_len
#   s2_stats.py inputs --seqs <chat_gen_r1/gen/seqs.json> --out <dir>/inputs_H.json                         -> the chat-14 prompts as a serve_bench input class H (H0..H13)
#   s2_stats.py order --prereg PREREG_slice2.md --key ORDER_S2_12[_RERUN]                                   -> the 12 block orders (checked against the seed generator)
#   s2_stats.py --selftest
"""S2-T records and verdict (PREREG_slice2.md S2-T; DEC-143 U9 S* = 1.15; DEC-089:32,68 TPOT).

proc A (sealed b1 serve_bench process of TASK-170 (b)): b_pair_stats.py proc_row with the arm's cell list set to --cell (read from task170, not edited); value = the cell's tpot_med_ms
  (DEC-089:32: TPOT_i = (t_tokN - t_tok1) / (N - 1) per request, median of the 20 measured requests); ttft_med_ms and itl_med_ms are carried. Validity is b_pair_stats's (rc 0, run_status OK,
  --ensure, planned = attempted = recorded, 0 failed, cache files unchanged, no compile failure, no other process on the device) plus: header out_len = --out-len. Record only: the
  sealed tokens against the off reference (first divergence per input), the measured request input order.
proc B (s2_bench.py, live MTP): judged from the records, not from the process's own summary. TPOT_i / TTFT_i are RE-computed from the round lines (token list and token times rebuilt from
  first_token / t_first_ns and the rounds' tokens / t_verify_done_ns and required to equal the request line). Value = median TPOT_i over the measured requests. Valid iff: rc 0, end
  run_status OK, no abort / error line, header cell / out_len / mtp live / gdn u5v / ensure, max_rounds 0, requests measured and warm-up as planned, no failed request, every request has
  exactly out_len tokens, the rounds are in order with p0 / remaining consistent, n=2 rounds commit 1 or 2 tokens and n=1 rounds one, EVERY request's tokens == the off reference tokens of its
  input (R-M1), token times non-decreasing, compile cache files unchanged (engine and script count), 0 new compile failures, 0 engine exceptions, and the real counters: nonfinite_rows
  0, commits.accepted == committed-accept rounds, counters.mtp: mtp_draft_calls == requests + rounds with an MTP update, hole_fills == rounds with a hole row, mtp_fill_rows == sum(prompt - 1),
  rope_off_violations 0, nonfinite_draft_rows 0; real engine: engine.py sha sealed, u5v_calls > 0 and u5_calls / core_join_calls / r1s_view_rows == 0; --require-shapes: end.shapes.equal.
  Round figures (measured requests, n=2 rounds only): accepted / rejected counts, R_acc / R_rej = mean of t_done - t_start of rounds that did an MTP update (verify + hole fill + draft), round
  interval = t_done[j] - t_done[j-1] of consecutive rounds, mean draft / hole ms. Never judged: they feed the S(a) decomposition and the round-form inequality.
stats: block k of a cell: S_k = TPOT_A,k / TPOT_B,k; s_bar = mean ln S_k, s_ln = sd (n-1), S_hat = exp(s_bar), L = exp(s_bar - t_{0.95,11} s_ln / sqrt(12)), t_{0.95,11} = 1.796 (n = 12 only).
  First run: L >= 1.15 -> GO_RERUN (GO needs the independent re-run, R3); S_hat < 1.15 -> MISS (stop, no re-run) unless s_ln > 0.15 -> VARIANCE_RERUN (re-run regardless of the result);
  S_hat >= 1.15 > L -> STRADDLE_RERUN. A s_ln > 0.15 also re-runs a GO / STRADDLE (already re-run). Re-run (--rerun-of first.json, status in the re-run set): its value alone is representative
  (KN-034, no averaging): L >= 1.15 -> GO, otherwise (S_hat < 1.15 or a second straddle) -> MISS; s_ln > 0.15 in the re-run does not trigger another one. INVALID: some process invalid, an
  input sequence that differs between the two arms of a block (names and, outside --dry, ids sha), a duplicate, a stop line. INCOMPLETE: no invalid process but fewer than the expected
  blocks. Only the primary cell decides; other cells get the same numbers marked record_only (their own would_be_status). Reported beside (not judged): paired TPOT_B - TPOT_A mean and its two-sided
  95 % t interval (improvement wording only if the upper end < 0, DEC-089:70), tokens/s = 1000/TPOT, S_hat(a) = (1 + a) TPOT_A / (a R_acc + (1 - a) R_rej) at the cell's measured a and at 0.829, the
  round-form ratio mean(R_L) / mean(ITL_A) against 1.590435, and the TTFT guard (mean(TTFT_B - TTFT_A) <= +15 % of mean TTFT_A; a violation is printed as the first line, never changes the status).
  Exit: 0 for GO / MISS / *_RERUN (a verdict), 4 INVALID, 5 INCOMPLETE, 2 usage.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import statistics
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e3_stats as E3S  # noqa: E402 - read_jsonl / find_key / desc (stdlib only)

read_jsonl, find_key, desc = E3S.read_jsonl, E3S.find_key, E3S.desc
SEALED_ENGINE_SHA256 = E3S.SEALED_ENGINE_SHA256
OFF_FORMAT = "t172_s2_off_tokens_v1"
S_STAR = 1.15  # DEC-143 U9
T95_11 = 1.796  # t(0.95, 11): one-sided 95 %
T975_11 = 2.201  # t(0.975, 11): two-sided 95 % interval of the paired difference (DEC-089:70)
N_BLOCKS = 12
SLN_RERUN = 0.15
TTFT_FRAC = 0.15
RATIO_MAX = 1.590435  # BANDS threshold of the round-form inequality (PREREG_slice1 3.2)
A_CPU = 0.829  # CPU chat-14 acceptance (mtp_accept_tf_chat_r1.json pooled.generated.rate)
RSS_MAX_GIB = 24.0
SEED_OF = {"ORDER_S2_12": 1722, "ORDER_S2_12_RERUN": 2722}
RERUN_STATUSES = ("GO_RERUN", "STRADDLE_RERUN", "VARIANCE_RERUN")
STATUSES = ("GO", "MISS") + RERUN_STATUSES + ("INVALID", "INCOMPLETE")


def ms(ns):
    return None if ns is None else ns / 1e6


def fmean(v):
    return statistics.fmean(v) if v else None


# ------------------------------------------------------------------------------------------------------ off reference
def load_off(path: str, cell: str):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("format") != OFF_FORMAT:
        raise ValueError(f"{path}: not a {OFF_FORMAT} file")
    c = (doc.get("cells") or {}).get(cell)
    if c is None:
        raise ValueError(f"{path}: no cell {cell}")
    return c


# ------------------------------------------------------------------------------------------------------ proc
def first_diff(a, b):
    k = min(len(a), len(b))
    return next((j for j in range(k) if a[j] != b[j]), None if len(a) == len(b) else k)


def proc_a(a) -> dict:
    sys.path.insert(0, os.path.join(HERE, "..", "task170"))
    import b_pair_stats as bps  # noqa: PLC0415 - read only, sha in the S2-T pin list

    bps.ARMS["A"] = {"engine": "b1", "slots": 1, "cells": [a.cell]}
    ns = argparse.Namespace(bench=a.bench, arm="A", tag=a.tag, rc=a.rc, block=a.block, pos=a.pos, order=a.order, t0=a.t0, t1=a.t1, cache_files=a.cache_files, record_only=False, dry=a.dry)
    row = bps.proc_row(ns)
    c = (row.get("cells") or {}).get(a.cell) or {}
    row["kind"], row["cell"] = "process", a.cell
    row["value_ms"], row["ttft_ms"], row["itl_med_ms"], row["value_n"] = c.get("tpot_med_ms"), c.get("ttft_med_ms"), c.get("itl_med_ms"), c.get("n")
    why = list(row["stop_reasons"])
    if row.get("out_len") != a.out_len:
        why.append(f"header out_len {row.get('out_len')} != {a.out_len}")
    if row["value_ms"] is None or row["ttft_ms"] is None:
        why.append("no TPOT / TTFT value")
    recs = read_jsonl(a.bench)[0]
    meas = [r for r in recs if r.get("kind") == "request" and not r.get("warmup")]
    row["input_seq"] = [[r.get("input"), r.get("input_ids_sha256")] for r in meas]
    rec_only = None
    if a.off_ref:  # record only: where the sealed greedy leaves the V2 n=1 reference
        try:
            ref = load_off(a.off_ref, a.cell)
            rec_only = {}
            for r in meas:
                e = ref["inputs"].get(r.get("input"))
                if e is not None and r.get("failure") is None:
                    rec_only.setdefault(r["input"], []).append(first_diff(r["tokens"], e["tokens"]))
        except (OSError, ValueError, KeyError) as ex:
            rec_only = {"error": str(ex)[:200]}
    row["sealed_vs_off_first_diff_record_only"] = rec_only
    row["stop_reasons"], row["valid"] = why, not why
    return row


def proc_b(a) -> dict:
    recs, bad_lines = read_jsonl(a.bench)
    kind = lambda k: [r for r in recs if r.get("kind") == k]  # noqa: E731
    hdr, load, end = ((kind(k) or [{}])[0] for k in ("header", "load", "end"))
    why = []
    if not recs:
        why.append("no s2.jsonl records")
    if a.rc != 0:
        why.append(f"rc {a.rc}")
    if bad_lines:
        why.append(f"{bad_lines} unreadable line(s)")
    fake = bool(hdr.get("fake"))
    if recs:
        for k, want in (("cell", a.cell), ("out_len", a.out_len), ("mtp", a.expect_mtp), ("gdn", "u5v")):
            if hdr.get(k) != want:
                why.append(f"header {k} {hdr.get(k)!r} != {want!r}")
        if bool(hdr.get("dry")) != a.dry:
            why.append(f"dry record {hdr.get('dry')} but --dry {a.dry}")
        if not hdr.get("ensure"):
            why.append("ran without --ensure")
        if hdr.get("max_rounds"):
            why.append(f"--max-rounds {hdr.get('max_rounds')} (short run, not a measurement)")
        if not fake and (hdr.get("sha256") or {}).get("engine/engine.py") != SEALED_ENGINE_SHA256:
            why.append("engine.py sha is not the sealed one")
    if kind("abort"):
        why.append("abort line")
    if kind("error"):
        why.append(f"error line: {kind('error')[0].get('text', '')[:200]}")
    if recs and end.get("run_status") != "OK":
        why.append(f"end run_status {end.get('run_status')}")
    off_inputs = None
    if a.expect_mtp == "live":
        try:
            off = load_off(a.off_ref, a.cell) if a.off_ref else None
            if off is None:
                why.append("no --off-ref")
            elif off.get("out_len") != a.out_len:
                why.append(f"off reference out_len {off.get('out_len')} != {a.out_len}")
            else:
                off_inputs = off["inputs"]
            if recs and a.off_ref and (hdr.get("off_ref") or {}).get("sha256") != E3S_file_sha(a.off_ref):
                why.append("header off_ref sha256 != the file's sha256 now (the reference changed during the run)")
        except (OSError, ValueError, KeyError) as ex:
            why.append(f"off reference: {str(ex)[:160]}")
    rounds_by_req: dict = {}
    for r in kind("round"):
        rounds_by_req.setdefault(r["req_id"], []).append(r)
    reqs = kind("request")
    measured, warm = [r for r in reqs if not r.get("warmup")], [r for r in reqs if r.get("warmup")]
    if recs and (len(measured) != hdr.get("n_req") or len(warm) != hdr.get("warmup")):
        why.append(f"requests measured {len(measured)}/{hdr.get('n_req')} warm-up {len(warm)}/{hdr.get('warmup')}")
    tpot, ttft, acc_c, rej_c, ivs, drafts_ms, holes_ms = [], [], [], [], [], [], []
    n2_acc = n2_rej = n2_all = 0
    exp_drafts = exp_holes = exp_fill_rows = n_commit_acc = 0
    live = a.expect_mtp == "live"
    for r in reqs:
        rid = r["req_id"]
        rs = sorted(rounds_by_req.get(rid, []), key=lambda x: x["i"])
        if r.get("failure") is not None:
            why.append(f"request {rid} failed: {r['failure'].get('text', '')[:160]}")
            continue
        if [x["i"] for x in rs] != list(range(len(rs))) or len(rs) != r.get("rounds"):
            why.append(f"request {rid}: rounds {len(rs)} (request line {r.get('rounds')}) not in order")
            continue
        toks, times = [r["first_token"]], [r["t_first_ns"]]
        ok_chain = True
        for x in rs:
            tk = x["tokens"]
            if x["p0"] != r["prompt_len"] + len(toks) - 1 or x["remaining"] != r["out_len"] - len(toks) or x["p_next"] != x["p0"] + len(tk):
                ok_chain = False
            if not ((x["n"] == 2 and len(tk) == (2 if x["committed_accept"] else 1)) or (x["n"] == 1 and len(tk) == 1 and not x["committed_accept"])):
                ok_chain = False
            toks += tk
            times += [x["t_verify_done_ns"]] * len(tk)
        if not ok_chain:
            why.append(f"request {rid}: round positions / remaining / committed token counts are inconsistent")
        if toks != r["tokens"] or times != r["t_tok_ns"] or len(toks) != r["out_len"] or r["out_len"] != a.out_len:
            why.append(f"request {rid}: tokens / token times differ from the round records or are not out_len {a.out_len} (recomputed {len(toks)})")
            continue
        if any(t1 < t0 for t0, t1 in zip(times, times[1:])):
            why.append(f"request {rid}: token times decrease")
        if live and off_inputs is not None:
            e = off_inputs.get(r["input"])
            if e is None or e["ids_sha256"] != r["ids_sha256"] or e["prompt_len"] != r["prompt_len"]:
                why.append(f"request {rid}: input {r['input']} not in the off reference (or another ids sha)")
            elif e["tokens"] != toks:
                why.append(f"request {rid}: tokens != off reference of {r['input']} (first difference at token {first_diff(toks, e['tokens'])}), R-M1")
        exp_fill_rows += r["prompt_len"] - 1
        if live:
            exp_drafts += 1 + sum(not (x.get("mtp") or {}).get("skipped") for x in rs)
            exp_holes += sum((x.get("mtp") or {}).get("hole_row") is not None for x in rs)
        n_commit_acc += sum(bool(x["committed_accept"]) for x in rs)
        n2_all += sum(x["n"] == 2 for x in rs)
        if r.get("warmup"):
            continue
        tpot.append((times[-1] - times[0]) / (len(toks) - 1) / 1e6)
        ttft.append((r["t_first_ns"] - r["t_arr_ns"]) / 1e6)
        for j, x in enumerate(rs):
            if x["n"] != 2:
                continue
            n2_acc += bool(x["committed_accept"])
            n2_rej += not x["committed_accept"]
            m = x.get("mtp") or {}
            if live and not m.get("skipped"):
                (acc_c if x["committed_accept"] else rej_c).append((x["t_done_ns"] - x["t_start_ns"]) / 1e6)
                if m.get("draft_ns") is not None:
                    drafts_ms.append(m["draft_ns"] / 1e6)
                if m.get("hole_row") is not None and m.get("hole_ns") is not None:
                    holes_ms.append(m["hole_ns"] / 1e6)
            if j >= 1:
                ivs.append((x["t_done_ns"] - rs[j - 1]["t_done_ns"]) / 1e6)
    ends_cs, load_cs = end.get("compile_state") or {}, load.get("compile_state") or {}
    d_bench = ends_cs["cache_files"] - load_cs["cache_files"] if ends_cs.get("cache_files") is not None and load_cs.get("cache_files") is not None else None
    d_script = a.cache_files[1] - a.cache_files[0] if a.cache_files else None
    if max(abs(d_bench or 0), abs(d_script or 0)):
        why.append(f"compile cache files changed (engine count {d_bench}, script count {d_script})")
    if ends_cs.get("new_failure_entries"):
        why.append(f"{ends_cs['new_failure_entries']} new compile-failure entries")
    if ends_cs.get("engine_exceptions"):
        why.append(f"{ends_cs['engine_exceptions']} engine exceptions")
    counters = end.get("counters")
    nf, commits = find_key(counters, "nonfinite_rows"), find_key(counters, "commits")
    mt = counters.get("mtp") if isinstance(counters, dict) else None
    if nf is None and not a.dry:
        why.append("counters.nonfinite_rows missing")
    if nf:
        why.append(f"{nf} non-finite logits rows (V2Model counters)")
    acc = commits.get("accepted") if isinstance(commits, dict) else None
    if recs and (acc is None or acc != n_commit_acc):
        why.append(f"V2Model commits.accepted {acc} != committed-accept rounds {n_commit_acc}")
    if recs and live:
        if not isinstance(mt, dict):
            why.append("counters.mtp missing")
        else:
            for key, want in (("mtp_draft_calls", exp_drafts), ("hole_fills", exp_holes), ("mtp_fill_rows", exp_fill_rows)):
                if mt.get(key) != want:
                    why.append(f"counters.mtp.{key} {mt.get(key)} != {want} (recounted from the records)")
            for key in ("rope_off_violations", "nonfinite_draft_rows"):
                if mt.get(key) != 0:
                    why.append(f"counters.mtp.{key} {mt.get(key)} != 0")
    if recs and not fake:
        u5v_calls = find_key(counters, "u5v_calls")
        zero = {k: find_key(counters, k) for k in ("u5_calls", "core_join_calls", "r1s_view_rows")}
        if not (isinstance(u5v_calls, (int, float)) and u5v_calls > 0) or any(not isinstance(v, (int, float)) or v != 0 for v in zero.values()):
            why.append(f"gdn u5v but counters u5v_calls={u5v_calls} {zero} (need u5v_calls > 0 and 0 for the others)")
    shapes = end.get("shapes")
    if a.require_shapes and recs and not (isinstance(shapes, dict) and shapes.get("equal") is True):
        why.append(f"shape table (KN-025) not equal: {None if not isinstance(shapes, dict) else {k: shapes.get(k) for k in ('missing', 'extra', 'error')}}")
    value = statistics.median(tpot) if tpot else None
    if value is None:
        why.append("no TPOT value")
    a_meas = n2_acc / (n2_acc + n2_rej) if n2_acc + n2_rej else None
    return {"kind": "process", "tag": a.tag, "arm": "B", "cell": a.cell, "mtp": a.expect_mtp, "block": a.block, "pos": a.pos, "order": a.order, "rc": a.rc, "valid": not why,
            "stop_reasons": why, "value_ms": value, "value_n": len(tpot), "tpot_mean_ms": fmean(tpot), "ttft_ms": statistics.median(ttft) if ttft else None,
            "accept_rate": a_meas, "n2_acc": n2_acc, "n2_rej": n2_rej, "n2_all_requests": n2_all, "r_acc_n": len(acc_c), "r_acc_mean_ms": fmean(acc_c), "r_rej_n": len(rej_c),
            "r_rej_mean_ms": fmean(rej_c), "interval_n": len(ivs), "interval_mean_ms": fmean(ivs), "draft_mean_ms": fmean(drafts_ms), "hole_mean_ms": fmean(holes_ms),
            "input_seq": [[r["input"], r["ids_sha256"]] for r in measured], "commits_accepted": acc, "nonfinite_rows": nf, "counters": counters, "shapes": shapes,
            "cache_file_delta_engine": d_bench, "cache_file_delta_script": d_script, "cache_files_script": a.cache_files,
            "wall_s_bench": round((end["t_ns"] - hdr["t_ns"]) / 1e9, 3) if "t_ns" in end and "t_ns" in hdr else None,
            "wall_s_script": round(a.t1 - a.t0, 3) if a.t0 is not None and a.t1 is not None else None, "load_s": load.get("seconds"), "bench": a.bench}


def E3S_file_sha(path: str):
    import hashlib  # noqa: PLC0415
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cmd_proc(a) -> int:
    row = proc_a(a) if a.arm == "A" else proc_b(a)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if row["valid"] is False:
        print(f"STOP {a.tag}: " + "; ".join(row["stop_reasons"]), file=sys.stderr, flush=True)
        return 1
    return 0


# ------------------------------------------------------------------------------------------------------ statistics
def ratio_numbers(tpot_a: list[float], tpot_b: list[float]) -> dict:
    n = len(tpot_a)
    ln = [math.log(x / y) for x, y in zip(tpot_a, tpot_b)]
    sbar = statistics.fmean(ln)
    sd = statistics.stdev(ln) if n >= 2 else None
    out = {"n": n, "s_k": [x / y for x, y in zip(tpot_a, tpot_b)], "ln_s_mean": sbar, "s_ln": sd, "S_hat": math.exp(sbar), "S_star": S_STAR, "t_const": T95_11 if n == N_BLOCKS else None,
           "lower_95": None, "go": None, "miss": None, "straddle": None}
    if n == N_BLOCKS and sd is not None:
        out["lower_95"] = math.exp(sbar - T95_11 * sd / math.sqrt(N_BLOCKS))
        out["go"] = out["lower_95"] >= S_STAR
        out["miss"] = out["S_hat"] < S_STAR
        out["straddle"] = not out["go"] and not out["miss"]
    return out


def classify(num: dict, rerun: bool) -> str:
    if rerun:
        return "GO" if num["go"] else "MISS"  # the re-run value alone is representative; a second straddle is a miss
    if num["go"]:
        return "GO_RERUN"
    if num["miss"]:
        return "VARIANCE_RERUN" if num["s_ln"] > SLN_RERUN else "MISS"
    return "STRADDLE_RERUN"


def side_numbers(per: list[dict]) -> dict:
    """Reported beside the verdict (never judged): paired difference, tokens/s, S_hat(a), the round-form ratio, the TTFT guard."""
    d = [p["tpot_b"] - p["tpot_a"] for p in per]
    n = len(d)
    out = {"d_tpot_mean_ms": fmean(d), "d_tpot_sd_ms": statistics.stdev(d) if n >= 2 else None, "d_tpot_ci95_ms": None, "tpot_improved": None,
           "tokens_per_s_a": 1000 / fmean([p["tpot_a"] for p in per]), "tokens_per_s_b": 1000 / fmean([p["tpot_b"] for p in per])}
    if n == N_BLOCKS:
        h = T975_11 * out["d_tpot_sd_ms"] / math.sqrt(n)
        out["d_tpot_ci95_ms"] = [out["d_tpot_mean_ms"] - h, out["d_tpot_mean_ms"] + h]
        out["tpot_improved"] = out["d_tpot_ci95_ms"][1] < 0
    acc, rej = sum(p["n2_acc"] for p in per), sum(p["n2_rej"] for p in per)
    w = lambda k_n, k_m: (sum(p[k_n] * p[k_m] for p in per if p[k_n]) / sum(p[k_n] for p in per if p[k_n])) if any(p[k_n] for p in per) else None  # noqa: E731
    r_acc, r_rej, r_l = w("r_acc_n", "r_acc_mean_ms"), w("r_rej_n", "r_rej_mean_ms"), w("interval_n", "interval_mean_ms")
    tpot_a = fmean([p["tpot_a"] for p in per])
    a_cell = acc / (acc + rej) if acc + rej else None
    sa = lambda aa: None if None in (r_acc, r_rej) or aa is None else (1 + aa) * tpot_a / (aa * r_acc + (1 - aa) * r_rej)  # noqa: E731
    itl_a = fmean([p["itl_a"] for p in per if p["itl_a"] is not None])
    out.update({"accept_rate_cell": a_cell, "n2_acc": acc, "n2_rej": rej, "r_acc_ms": r_acc, "r_rej_ms": r_rej, "S_hat_at_a_cell": sa(a_cell), "S_hat_at_a_0.829": sa(A_CPU),
                "round_interval_mean_ms": r_l, "itl_a_mean_ms": itl_a, "round_form_ratio": None if r_l is None or not itl_a else r_l / itl_a, "round_form_max": RATIO_MAX,
                "round_form_ok": None if r_l is None or not itl_a else r_l / itl_a <= RATIO_MAX, "tpot_a_mean_ms": tpot_a,
                "draft_mean_ms": fmean([p["draft_ms"] for p in per if p["draft_ms"] is not None]), "hole_mean_ms": fmean([p["hole_ms"] for p in per if p["hole_ms"] is not None])})
    dt = [p["ttft_b"] - p["ttft_a"] for p in per if p["ttft_a"] is not None and p["ttft_b"] is not None]
    ta = fmean([p["ttft_a"] for p in per if p["ttft_a"] is not None])
    out["ttft"] = {"d_mean_ms": fmean(dt), "ttft_a_mean_ms": ta, "limit_ms": None if ta is None else TTFT_FRAC * ta, "ok": None if not dt or ta is None else fmean(dt) <= TTFT_FRAC * ta}
    return out


def cmd_stats(a) -> int:
    recs, bad_lines = read_jsonl(a.blocks)
    rows = [r for r in recs if r.get("kind") == "process"]
    stops = [r for r in recs if r.get("kind") == "stop"]
    rerun_of = None
    if a.rerun_of:
        with open(a.rerun_of, encoding="utf-8") as f:
            rerun_of = json.load(f)
        if rerun_of.get("status") not in RERUN_STATUSES:
            print(f"--rerun-of {a.rerun_of}: its status is {rerun_of.get('status')}, a re-run is only for {RERUN_STATUSES} (PREREG S2-T / R3)", file=sys.stderr)
            return 2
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
            ia, ib = b["A"].get("input_seq") or [], b["B"].get("input_seq") or []
            same = [x[0] for x in ia] == [x[0] for x in ib] and (a.dry or ia == ib)
            if not same:
                invalid.append({"tag": b["B"]["tag"], "stop_reasons": ["the two arms of the block did not serve the same input sequence (names / ids sha)"]})
                continue
            per.append({"block": k, "order": b["A"]["order"], "tpot_a": b["A"]["value_ms"], "tpot_b": b["B"]["value_ms"], "itl_a": b["A"].get("itl_med_ms"), "ttft_a": b["A"].get("ttft_ms"),
                        "ttft_b": b["B"].get("ttft_ms"), "s": b["A"]["value_ms"] / b["B"]["value_ms"], "accept_rate": b["B"]["accept_rate"], "n2_acc": b["B"]["n2_acc"],
                        "n2_rej": b["B"]["n2_rej"], "r_acc_n": b["B"]["r_acc_n"], "r_acc_mean_ms": b["B"]["r_acc_mean_ms"], "r_rej_n": b["B"]["r_rej_n"],
                        "r_rej_mean_ms": b["B"]["r_rej_mean_ms"], "interval_n": b["B"]["interval_n"], "interval_mean_ms": b["B"]["interval_mean_ms"],
                        "draft_ms": b["B"]["draft_mean_ms"], "hole_ms": b["B"]["hole_mean_ms"]})
        complete_cell = len(per) == a.expect_blocks
        any_incomplete |= not complete_cell
        num = ratio_numbers([p["tpot_a"] for p in per], [p["tpot_b"] for p in per]) if len(per) >= 2 else None
        half = len(per) // 2
        splits = None
        if per:
            lns = [math.log(p["s"]) for p in per]
            ab, ba = [math.log(p["s"]) for p in per if p["order"] == "AB"], [math.log(p["s"]) for p in per if p["order"] == "BA"]
            splits = {"first_half_ln_s": fmean(lns[:half]), "second_half_ln_s": fmean(lns[half:]), "AB_ln_s": fmean(ab), "BA_ln_s": fmean(ba), "n_AB": len(ab), "n_BA": len(ba)}
        per_cell[cell] = {"blocks": len(per), "complete": complete_cell, "numbers": num, "side": side_numbers(per) if per else None, "splits": splits, "per_block": per,
                          "arms": {"TPOT_A": desc([p["tpot_a"] for p in per]), "TPOT_B": desc([p["tpot_b"] for p in per])}}
    prim = per_cell.get(a.primary)
    if invalid or any(s.get("reason") == "invalid_process" for s in stops) or dup or bad_lines:
        status = "INVALID"
    elif prim is None or not prim["complete"] or any_incomplete or stops or prim["numbers"] is None or prim["numbers"]["go"] is None:
        status = "INCOMPLETE"
    else:
        status = classify(prim["numbers"], rerun_of is not None)
    for cell, c in per_cell.items():
        n = c["numbers"]
        c["role"] = "primary" if cell == a.primary else "record_only"
        c["would_be_status"] = classify(n, rerun_of is not None) if n and n["go"] is not None and c["complete"] else None
    first = None
    if rerun_of is not None:
        fp = rerun_of["cells"][rerun_of["primary"]]
        first = {"stats": rerun_of.get("blocks_file"), "status": rerun_of["status"], "numbers": fp["numbers"]}
    ttft_prim = (prim or {}).get("side", {}) and prim["side"]["ttft"]
    doc = {"format": "t172_s2_stats_v1", "status": status, "primary": a.primary, "rerun": rerun_of is not None, "blocks_file": os.path.abspath(a.blocks), "expect_blocks": a.expect_blocks,
           "invalid_processes": invalid, "stops": stops, "duplicate_tags": dup, "unreadable_lines": bad_lines,
           "constants": {"S_star": S_STAR, "t_0.95_11": T95_11, "t_0.975_11": T975_11, "s_ln_rerun": SLN_RERUN, "ttft_guard_frac": TTFT_FRAC, "ratio_max": RATIO_MAX, "a_cpu": A_CPU},
           "ttft_guard_violation": bool(ttft_prim and ttft_prim["ok"] is False), "cells": per_cell,
           "representative": "rerun" if rerun_of is not None else "first_run", "first_run": first,
           "rule": "S_k = TPOT_A,k / TPOT_B,k; GO iff the one-sided 95 % lower bound exp(mean ln S - 1.796 s_ln / sqrt(12)) >= 1.15; first run: GO -> GO_RERUN, S_hat < 1.15 -> MISS (VARIANCE_RERUN "
                   "when s_ln > 0.15), straddle -> STRADDLE_RERUN; the independent re-run (12 blocks, new name) is representative: lower bound >= 1.15 -> GO else MISS; TTFT guard +15 % reported only"}
    tmp = a.out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    os.replace(tmp, a.out)
    f3 = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    if doc["ttft_guard_violation"]:
        print(f"TTFT_GUARD_VIOLATION primary {a.primary}: mean(TTFT_B - TTFT_A) {f3(ttft_prim['d_mean_ms'])} ms > +15 % x {f3(ttft_prim['ttft_a_mean_ms'])} = {f3(ttft_prim['limit_ms'])} ms (reported, status unchanged)")
    for cell, c in per_cell.items():
        n, sd = c["numbers"] or {}, c["side"] or {}
        print(f"{cell} [{c['role']}] blocks {c['blocks']}/{a.expect_blocks} S_hat {f3(n.get('S_hat'))} L {f3(n.get('lower_95'))} s_ln {f3(n.get('s_ln'))} a {f3(sd.get('accept_rate_cell'))} "
              f"dTPOT {f3(sd.get('d_tpot_mean_ms'))} ms S(a_cell) {f3(sd.get('S_hat_at_a_cell'))} S(0.829) {f3(sd.get('S_hat_at_a_0.829'))} round-form {f3(sd.get('round_form_ratio'))} "
              f"-> {c['would_be_status']}")
    print(f"S2_STATUS {status} (primary {a.primary}, {'re-run' if rerun_of else 'first run'}) -> {a.out}")
    return {"INVALID": 4, "INCOMPLETE": 5}.get(status, 0)


def cmd_wall(a) -> int:
    recs = read_jsonl(a.blocks)[0]
    rows = [r for r in recs if r.get("kind") == "process"]
    cells = [c for c in a.cells.split(",") if c]
    want, got = sorted((c, arm) for c in cells for arm in "AB"), sorted((r["cell"], r["arm"]) for r in rows)
    bad = [] if got == want else [f"processes {got} != expected {want}"]
    bad += [f"{r['tag']} not valid: {r['stop_reasons']}" for r in rows if r.get("valid") is not True]
    bad += ["stop line present"] if any(r.get("kind") == "stop" for r in recs) else []
    bad += [f"{r['tag']}: no wall_s_script" for r in rows if r.get("wall_s_script") is None]
    if bad:
        print("wall: " + "; ".join(bad), file=sys.stderr)
        return 2
    print(f"{sum(r['wall_s_script'] for r in rows):.3f}")
    return 0


def cmd_short(a) -> int:
    """4-round short run of arm B (KN-025 / FAIL-031): cold (compiles) then hot (--ensure): every request ran its 4 planned rounds, tokens equal the off reference prefix, the hot process left
    the cache unchanged, no compile failure / engine exception, RSS < 24 GiB, MTP counters recounted from the records, at least one n=2 round."""
    why, out = [], {"kind": "short", "dry": a.dry, "cell": a.cell}
    try:
        off = load_off(a.off_ref, a.cell)["inputs"]
    except (OSError, ValueError, KeyError) as ex:
        off = None
        why.append(f"off reference: {str(ex)[:160]}")
    for lab, path in (("cold", a.cold), ("hot", a.hot)):
        recs, bad = read_jsonl(path)
        hdr, load, end = (next((r for r in recs if r.get("kind") == k), {}) for k in ("header", "load", "end"))
        reqs = [r for r in recs if r.get("kind") == "request"]
        rounds = [r for r in recs if r.get("kind") == "round"]
        cs0, cs1 = load.get("compile_state") or {}, end.get("compile_state") or {}
        delta = cs1["cache_files"] - cs0["cache_files"] if cs0.get("cache_files") is not None and cs1.get("cache_files") is not None else None
        hwm = (end.get("mem") or {}).get("vmhwm_kb")
        mt = (end.get("counters") or {}).get("mtp") or {}
        n_upd = sum(not (x.get("mtp") or {}).get("skipped") for x in rounds)
        out[lab] = {"bench": path, "requests": len(reqs), "rounds": len(rounds), "n2_rounds": sum(x["n"] == 2 for x in rounds), "committed_accepts": sum(bool(x["committed_accept"]) for x in rounds),
                    "hole_fills": mt.get("hole_fills"), "draft_calls": mt.get("mtp_draft_calls"), "cache_files_delta": delta, "new_failure_entries": cs1.get("new_failure_entries"),
                    "engine_exceptions": cs1.get("engine_exceptions"), "rss_hwm_gib": None if hwm is None else round(hwm / 1048576, 3), "rss_hwm_gib_rt": load.get("rss_hwm_gib"),
                    "run_status": end.get("run_status"), "load_s": load.get("seconds"), "shapes": end.get("shapes")}
        if bad or not recs:
            why.append(f"{lab}: unreadable / empty record")
        if end.get("run_status") != "OK":
            why.append(f"{lab}: run_status {end.get('run_status')}")
        if hdr.get("max_rounds") != 4 or hdr.get("mtp") != "live" or hdr.get("cell") != a.cell:
            why.append(f"{lab}: header max_rounds {hdr.get('max_rounds')} mtp {hdr.get('mtp')} cell {hdr.get('cell')}")
        if not reqs or any(r.get("failure") is not None or r.get("rounds") != 4 for r in reqs):
            why.append(f"{lab}: a request failed or did not run its 4 rounds")
        if not any(x["n"] == 2 for x in rounds):
            why.append(f"{lab}: no n=2 round ran")
        if off is not None:
            for r in reqs:
                e = off.get(r.get("input"))
                if r.get("failure") is None and (e is None or r["tokens"] != e["tokens"][:len(r["tokens"])]):
                    why.append(f"{lab}: request {r['req_id']} tokens differ from the off reference prefix (R-M1)")
        if (mt.get("mtp_draft_calls") or 0) != len(reqs) + n_upd:
            why.append(f"{lab}: counters.mtp.mtp_draft_calls {mt.get('mtp_draft_calls')} != requests + rounds with an MTP update {len(reqs) + n_upd}")
        if mt.get("rope_off_violations") not in (0, None) or mt.get("nonfinite_draft_rows") not in (0, None):
            why.append(f"{lab}: rope_off_violations {mt.get('rope_off_violations')} / nonfinite_draft_rows {mt.get('nonfinite_draft_rows')}")
        if cs1.get("new_failure_entries") or cs1.get("engine_exceptions"):
            why.append(f"{lab}: compile failures {cs1.get('new_failure_entries')} / engine exceptions {cs1.get('engine_exceptions')}")
        rss = out[lab]["rss_hwm_gib"]
        if rss is not None and rss >= RSS_MAX_GIB:
            why.append(f"{lab}: RSS high-water {rss} GiB >= {RSS_MAX_GIB}")
        if lab == "hot" and (not hdr.get("ensure") or (delta != 0 and not (a.dry and delta is None))):
            why.append(f"hot: ensure {hdr.get('ensure')}, cache file delta {delta} (must be 0)")
    out["ok"], out["reasons"] = not why, why
    print(json.dumps(out, ensure_ascii=False))
    return 0 if not why else 1


def cmd_record_off(a) -> int:
    """OFF reference of one cell from an --mtp off s2.jsonl: every non-failed request of an input must carry the same out_len tokens, >= 2 requests per input; merged into the single file
    (a cell is written once). Record only: the first divergence of the stored tokens from the sealed greedy (out/e3_greedy.json) where that file has the cell."""
    recs, bad = read_jsonl(a.bench)
    hdr, end = (next((r for r in recs if r.get("kind") == k), {}) for k in ("header", "end"))
    if bad or hdr.get("mtp") != "off" or hdr.get("cell") != a.cell or end.get("run_status") != "OK" or bool(hdr.get("dry")) != a.dry or hdr.get("max_rounds"):
        print(f"record-off: {a.bench} is not a finished --mtp off process of {a.cell} (header mtp {hdr.get('mtp')} cell {hdr.get('cell')} status {end.get('run_status')} dry {hdr.get('dry')})", file=sys.stderr)
        return 1
    inputs: dict = {}
    for r in recs:
        if r.get("kind") != "request" or r.get("failure") is not None:
            continue
        e = inputs.setdefault(r["input"], {"prompt_len": r["prompt_len"], "ids_sha256": r["ids_sha256"], "tokens": r["tokens"], "n_requests": 0})
        if (e["prompt_len"], e["ids_sha256"], e["tokens"]) != (r["prompt_len"], r["ids_sha256"], r["tokens"]):
            print(f"record-off: {a.cell} request {r['req_id']} input {r['input']}: tokens differ from the first request (V2 n=1 greedy must be reproducible)", file=sys.stderr)
            return 1
        if len(r["tokens"]) != hdr.get("out_len"):
            print(f"record-off: request {r['req_id']} has {len(r['tokens'])} tokens != out_len {hdr.get('out_len')}", file=sys.stderr)
            return 1
        e["n_requests"] += 1
    names = [x["name"] for x in hdr.get("inputs") or []]
    if not inputs or set(inputs) != set(names) or min(e["n_requests"] for e in inputs.values()) < 2:
        print(f"record-off: inputs recorded {sorted(inputs)} (requests {[e['n_requests'] for e in inputs.values()]}) must be every input of the cell {names}, each >= 2 requests", file=sys.stderr)
        return 1
    for e in inputs.values():
        e["tokens_sha256"] = E3_ids_sha(e["tokens"])
    doc = {"format": OFF_FORMAT, "cells": {}, "sources": {}}
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            doc = json.load(f)
        if doc.get("format") != OFF_FORMAT:
            print(f"record-off: {a.out} is not a {OFF_FORMAT} file", file=sys.stderr)
            return 1
    if a.cell in doc["cells"]:
        print(f"record-off: cell {a.cell} is already in {a.out} (a cell is written once; use a new file)", file=sys.stderr)
        return 1
    doc["cells"][a.cell] = {"out_len": hdr["out_len"], "inputs": inputs, "rule": "V2 n=1 greedy (topk 64 first index), EOS ignored; identical in every request of the input"}
    doc["sources"][a.cell] = {"bench": os.path.abspath(a.bench), "process_tag": hdr.get("process_tag"), "gdn": hdr.get("gdn"), "header_sha256": hdr.get("sha256")}
    sealed = None
    if a.sealed_greedy and os.path.exists(a.sealed_greedy):
        with open(a.sealed_greedy, encoding="utf-8") as f:
            sg = (json.load(f).get("cells") or {}).get(a.cell)
        if sg is not None:
            sealed = {nm: first_diff(sg["tokens"], e["tokens"]) for nm, e in inputs.items() if nm == sg.get("name")}
    doc["cells"][a.cell]["sealed_greedy_first_diff_record_only"] = sealed
    tmp = a.out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, a.out)
    print(json.dumps({"off_file": a.out, "cell": a.cell, "inputs": {n: {"n_requests": e["n_requests"], "tokens_sha256": e["tokens_sha256"]} for n, e in inputs.items()},
                      "sealed_greedy_first_diff_record_only": sealed, "sha256": E3S_file_sha(a.out)}))
    return 0


def E3_ids_sha(ids) -> str:
    import hashlib  # noqa: PLC0415
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def cmd_offcheck(a) -> int:
    try:
        c = load_off(a.off_ref, a.cell)
    except (OSError, ValueError) as ex:
        print(f"offcheck: {ex}", file=sys.stderr)
        return 2
    if c.get("out_len") != a.out_len or not c.get("inputs"):
        print(f"offcheck: cell {a.cell} out_len {c.get('out_len')} != {a.out_len} or no inputs", file=sys.stderr)
        return 2
    return 0


def cmd_inputs(a) -> int:
    """The chat-14 prompts (seqs.json: [{name, ids, gen_start}], prompt = ids[:gen_start]) as the serve_bench input class H (inputs_H.json, names H0..H13, load_ids sha rule)."""
    if os.path.exists(a.out):
        print(f"inputs: {a.out} exists (written once)", file=sys.stderr)
        return 1
    with open(a.seqs, encoding="utf-8") as f:
        seqs = json.load(f)
    import hashlib  # noqa: PLC0415
    out = []
    for j, s in enumerate(seqs):
        ids = [int(t) for t in s["ids"][:int(s["gen_start"])]]
        if not ids or min(ids) < 0:
            print(f"inputs: sequence {s.get('name')}: empty prompt or negative id", file=sys.stderr)
            return 1
        out.append({"name": f"H{j}", "source_name": s["name"], "gen_start": int(s["gen_start"]), "length": len(ids), "ids": ids,
                    "ids_sha256": hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in ids)).hexdigest()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"source": {"seqs": os.path.abspath(a.seqs), "sha256": E3S_file_sha(a.seqs)}, "note": "PREREG_slice2 S2-T inputs_chat.json as serve_bench class H (serve_bench reads inputs_<letter>.json)",
                   "sequences": out}, f)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"inputs_file": a.out, "sha256": E3S_file_sha(a.out), "n": len(out), "lengths": [x["length"] for x in out]}))
    return 0


def gen_order(seed: int) -> list[str]:
    r, o = random.Random(seed), []
    for _ in range(2):
        x = ["AB"] * 3 + ["BA"] * 3
        r.shuffle(x)
        o += x
    return o


def cmd_order(a) -> int:
    import re  # noqa: PLC0415
    with open(a.prereg, encoding="utf-8") as f:
        text = f.read()
    m = re.search(rf"^{re.escape(a.key)}:\s+((?:AB|BA)(?:\s+(?:AB|BA))*)", text, re.M)
    if not m:
        print(f"order: no line {a.key}: in {a.prereg}", file=sys.stderr)
        return 2
    o = m.group(1).split()
    if len(o) != 12 or o.count("AB") != 6 or o[:6].count("AB") != 3:
        print(f"order: {a.key} is not 12 blocks with 6 AB / 6 BA and 3 / 3 per half: {o}", file=sys.stderr)
        return 2
    if a.key in SEED_OF and o != gen_order(SEED_OF[a.key]):
        print(f"order: {a.key} differs from random.Random({SEED_OF[a.key]}) generator output {gen_order(SEED_OF[a.key])}", file=sys.stderr)
        return 2
    print(" ".join(o))
    return 0


# ------------------------------------------------------------------------------------------------------ selftest
def _lns(mean_s: float, sd_ln: float, n: int = 12) -> list[float]:
    base = [(-1) ** i for i in range(n)]
    sc = sd_ln / statistics.stdev(base)
    return [math.exp(math.log(mean_s) + b * sc) for b in base]  # S_k with exact geometric mean and sd of ln S


def _blocks_file(path, s_list, tpot_a=None, orders=None, invalid_at=None, stop=None, cells=("A0@1",), n_blocks=None, seq_b=None, ttft_extra=0.0):
    n = len(s_list) if n_blocks is None else n_blocks
    with open(path, "w", encoding="utf-8") as f:
        for k in range(1, n + 1):
            for cell in cells:
                ta = (tpot_a or [16.5] * n)[k - 1]
                for pos, arm in enumerate(("A", "B"), 1):
                    val = ta if arm == "A" else ta / s_list[k - 1]
                    row = {"kind": "process", "tag": f"t_b{k}_{cell}_{arm}", "arm": arm, "cell": cell, "block": k, "pos": pos, "order": (orders or ["AB"] * n)[k - 1],
                           "valid": invalid_at != (k, arm), "stop_reasons": [] if invalid_at != (k, arm) else ["selftest invalid"], "value_ms": val,
                           "input_seq": [["A0", "sha"]] if not (arm == "B" and seq_b and k in seq_b) else [list(seq_b[k])]}
                    if arm == "A":
                        row.update(itl_med_ms=16.58, ttft_ms=300.0)
                    else:
                        row.update(ttft_ms=300.0 + ttft_extra, accept_rate=0.8, n2_acc=40, n2_rej=10, r_acc_n=40, r_acc_mean_ms=18.7, r_rej_n=10, r_rej_mean_ms=17.9, interval_n=49,
                                   interval_mean_ms=18.5, draft_mean_ms=1.9, hole_mean_ms=0.2)
                    f.write(json.dumps(row) + "\n")
        if stop:
            f.write(json.dumps({"kind": "stop", "reason": stop, "block": n}) + "\n")


def _nxt(t: int, i: int) -> int:
    return (t * 31 + i + 7) % 1000


def _fake_s2(path, off_path, n_req=3, out_len=21, miss_every=4, fail_req=None, files=(10, 10), tamper_req=None, drop_round_req=None, bad_counter=None, mtp="live", cell="A0@1",
             write_off=True, accepted_off=0, shapes_equal=True, hole_off=0):
    """Synthetic s2.jsonl of a live (or off) process + its off reference file. Every field the validity rules read is consistent unless a flag breaks it."""
    L, gt = 10, 1_000_000
    toks_ref = [_nxt(3, 0)]
    for i in range(out_len - 1):
        toks_ref.append(_nxt(toks_ref[-1], i + 1))
    recs = [{"kind": "header", "cell": cell, "dry": True, "fake": True, "ensure": True, "max_rounds": 0, "n_req": n_req, "warmup": 1, "out_len": out_len, "mtp": mtp, "gdn": "u5v", "t_ns": 1_000_000_000,
             "off_ref": {"file": off_path, "sha256": None}, "inputs": [{"name": "A0"}]},
            {"kind": "load", "seconds": 1.0, "compile_state": {"cache_files": files[0], "new_failure_entries": 0, "engine_exceptions": 0}}]
    t = 5_000_000_000
    drafts = holes = acc_rounds = fill = 0
    nd = 0
    for rid, wu in [("w0", True)] + [(f"r{j}", False) for j in range(n_req)]:
        t_arr = t
        t += 20_000_000
        toks, times = [toks_ref[0]], [t]
        t_first = t
        if mtp == "live":
            t += 400_000
            drafts += 1
            nd += 1
        fill += L - 1
        i = 0
        rnds = []
        while len(toks) < out_len:
            rem = out_len - len(toks)
            n = 2 if (rem >= 2 and mtp == "live") else 1
            accepted = False
            if n == 2:
                nd += 1
                accepted = nd % miss_every != 0
            ts = t
            t += 3_000_000
            tk = list(toks_ref[len(toks):len(toks) + (2 if accepted else 1)])
            if tamper_req == rid and i == 2:
                tk[0] ^= 1  # consistent with its own rounds, but not the off reference (R-M1)
            tv = t
            skipped = rem <= 2
            m = {"draft_ns": None, "hole_ns": None, "hole_row": None, "row": None, "skipped": True}
            if mtp == "live" and not skipped:
                m = {"draft_ns": 400_000, "hole_ns": 200_000 if accepted else None, "hole_row": (L + len(toks) - 1) if accepted else None, "row": 0, "skipped": False}
                t += 400_000 + (200_000 if accepted else 0)
                drafts += 1
                holes += int(accepted)
            acc_rounds += int(accepted)
            rnds.append({"kind": "round", "req_id": rid, "warmup": wu, "i": i, "p0": L + len(toks) - 1, "n": n, "remaining": rem, "committed_accept": accepted, "accepted": accepted,
                         "tokens": list(tk), "a0": tk[0], "a1": None, "p_next": L + len(toks) - 1 + len(tk), "t_start_ns": ts, "t_verify_done_ns": tv, "t_done_ns": t,
                         "eos_in_tokens": False, "mtp": m if mtp == "live" else None})
            toks += tk
            times += [tv] * len(tk)
            i += 1
        if drop_round_req == rid:
            rnds.pop(2)
        recs += rnds
        recs.append({"kind": "request", "req_id": rid, "warmup": wu, "cell": cell, "input": "A0", "prompt_len": L, "ids_sha256": "sha", "out_len": out_len, "mtp": mtp, "tokens": toks,
                     "t_tok_ns": times, "t_arr_ns": t_arr, "first_token": toks_ref[0], "t_first_ns": t_first, "ttft_ns": t_first - t_arr, "tpot_ns": 1.0, "rounds": i,
                     "failure": None if rid != fail_req else {"type": "X", "text": "boom"}})
    cnt = {"nonfinite_rows": 0, "commits": {"accepted": acc_rounds + accepted_off, "rejected": 1}, "u5v_calls": 5, "u5_calls": 0, "core_join_calls": 0, "r1s_view_rows": 0,
           "mtp": {"mtp_draft_calls": drafts, "hole_fills": holes + hole_off, "mtp_fill_rows": fill, "rope_off_violations": 0, "nonfinite_draft_rows": 0}}
    if bad_counter:
        cnt["mtp"][bad_counter] = 7
    recs.append({"kind": "end", "run_status": "OK", "t_ns": 9_000_000_000, "compile_state": {"cache_files": files[1], "new_failure_entries": 0, "engine_exceptions": 0}, "counters": cnt,
                 "shapes": {"equal": shapes_equal, "missing": [], "extra": []}, "mem": {"vmhwm_kb": 1 << 20}})
    if write_off:
        doc = {"format": OFF_FORMAT, "cells": {cell: {"out_len": out_len, "inputs": {"A0": {"prompt_len": L, "ids_sha256": "sha", "tokens": toks_ref, "tokens_sha256": E3_ids_sha(toks_ref), "n_requests": 3}}}}}
        with open(off_path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
    sha = E3S_file_sha(off_path) if os.path.exists(off_path) else None
    recs[0]["off_ref"]["sha256"] = sha
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def selftest() -> int:
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + name + (f"  {extra}" if extra and not cond else ""))
        ok &= bool(cond)

    seen: set = set()

    def run_stats(td, name, s_list, rerun_of=None, dry=True, **kw):
        p, out = os.path.join(td, f"{name}.jsonl"), os.path.join(td, f"{name}.json")
        _blocks_file(p, s_list, **kw)
        args = ["stats", p, "--out", out] + (["--dry"] if dry else []) + (["--rerun-of", rerun_of] if rerun_of else [])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = main(args)
        doc = json.load(open(out))
        seen.add(doc["status"])
        return doc, rc, out

    with tempfile.TemporaryDirectory() as td:
        # estimator arithmetic and every first-run status
        d, rc, _ = run_stats(td, "go1", _lns(1.62, 0.06))
        nm = d["cells"]["A0@1"]["numbers"]
        check("estimator: S_hat = geometric mean, L = exp(sbar - 1.796 s/sqrt12)", abs(nm["S_hat"] - 1.62) < 1e-9 and abs(nm["lower_95"] - math.exp(math.log(1.62) - 1.796 * nm["s_ln"] / math.sqrt(12))) < 1e-12
              and abs(nm["s_ln"] - 0.06) < 1e-9, str(nm))
        check("first run L >= 1.15 -> GO_RERUN (GO needs the re-run), rc 0", d["status"] == "GO_RERUN" and rc == 0, d["status"])
        d, rc, _ = run_stats(td, "miss1", _lns(1.05, 0.06))
        check("first run S_hat < 1.15 -> MISS (no re-run)", d["status"] == "MISS" and rc == 0, d["status"])
        d, rc, _ = run_stats(td, "strad1", _lns(1.18, 0.08))
        nm = d["cells"]["A0@1"]["numbers"]
        check("first run S_hat >= 1.15 > L -> STRADDLE_RERUN", d["status"] == "STRADDLE_RERUN" and nm["S_hat"] >= 1.15 > nm["lower_95"], f"{d['status']} {nm['S_hat']} {nm['lower_95']}")
        d, rc, _ = run_stats(td, "var1", _lns(1.0, 0.2))
        check("first run MISS with s_ln > 0.15 -> VARIANCE_RERUN", d["status"] == "VARIANCE_RERUN", d["status"])
        # re-run
        _, _, first_strad = run_stats(td, "first_strad", _lns(1.18, 0.08))
        _, _, first_go = run_stats(td, "first_go", _lns(1.62, 0.06))
        _, _, first_var = run_stats(td, "first_var", _lns(1.0, 0.2))
        _, _, first_miss = run_stats(td, "first_miss", _lns(1.05, 0.06))
        for name, s, first, want in (("rerun_go", _lns(1.55, 0.05), first_go, "GO"), ("rerun_straddle_is_miss", _lns(1.18, 0.08), first_strad, "MISS"), ("rerun_miss", _lns(1.05, 0.05), first_go, "MISS"),
                                     ("rerun_sd0.2_go_no_retrigger", _lns(1.6, 0.2), first_var, "GO")):
            d, rc, _ = run_stats(td, name, s, rerun_of=first)
            check(f"re-run {name} -> {want}, representative = rerun", d["status"] == want and d["representative"] == "rerun" and rc == 0, d["status"])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc_bad = main(["stats", os.path.join(td, "go1.jsonl"), "--out", os.path.join(td, "x.json"), "--rerun-of", first_miss])
        check("re-run refused unless the first status is a *_RERUN status", rc_bad == 2)
        # INVALID / INCOMPLETE / record-only / input mismatch / TTFT guard / paired CI
        d, rc, _ = run_stats(td, "inv", _lns(1.62, 0.06), invalid_at=(5, "B"))
        check("an invalid process -> INVALID rc 4", d["status"] == "INVALID" and rc == 4)
        d, rc, _ = run_stats(td, "inc", _lns(1.62, 0.06, 8), n_blocks=8)
        check("8 blocks -> INCOMPLETE rc 5", d["status"] == "INCOMPLETE" and rc == 5)
        d, rc, _ = run_stats(td, "bud", _lns(1.62, 0.06, 6), stop="budget", n_blocks=6)
        check("budget stop -> INCOMPLETE", d["status"] == "INCOMPLETE" and rc == 5)
        d, rc, _ = run_stats(td, "seq", _lns(1.62, 0.06), seq_b={3: ("A1", "sha")})
        check("input names differ between the arms of a block -> INVALID", d["status"] == "INVALID" and rc == 4)
        d, rc, _ = run_stats(td, "seq_sha", _lns(1.62, 0.06), dry=False)
        check("same names and ids sha -> valid outside --dry", d["status"] == "GO_RERUN")
        d, rc, _ = run_stats(td, "seq_sha2", _lns(1.62, 0.06), dry=False, seq_b={3: ("A0", "other")})
        check("same name but another ids sha: INVALID outside --dry (mixed up inputs)", d["status"] == "INVALID" and rc == 4)
        d, rc, _ = run_stats(td, "multi", _lns(1.62, 0.06), cells=("A0@1", "B0@1"))
        check("second cell is record_only with its own would_be_status", d["cells"]["B0@1"]["role"] == "record_only" and d["cells"]["B0@1"]["would_be_status"] == "GO_RERUN" and d["status"] == "GO_RERUN")
        d, rc, _ = run_stats(td, "ttft", _lns(1.62, 0.06), ttft_extra=60.0)
        check("TTFT guard violation flagged, status unchanged", d["ttft_guard_violation"] is True and d["status"] == "GO_RERUN")
        d, rc, _ = run_stats(td, "ttft_ok", _lns(1.62, 0.06), ttft_extra=40.0)
        check("TTFT +40 ms (< 15 % of 300) passes the guard", d["ttft_guard_violation"] is False)
        sd = d["cells"]["A0@1"]["side"]
        check("side numbers: paired d_tpot < 0 CI upper < 0 -> tpot_improved; S(a) at a_cell uses R_acc / R_rej; round form", sd["tpot_improved"] is True and abs(sd["accept_rate_cell"] - 0.8) < 1e-9
              and abs(sd["S_hat_at_a_cell"] - (1.8 * sd["tpot_a_mean_ms"] / (0.8 * 18.7 + 0.2 * 17.9))) < 1e-9 and abs(sd["round_form_ratio"] - 18.5 / 16.58) < 1e-9, str(sd))
        # proc B from synthetic records
        off = os.path.join(td, "off.json")
        ns = lambda p, **kw: argparse.Namespace(bench=p, arm="B", cell="A0@1", tag="t", rc=0, block=1, pos=2, order="AB", t0=None, t1=None, cache_files=[10, 10], dry=True, out_len=21,  # noqa: E731
                                                off_ref=off, expect_mtp="live", require_shapes=kw.pop("rs", False), **kw)
        pth = os.path.join(td, "s2.jsonl")
        _fake_s2(pth, off)
        row = proc_b(ns(pth))
        check("proc B valid", row["valid"], str(row["stop_reasons"]))
        exp_t = statistics.median([(r["t_tok_ns"][-1] - r["t_tok_ns"][0]) / (len(r["t_tok_ns"]) - 1) / 1e6 for r in (json.loads(x) for x in open(pth, encoding="utf-8")) if r["kind"] == "request"
                                   and not r["warmup"]])
        check("proc B value = median TPOT of the measured requests, recomputed from the token times", row["value_n"] == 3 and abs(row["value_ms"] - exp_t) < 1e-9 and abs(row["value_ms"] - 1e-6) > 1e-3,
              f"{row['value_ms']} vs {exp_t}")
        check("proc B accept rate and round figures counted", 0 < row["accept_rate"] < 1 and row["r_acc_n"] > 0 and row["r_rej_n"] > 0 and row["interval_n"] > 0 and abs(row["draft_mean_ms"] - 0.4) < 1e-9)
        for label, kw, frag in (("a token differs from the off reference (R-M1)", {"tamper_req": "r1"}, "off reference"), ("a lost round", {"drop_round_req": "r1"}, "round"),
                                ("a failed request", {"fail_req": "r2"}, "failed"), ("cache file growth", {"files": (10, 11)}, "cache"), ("commits.accepted != recount", {"accepted_off": 1}, "commits.accepted"),
                                ("draft counter != recount", {"bad_counter": "mtp_draft_calls"}, "mtp_draft_calls"), ("hole fill counter != recount", {"hole_off": 2}, "hole_fills"),
                                ("rope_off violation", {"bad_counter": "rope_off_violations"}, "rope_off_violations")):
            _fake_s2(pth, off, **kw)
            row = proc_b(ns(pth))
            check(f"proc B invalid: {label}", not row["valid"] and any(frag in s for s in row["stop_reasons"]), str(row["stop_reasons"]))
        _fake_s2(pth, off, shapes_equal=False)
        check("proc B --require-shapes: unequal shape table is invalid, recorded otherwise", not proc_b(ns(pth, rs=True))["valid"] and proc_b(ns(pth))["valid"])
        _fake_s2(pth, off)
        with open(off, encoding="utf-8") as f:
            doc = json.load(f)
        doc["cells"]["A0@1"]["inputs"]["A0"]["tokens"][3] ^= 1
        with open(off, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        check("proc B invalid: off reference file changed after the header sha (and tokens differ)", not proc_b(ns(pth))["valid"])
        # record-off (greedy-check): two requests per input needed, reproducibility, cell written once
        off2 = os.path.join(td, "off2.json")
        _fake_s2(pth, off2, mtp="off", write_off=False, n_req=2)
        nr = argparse.Namespace(bench=pth, cell="A0@1", out=off2, sealed_greedy=None, dry=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            r1 = cmd_record_off(nr)
            r2 = cmd_record_off(nr)
        check("record-off writes the cell once, refuses a second write", r1 == 0 and r2 == 1)
        _fake_s2(pth, os.path.join(td, "off3.json"), mtp="off", write_off=False, n_req=0)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            r3 = cmd_record_off(argparse.Namespace(bench=pth, cell="A0@1", out=os.path.join(td, "off3.json"), sealed_greedy=None, dry=True))
        check("record-off refuses an input with a single request", r3 == 1)
        check("offcheck: cell and out_len", cmd_offcheck(argparse.Namespace(off_ref=off2, cell="A0@1", out_len=21)) == 0 and
              cmd_offcheck(argparse.Namespace(off_ref=off2, cell="A0@1", out_len=22)) == 2 and cmd_offcheck(argparse.Namespace(off_ref=off2, cell="H@1", out_len=21)) == 2)
        # short
        _fake_s2(pth, off, n_req=2, out_len=21)
        sh = os.path.join(td, "short.jsonl")
        recs = [json.loads(x) for x in open(pth, encoding="utf-8")]
        recs[0]["max_rounds"] = 4
        keep, cnt = [], {}
        for r in recs:
            if r["kind"] == "round":
                if r["i"] >= 4:
                    continue
            if r["kind"] == "request":
                r["rounds"] = 4
                r["tokens"] = r["tokens"][:1 + sum(len(x["tokens"]) for x in recs if x["kind"] == "round" and x["req_id"] == r["req_id"] and x["i"] < 4)]
            keep.append(r)
        # counters of a cut run: drafts = requests + rounds with an update
        n_upd = sum(not (r.get("mtp") or {}).get("skipped") for r in keep if r["kind"] == "round")
        n_rq = sum(r["kind"] == "request" for r in keep)
        for r in keep:
            if r["kind"] == "end":
                r["counters"]["mtp"]["mtp_draft_calls"] = n_rq + n_upd
        with open(sh, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        with contextlib.redirect_stdout(io.StringIO()) as so:
            rcs = cmd_short(argparse.Namespace(cold=sh, hot=sh, cell="A0@1", off_ref=off, dry=True))
        line = json.loads(so.getvalue())
        check("short: cold + hot of 4 rounds judged ok, tokens equal the off prefix, RSS recorded", rcs == 0 and line["ok"] and line["hot"]["rss_hwm_gib"] == 1.0, str(line["reasons"]))
        bad_recs = [dict(r) for r in keep]
        for r in bad_recs:
            if r["kind"] == "request":
                r["tokens"] = list(r["tokens"])
                r["tokens"][2] ^= 1
        shb = os.path.join(td, "shortbad.jsonl")
        with open(shb, "w", encoding="utf-8") as f:
            for r in bad_recs:
                f.write(json.dumps(r) + "\n")
        with contextlib.redirect_stdout(io.StringIO()) as so:
            rcb = cmd_short(argparse.Namespace(cold=shb, hot=shb, cell="A0@1", off_ref=off, dry=True))
        check("short: a token that differs from the off prefix is not ok", rcb == 1 and not json.loads(so.getvalue())["ok"])
        # proc A on a synthetic b1 bench.jsonl (b_pair_stats.proc_row, arm cell list set to the cell)
        try:
            ba = os.path.join(td, "bench_a.jsonl")
            nreq = 20
            hdr = {"kind": "header", "t_ns": 1, "dry": True, "args": {"engine": "b1", "slots": 1, "ensure": True, "out_len": 128, "schedule": "S1"},
                   "cells": [{"cell_id": "00_A0_C1", "entry": "A0", "C": 1, "n_req": nreq, "out_len": 128}], "env": {"furiosa_smi": {"ps_at_start": ""}}}
            recs = [hdr, {"kind": "load", "compile_state": {"cache_files": 5}}, {"kind": "cell_start", "cell_id": "00_A0_C1", "inputs": [{"name": "A0"}]}]
            t = 0
            for j in range(nreq):
                tt = [t + 20_000_000 + k * 16_000_000 for k in range(128)]
                recs.append({"kind": "request", "cell_id": "00_A0_C1", "req_id": j, "warmup": False, "failure": None, "t_arr_ns": t, "t_tok_ns": tt, "input": "A0", "input_ids_sha256": "sha",
                             "tokens": list(range(128)), "tokens_sha256": "x", "steps": {"step": list(range(127)), "active_rows": [1] * 127, "wall_ns": [1] * 127, "nonfinite": [0] * 127},
                             "nonfinite_prefill": 0})
                t = tt[-1] + 1000
            recs += [{"kind": "cell_end", "cell_id": "00_A0_C1", "attempted": nreq, "compile_state": {"cache_files": 5, "new_failure_entries": 0, "engine_exceptions": 0}},
                     {"kind": "end", "run_status": "OK", "t_ns": 2}]
            with open(ba, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            na = argparse.Namespace(bench=ba, arm="A", cell="A0@1", tag="t", rc=0, block=1, pos=1, order="AB", t0=None, t1=None, cache_files=[5, 5], dry=True, out_len=128, off_ref=None)
            rowa = proc_a(na)
            check("proc A: value = tpot_med_ms (16.0 ms), ttft carried, valid", rowa["valid"] and abs(rowa["value_ms"] - 16.0) < 1e-6 and abs(rowa["ttft_ms"] - 20.0) < 1e-6, str(rowa["stop_reasons"]))
            na.out_len = 256
            check("proc A: header out_len != expected is invalid", not proc_a(na)["valid"])
        except ImportError as ex:  # b_pair_stats lives in task170 (not shipped to a bare copy)
            check(f"proc A skipped: {ex}", False)
        # order lines of the real prereg
        pre = os.path.join(HERE, "PREREG_slice2.md")
        if os.path.exists(pre):
            for key in ("ORDER_S2_12", "ORDER_S2_12_RERUN"):
                with contextlib.redirect_stdout(io.StringIO()):
                    check(f"order {key} of PREREG_slice2.md equals the seeded generator", cmd_order(argparse.Namespace(prereg=pre, key=key)) == 0)
        else:
            check("PREREG_slice2.md next to the script (order lines)", False)
        # inputs: chat prompts as class H, load_ids sha rule
        sq = os.path.join(td, "seqs.json")
        with open(sq, "w", encoding="utf-8") as f:
            json.dump([{"name": f"c{j}", "ids": list(range(100, 130 + j)), "gen_start": 20 + j} for j in range(14)], f)
        with contextlib.redirect_stdout(io.StringIO()):
            rci = cmd_inputs(argparse.Namespace(seqs=sq, out=os.path.join(td, "in", "inputs_H.json")))
        doc = json.load(open(os.path.join(td, "in", "inputs_H.json")))
        import hashlib  # noqa: PLC0415
        check("inputs: H0..H13, prompt = ids[:gen_start], sha = run_model.load_ids rule", rci == 0 and [s["name"] for s in doc["sequences"]] == [f"H{j}" for j in range(14)]
              and doc["sequences"][3]["length"] == 23 and all(s["ids_sha256"] == hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in s["ids"])).hexdigest() for s in doc["sequences"]))
        check("every status in STATUSES was reached by a stats run above", seen == set(STATUSES), str(set(STATUSES) - seen))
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
    p.add_argument("--out-len", type=int, required=True)
    p.add_argument("--off-ref", default=None)
    p.add_argument("--expect-mtp", default="live", choices=["live", "off"])
    p.add_argument("--block", type=int, default=None)
    p.add_argument("--pos", type=int, default=None)
    p.add_argument("--order", choices=["AB", "BA"], default=None)
    p.add_argument("--t0", type=float, default=None)
    p.add_argument("--t1", type=float, default=None)
    p.add_argument("--cache-files", type=int, nargs=2, default=None, metavar=("N0", "N1"))
    p.add_argument("--require-shapes", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.set_defaults(fn=cmd_proc)
    p = sub.add_parser("stats")
    p.add_argument("blocks")
    p.add_argument("--out", required=True)
    p.add_argument("--expect-blocks", type=int, default=N_BLOCKS)
    p.add_argument("--primary", default="A0@1")
    p.add_argument("--rerun-of", default=None)
    p.add_argument("--dry", action="store_true", help="compare the input sequences of the two arms by name only (the dry arms do not share ids)")
    p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("wall")
    p.add_argument("blocks")
    p.add_argument("--cells", required=True)
    p.set_defaults(fn=cmd_wall)
    p = sub.add_parser("short")
    p.add_argument("--cold", required=True)
    p.add_argument("--hot", required=True)
    p.add_argument("--cell", required=True)
    p.add_argument("--off-ref", required=True)
    p.add_argument("--dry", action="store_true")
    p.set_defaults(fn=cmd_short)
    p = sub.add_parser("record-off")
    p.add_argument("--bench", required=True)
    p.add_argument("--cell", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sealed-greedy", default=None)
    p.add_argument("--dry", action="store_true")
    p.set_defaults(fn=cmd_record_off)
    p = sub.add_parser("offcheck")
    p.add_argument("--off-ref", required=True)
    p.add_argument("--cell", required=True)
    p.add_argument("--out-len", type=int, required=True)
    p.set_defaults(fn=cmd_offcheck)
    p = sub.add_parser("inputs")
    p.add_argument("--seqs", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_inputs)
    p = sub.add_parser("order")
    p.add_argument("--prereg", required=True)
    p.add_argument("--key", required=True)
    p.set_defaults(fn=cmd_order)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
