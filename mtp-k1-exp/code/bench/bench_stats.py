#!/usr/bin/env python3
# Run (CPU, any python3 >= 3.9, stdlib only): python3 bench_stats.py <process dir> [<process dir> ...] --out summary.json
"""TASK-107 serving statistics (DEC-089) from serve_bench.py process directories (bench.jsonl + sampler.jsonl / rss.jsonl). Pure stdlib: no torch, furiosa, numpy.

Cells of different processes are pooled when (lever config, entry, C, sampler on/off, engine.py sha256, dry) are equal. Per cell:
  section 1  TTFT_i = t_tok1 - t_arr, TPOT_i = (t_tokN - t_tok1)/(N - 1) (N >= 2), TPOT_x1_i = (t_tokN - t_tok2)/(N - 2) (N >= 3, DEC-090 section 6),
             ITL = every consecutive token gap (ITL_x1 without the first gap), E2E_i = t_tokN - t_arr, queue wait. Mean and P50 per process, then the median
             (min, max, sd) over processes; P95 / P99 over the pooled samples of every process, labelled 'P95' only when n >= 100, else
             'P95(참고, n=..)' with the maximum. Quantiles: linear interpolation (numpy default). Measured = non-warm-up requests without failure.
  section 2  window W = first measured t_arr .. last token of the last measured request; output tok/s = sum N_i / W, input tok/s = sum prompt_len / W,
             requests/s, per process then median over processes; single-request prefill tok/s = prompt_len / prefill time (separate line).
  section 4  HBM observability: mean used (sum of the devices) in the post-load window minus the idle window vs the Resident logical bytes; delta <= 0 ->
             every HBM value 'unmeasured'. Validity: any `furiosa-smi ps` entry of another pid (or unparsed pid) on the devices in a sample inside W, a
             compile-cache change or new compile failure during the cell, or --ensure off -> that process's cell is invalid and left out of the cell values.
             KV / state logical bytes by group; host VmRSS mean / peak in W, VmHWM at the cell end; SRAM 'unmeasured'.
  section 5  J = trapezoid of the summed device power over W (linear interpolation at the window ends; samples must cover W), J / output token,
             J / request, idle W = mean power of the idle window; W < 30 s -> 'reference'.
  section 6  failures by type, failure rate, 3/n bound, not-attempted requests of a process that died; max no-fail C per (lever, entry); soak trends
             (VmRSS and HBM slopes MiB/h with 95 % CI, 'no increase' only when the CI holds 0; TPOT P50 first vs last 10 % of requests).
  section 7  accuracy-set request count, token sha consistency per input (B=1 is deterministic), non-finite logits; the verdict is the judge's ('unmeasured').
  section 8  not judged here (paired same-job design, DEC-089 section 8).
  section 9  environment fields present / missing per process.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import statistics
import sys

GIB = float(1 << 30)
MIB = float(1 << 20)
N_POOL_MIN = 100
J_MIN_WINDOW_S = 30.0
UNMEASURED = "unmeasured"
UNSUPPORTED = "unsupported"
LABELS = ["closed loop, synchronous arrival, no SLO (DEC-089 section 3)", "engine process only: no HTTP / tokenizer / network time",
          "process ranges (min-max, sd) are not confidence intervals", "energy: 2 NPU cards summed, host power excluded, prefill energy attributed to output tokens"]


# ---------------------------------------------------------------------------------------------------- basic statistics
def quantile(xs, q: float):
    """Linear interpolation between order statistics (numpy.quantile default, type 7)."""
    if not xs:
        return None
    s = sorted(xs)
    h = (len(s) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def pooled_tail(xs, q: float) -> dict | None:
    """DEC-089 section 1: P95 / P99 from pooled samples; n < 100 -> reference label and the maximum."""
    if not xs:
        return None
    name = f"P{round(q * 100)}"
    n = len(xs)
    if n >= N_POOL_MIN:
        return {"label": name, "value": quantile(xs, q), "n": n}
    return {"label": f"{name}(참고, n={n})", "value": quantile(xs, q), "n": n, "max": max(xs)}


def spread(vals) -> dict | None:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else None, "n_processes": len(vals)}


# Student t quantile: copy of tools/server/harness/abab.py _betacf / betainc / t_cdf / t_quantile (stdlib; same functions as t106_abba_analyze.py).
def _betacf(a, b, x):
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    p = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - p if t > 0 else p


def t_quantile(p, df):
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ols_slope(xs, ys) -> dict | None:
    """Least squares slope with a 95 % CI (t, n - 2 df); 'no_increase' only when the CI holds 0 (DEC-089 section 6)."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a0 = my - b * mx
    sse = sum((y - a0 - b * x) ** 2 for x, y in zip(xs, ys))
    se = math.sqrt(sse / (n - 2) / sxx)
    t = t_quantile(0.975, n - 2)
    lo, hi = b - t * se, b + t * se
    return {"slope": b, "ci95": [lo, hi], "n": n, "no_increase": lo <= 0 <= hi}


def integrate(points, a: int, b: int) -> float | None:
    """Trapezoid of the piecewise-linear series points [(t_ns, value)] over [a, b] in value * s; None unless the samples cover [a, b]."""
    if not points or points[0][0] > a or points[-1][0] < b or b < a:
        return None
    ts = [p[0] for p in points]

    def val(t):
        i = bisect.bisect_left(ts, t)
        if i < len(ts) and ts[i] == t:
            return points[i][1]
        t0, v0 = points[i - 1]
        t1, v1 = points[i]
        return v0 + (v1 - v0) * (t - t0) / (t1 - t0)

    xs = [a] + [t for t in ts if a < t < b] + [b]
    ys = [val(x) for x in xs]
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1)) / 1e9


# ---------------------------------------------------------------------------------------------------- loading
def read_jsonl(path: str) -> tuple[list[dict], int]:
    out, bad = [], 0
    if not os.path.exists(path):
        return out, 0
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                bad += 1  # a line cut by a killed process
    return out, bad


def load_process(d: str) -> dict:
    recs, bad = read_jsonl(os.path.join(d, "bench.jsonl"))
    p = {"dir": os.path.abspath(d), "header": None, "marks": {}, "cells": {}, "residents": None, "load": None, "end": None, "bad_lines": bad}
    for r in recs:
        k = r["kind"]
        if k == "header":
            p["header"] = r
        elif k == "mark":
            p["marks"][r["name"]] = r
        elif k == "cell_start":
            p["cells"][r["cell_id"]] = {"start": r, "end": None, "requests": []}
        elif k == "cell_end":
            p["cells"][r["cell_id"]]["end"] = r
        elif k == "request":
            p["cells"][r["cell_id"]]["requests"].append(r)
        elif k in ("residents", "load", "end"):
            p[k] = r
    if p["header"] is None:
        raise ValueError(f"{d}: bench.jsonl has no header")
    smp, sbad = read_jsonl(os.path.join(d, "sampler.jsonl"))
    p["sampler_header"] = next((s for s in smp if s.get("kind") == "header"), None)
    p["samples"] = sorted((s for s in smp if s.get("kind") == "sample"), key=lambda s: s["t_mid_ns"])
    p["bad_lines"] += sbad
    rss, _ = read_jsonl(os.path.join(d, "rss.jsonl"))
    if rss:
        p["rss"] = [(r["t_ns"], r["vmrss_kb"]) for r in rss if r.get("vmrss_kb") is not None]
    else:
        p["rss"] = [(s["t_mid_ns"], s["watch"]["vmrss_kb"]) for s in p["samples"] if (s.get("watch") or {}).get("vmrss_kb") is not None]
    return p


def devices_of(p: dict) -> list[str]:
    return list(p["header"]["sampler"]["devices"])


def power_points(p: dict) -> list[tuple[int, float]]:
    devs = devices_of(p)
    out = []
    for s in p["samples"]:
        vals = [((s.get("dev") or {}).get(d) or {}).get("power_w") for d in devs]
        if all(v is not None for v in vals):
            out.append((s["t_mid_ns"], float(sum(vals))))
    return out


def used_points(p: dict) -> list[tuple[int, float]]:
    devs = devices_of(p)
    out = []
    for s in p["samples"]:
        vals = [((s.get("dev") or {}).get(d) or {}).get("mem_used_b") for d in devs]
        if all(v is not None for v in vals):
            out.append((s["t_mid_ns"], float(sum(vals))))
    return out


def in_win(points, a, b):
    return [v for t, v in points if a <= t <= b]


def mark_win(p: dict, a: str, b: str):
    m = p["marks"]
    if a in m and b in m:
        return m[a]["t_ns"], m[b]["t_ns"]
    return None


# ---------------------------------------------------------------------------------------------------- per request / per process cell
def req_metrics(r: dict) -> dict:
    """Times in ms. TPOT needs N >= 2, TPOT_x1 (first gap excluded) N >= 3."""
    t, ta = r["t_tok_ns"], r["t_arr_ns"]
    n = len(t)
    m = {"n": n, "wait": r["ttft_parts_ns"]["wait"] / 1e6, "ttft": None, "e2e": None, "tpot": None, "tpot_x1": None, "itl": [], "itl_x1": []}
    if n >= 1:
        m["ttft"] = (t[0] - ta) / 1e6
        m["e2e"] = (t[-1] - ta) / 1e6
    if n >= 2:
        m["tpot"] = (t[-1] - t[0]) / (n - 1) / 1e6
        m["itl"] = [(t[k + 1] - t[k]) / 1e6 for k in range(n - 1)]
    if n >= 3:
        m["tpot_x1"] = (t[-1] - t[1]) / (n - 2) / 1e6
        m["itl_x1"] = m["itl"][1:]
    return m


def measured(cell: dict) -> list[dict]:
    """Non-warm-up requests that completed all their tokens without failure (S2: out_len = the request's max_tokens; a stop token also completes it)."""
    return [r for r in cell["requests"] if not r["warmup"] and r["failure"] is None and (len(r["t_tok_ns"]) == r["out_len"] or r.get("finish_reason") == "stop")]


def window(cell: dict):
    """DEC-089 section 2: first measured arrival .. last token of the last measured request (perf_counter ns of the bench process)."""
    att = [r for r in cell["requests"] if not r["warmup"]]
    ok = measured(cell)
    if not att or not ok:
        return None
    return min(r["t_arr_ns"] for r in att), max(r["t_tok_ns"][-1] for r in ok)


def wall_offset(cell: dict):
    """time_ns - perf_counter_ns from the cell_start / cell_end pairs (mean) and their drift."""
    pairs = [x for x in (cell["start"], cell["end"]) if x]
    offs = [x["t_ns"] - x["perf_ns"] for x in pairs]
    return sum(offs) / len(offs), (offs[-1] - offs[0]) if len(offs) == 2 else None


def foreign_in(p: dict, a_ns: float, b_ns: float) -> dict:
    """ps entries in samples inside [a, b] whose pid is not this bench process (pid None counts as foreign: unknown owner)."""
    own = {p["header"]["env"]["pid"]}
    devs = set(devices_of(p))
    hits, unknown, n = [], 0, 0
    for s in p["samples"]:
        if not a_ns <= s["t_mid_ns"] <= b_ns:
            continue
        n += 1
        if s.get("ps") is None:
            unknown += 1
            continue
        for e in s["ps"]:
            if e.get("pid") in own:
                continue
            if e.get("devices") and not set(e["devices"]) & devs:
                continue
            hits.append({"t_ns": s["t_mid_ns"], "pid": e.get("pid"), "devices": e.get("devices"), "cmd": e.get("cmd")})
    return {"samples": n, "foreign": hits[:20], "foreign_n": len(hits), "ps_unparsed_samples": unknown}


def hbm_observability(p: dict) -> dict:
    """DEC-089 section 4: post-load used minus idle used (device sum) vs Resident logical bytes."""
    if not p["header"]["sampler"]["on"]:
        return {"status": UNMEASURED, "reason": "sampler off"}
    up = used_points(p)
    iw, lw = mark_win(p, "idle_start", "idle_end"), mark_win(p, "post_load_start", "post_load_end")
    if not up or not iw or not lw:
        return {"status": UNMEASURED, "reason": "no HBM samples in the idle / post-load windows"}
    idle, post = in_win(up, *iw), in_win(up, *lw)
    if not idle or not post:
        return {"status": UNMEASURED, "reason": f"samples idle={len(idle)} post_load={len(post)}"}
    i_m, p_m = statistics.fmean(idle), statistics.fmean(post)
    logical = (p["residents"] or {}).get("total")
    delta = p_m - i_m
    out = {"idle_used_gib": i_m / GIB, "post_load_used_gib": p_m / GIB, "delta_gib": delta / GIB, "resident_logical_gib": logical / GIB if logical else None,
           "delta_over_logical": delta / logical if logical else None, "samples": {"idle": len(idle), "post_load": len(post)}}
    out["status"] = "observable" if delta > 0 else UNMEASURED
    if delta <= 0:
        out["reason"] = "used did not rise after load (TASK-027 precedent): HBM values unmeasured, logical bytes only"
    return out


def process_cell(p: dict, cid: str) -> dict:
    cell = p["cells"][cid]
    hdr = p["header"]
    plan = next(c for c in hdr["cells"] if c["cell_id"] == cid)
    att = [r for r in cell["requests"] if not r["warmup"]]
    ok = measured(cell)
    ms = [req_metrics(r) for r in ok]
    w = window(cell)
    out = {"dir": p["dir"], "job": (hdr["env"].get("job") or {}).get("id"), "cell_id": cid, "complete": cell["end"] is not None, "metrics": ms,
           "requests_measured": len(ok), "attempted": len(att), "prompt_lens": sorted({r["prompt_len"] for r in att})}
    # validity
    reasons = []
    if hdr["dry"]:
        out["dry"] = True
    elif not hdr["env"]["cache"]["ensure"]:
        reasons.append("--ensure off: compile misses allowed")
    cs0, cs1 = cell["start"].get("compile_state") or {}, (cell["end"] or {}).get("compile_state") or {}
    if cs1 and ((cs0.get("cache_files") is not None and cs1.get("cache_files") != cs0.get("cache_files")) or cs1.get("new_failure_entries", 0) != cs0.get("new_failure_entries", 0)):
        reasons.append(f"compile cache / failure entries changed in the cell: {cs0} -> {cs1}")
    off, drift = wall_offset(cell)
    out["clock"] = {"offset_ns": off, "drift_ns": drift}
    out["load1"] = [cell["start"].get("load1"), (cell["end"] or {}).get("load1")]
    if w is None:
        out["window"] = None
    else:
        a, b = w
        wa, wb = a + off, b + off
        W = (b - a) / 1e9
        out["window"] = {"perf_ns": [a, b], "wall_ns": [wa, wb], "seconds": W}
        if hdr["sampler"]["on"]:
            fv = foreign_in(p, wa, wb)
            out["coresidence"] = fv
            if fv["foreign_n"]:
                reasons.append(f"{fv['foreign_n']} foreign process entries on {devices_of(p)} inside the window")
            if fv["ps_unparsed_samples"]:
                reasons.append(f"{fv['ps_unparsed_samples']} samples without a parsed ps list inside the window")
        n_tok = sum(m["n"] for m in ms)
        n_in = sum(r["prompt_len"] for r in ok)
        out["throughput"] = {"output_tok_s": n_tok / W if W > 0 else None, "input_tok_s": n_in / W if W > 0 else None,
                             "req_s": len(ok) / W if W > 0 else None, "output_tokens": n_tok, "input_tokens": n_in}
        pf = [r["prompt_len"] / (r["ttft_parts_ns"]["prefill"] / 1e9) for r in ok if r["ttft_parts_ns"].get("prefill")]
        out["throughput"]["prefill_tok_s_single_p50"] = quantile(pf, 0.5)
        # energy
        if hdr["sampler"]["on"]:
            pp = power_points(p)
            J = integrate(pp, wa, wb)
            out["energy"] = {"J": J, "J_per_output_token": J / n_tok if J is not None and n_tok else None, "J_per_request": J / len(ok) if J is not None and ok else None,
                             "mean_power_w": J / W if J is not None and W > 0 else None, "samples_in_window": len(in_win(pp, wa, wb)),
                             "reference": W < J_MIN_WINDOW_S}
            if J is None:
                out["energy"]["status"] = UNMEASURED
                out["energy"]["reason"] = "power samples do not cover the window"
        else:
            out["energy"] = {"status": UNMEASURED, "reason": "sampler off"}
        # memory
        hb = p["hbm"]
        if hb["status"] == "observable":
            up = in_win(used_points(p), wa, wb)
            out["hbm"] = {"peak_gib": max(up) / GIB, "mean_gib": statistics.fmean(up) / GIB, "samples": len(up)} if up else {"status": UNMEASURED, "reason": "no samples in window"}
        else:
            out["hbm"] = {"status": UNMEASURED, "reason": hb.get("reason")}
        rs = in_win(p["rss"], wa, wb)
        out["host_rss"] = {"vmrss_mean_mib": statistics.fmean(rs) * 1024 / MIB if rs else None, "vmrss_peak_mib": max(rs) * 1024 / MIB if rs else None,
                           "samples": len(rs), "vmhwm_end_mib": ((cell["end"] or {}).get("mem") or {}).get("vmhwm_kb", 0) * 1024 / MIB if cell["end"] else None}
        if plan.get("soak_minutes"):
            out["soak"] = soak_trend(p, ok, ms, wa, wb)
    out["valid"] = not reasons
    out["invalid_reasons"] = reasons
    # stability
    fails = [r for r in att if r["failure"] is not None]
    planned = plan["n_req"] if not plan.get("soak_minutes") else len(att)
    out["failures"] = {"attempted": len(att), "failed": len(fails), "by_type": dict_count(r["failure"]["type"] for r in fails),
                       "texts": [r["failure"]["text"][:300] for r in fails[:5]], "not_attempted": max(0, planned - len(att)) if cell["end"] is None else 0,
                       "warmup_failed": sum(1 for r in cell["requests"] if r["warmup"] and r["failure"] is not None)}
    # accuracy bookkeeping
    by_in = {}
    for r in cell["requests"]:
        if r["failure"] is None and len(r["t_tok_ns"]) == r["out_len"]:
            by_in.setdefault(r["input"], set()).add(r["tokens_sha256"])
    nf = sum((r.get("nonfinite_prefill") or 0) + sum(x or 0 for x in r["steps"]["nonfinite"]) for r in cell["requests"])
    out["accuracy"] = {"accuracy_set_requests": sum(1 for r in ok if r["accuracy_set"]), "token_sha_by_input": {k: sorted(v) for k, v in by_in.items()},
                       "nonfinite_logits": nf if hdr.get("nan_check") == "on" else UNMEASURED}
    out["ttft_parts"] = {k: [r["ttft_parts_ns"][k] / 1e6 for r in ok if r["ttft_parts_ns"].get(k) is not None]
                         for k in ("wait", "reset_U22", "prefill", "first_pick", "row_wait", "migration")}
    out["interleaved_decode"] = ([r["ttft_parts_ns"]["interleaved_decode"] for r in ok if r["ttft_parts_ns"].get("interleaved_decode") is not None]
                                 if hdr["schedule"].get("engine") == "batchA" else [])  # B=1 / batchB write a structural 0 (prefill blocks decode), not a count
    out["pick_ms"] = [x / 1e6 for r in ok for x in r["steps"].get("pick_ns") or [] if x is not None]  # batched-step picks (first pick: ttft_parts first_pick)
    out["n_tokens"] = [len(r["t_tok_ns"]) for r in ok]
    out["steps"] = {"n": sum(len(r["steps"]["wall_ns"]) for r in ok), "active_rows_max": max((max(r["steps"]["active_rows"] or [0]) for r in ok), default=None)}
    return out


def dict_count(it) -> dict:
    d = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return d


def soak_trend(p: dict, ok: list[dict], ms: list[dict], wa: float, wb: float) -> dict:
    rs = [(t, v) for t, v in p["rss"] if wa <= t <= wb]
    rss = ols_slope([(t - wa) / 3.6e12 for t, _ in rs], [v * 1024 / MIB for _, v in rs])
    hb = None
    if p["hbm"]["status"] == "observable":
        up = [(t, v) for t, v in used_points(p) if wa <= t <= wb]
        hb = ols_slope([(t - wa) / 3.6e12 for t, _ in up], [v / MIB for _, v in up])
    order = sorted(range(len(ok)), key=lambda i: ok[i]["t_arr_ns"])
    k = max(1, round(0.1 * len(order)))
    first = [ms[i]["tpot"] for i in order[:k] if ms[i]["tpot"] is not None]
    last = [ms[i]["tpot"] for i in order[-k:] if ms[i]["tpot"] is not None]
    f50, l50 = quantile(first, 0.5), quantile(last, 0.5)
    return {"window_s": (wb - wa) / 1e9, "shorter_than_60min": (wb - wa) / 1e9 < 3600, "rss_slope_mib_per_h": rss,
            "hbm_slope_mib_per_h": hb if hb is not None else UNMEASURED, "tpot_p50_first10_ms": f50, "tpot_p50_last10_ms": l50,
            "tpot_p50_diff_ms": (l50 - f50) if f50 is not None and l50 is not None else None}


# ---------------------------------------------------------------------------------------------------- cells across processes
def cell_key(p: dict, plan: dict) -> str:
    h = p["header"]
    sha = (h["env"]["code"].get("engine_py_sha256") or "none")[:12]
    sc = h["schedule"]
    sched = sc["policy"] + (f"/slots{sc['slots']}" if sc.get("slots") is not None else "")
    ol = plan.get("open_loop")
    olk = f"|open_loop lam={ol.get('lambda')} file={(ol.get('sha256') or 'none')[:12]}" if ol else ""
    return f"{plan['lever_config']}|{plan['entry']}|C{plan['C']}|{sched}|sampler={'on' if h['sampler']['on'] else 'off'}|eng={sha}|{'dry' if h['dry'] else 'npu'}{olk}"


def lat_block(pcs: list[dict], name: str) -> dict:
    """Mean / P50 per process -> median over processes; P95 / P99 pooled."""
    per_mean, per_p50, pooled = [], [], []
    for pc in pcs:
        if name in ("itl", "itl_x1"):
            xs = [x for m in pc["metrics"] for x in m[name]]
        else:
            xs = [m[name] for m in pc["metrics"] if m[name] is not None]
        if xs:
            per_mean.append(statistics.fmean(xs))
            per_p50.append(quantile(xs, 0.5))
            pooled += xs
    if not pooled:
        return {"status": UNMEASURED, "reason": "no measured samples"}
    return {"unit": "ms", "mean": spread(per_mean), "p50": spread(per_p50), "p95": pooled_tail(pooled, 0.95), "p99": pooled_tail(pooled, 0.99), "n_pooled": len(pooled),
            "max": max(pooled)}


def replication(pcs: list[dict], plen: int, C: int) -> dict:
    jobs = {pc["job"] or "unknown" for pc in pcs}
    rep = plen in (4096, 32640) and C in (1, 8)
    need_p, need_j = (6, 2) if rep else (3, 1)
    return {"n_processes": len(pcs), "n_jobs": len(jobs), "jobs": sorted(jobs), "representative_cell": rep, "required_processes": need_p,
            "required_jobs": need_j, "ok": len(pcs) >= need_p and len(jobs) >= need_j}


def aggregate_cell(key: str, items: list[tuple[dict, dict, dict]]) -> dict:
    """items: (process, plan, process_cell)."""
    p0, plan, _ = items[0]
    pcs_all = [pc for _, _, pc in items]
    pcs = [pc for pc in pcs_all if pc["valid"]]
    plens = sorted({x for pc in pcs_all for x in pc["prompt_lens"]})
    plen = plens[-1] if plens else None
    out = {"entry": plan["entry"], "C": plan["C"], "lever_config": plan["lever_config"], "prompt_lens": plens, "out_len": plan["out_len"],
           "schedule": p0["header"]["schedule"], "n_req_rule": plan["n_req_rule"], "warmup": plan["warmup"],
           "inputs_distinct_in_flight": plan["inputs_distinct_in_flight"], "dry": p0["header"]["dry"]}
    inval = [{"dir": pc["dir"], "reasons": pc["invalid_reasons"]} for pc in pcs_all if not pc["valid"]]
    out["validity"] = {"valid_processes": len(pcs), "invalid_processes": inval,
                       "status": "dry (not a measurement)" if out["dry"] else ("valid" if not inval else f"invalid: {len(inval)} of {len(pcs_all)} processes (re-measure; their values are left out)")}
    out["replication"] = replication(pcs, plen or 0, plan["C"])
    out["processes"] = [{"dir": pc["dir"], "job": pc["job"], "valid": pc["valid"], "window_s": (pc.get("window") or {}).get("seconds"),
                         "output_tok_s": (pc.get("throughput") or {}).get("output_tok_s"), "J": (pc.get("energy") or {}).get("J"),
                         "requests_measured": pc.get("requests_measured", 0), "clock_drift_ns": (pc.get("clock") or {}).get("drift_ns"),
                         "load1_start_end": pc.get("load1")} for pc in pcs_all]
    if not pcs:
        out["status"] = "invalid"
        return out | {"failures": failures_block(pcs_all)}
    lat = {n: lat_block(pcs, n) for n in ("ttft", "tpot", "tpot_x1", "itl", "itl_x1", "e2e", "wait")}
    lat["tpot_definition"] = "(t_tokN - t_tok1)/(N - 1); tpot_x1 = (t_tokN - t_tok2)/(N - 2) (DEC-090 section 6)"
    lat["ttft_parts_p50_ms"] = {k: quantile([x for pc in pcs for x in pc["ttft_parts"][k]], 0.5) for k in ("wait", "reset_U22", "prefill", "first_pick")}
    rw = [x for pc in pcs for x in pc["ttft_parts"]["row_wait"]]
    mig = [x for pc in pcs for x in pc["ttft_parts"].get("migration", [])]
    inter = [x for pc in pcs for x in pc.get("interleaved_decode", [])]
    lat["ttft_parts_p50_ms"].update({"row_wait": quantile(rw, 0.5) if rw else UNSUPPORTED + " (B=1)", "interleaved_decode": quantile(inter, 0.5) if inter else 0,
                                     "migration": quantile(mig, 0.5) if mig else UNSUPPORTED + " (DEC-090 alternative A only)"})
    lat["migration_ms"] = {"p50": quantile(mig, 0.5), "p99": pooled_tail(mig, 0.99), "max": max(mig), "n": len(mig),
                           "note": "host perf_counter around the migration calls (no device sync)"} if mig else UNSUPPORTED + " (DEC-090 alternative A only)"
    lat["interleaved_decode"] = {"mean": statistics.fmean(inter), "p50": quantile(inter, 0.5), "max": max(inter), "n": len(inter),
                                 "unit": "batched steps between admission start and token 1 (measured)"} if inter else 0
    pk = [x for pc in pcs for x in pc.get("pick_ms", [])]
    lat["pick_ms"] = {"p50": quantile(pk, 0.5), "p99": pooled_tail(pk, 0.99), "max": max(pk), "n": len(pk),
                      "unit": "ms; S1 (serve_cohort_a): step end -> this row's pick (earlier rows' picks of the step included); S2: this row's own pick"
                      if p0["header"]["schedule"].get("policy", "").startswith(("S1", "S2")) else "ms"} if pk else UNMEASURED + " (no per-row pick time recorded)"
    lat["itl_max_ms"] = lat["itl"].get("max")
    out["latency"] = lat
    tp = [pc["throughput"] for pc in pcs if pc.get("throughput")]
    W = [pc["window"]["seconds"] for pc in pcs if pc.get("window")]
    out["throughput"] = {"window_s": spread(W), "output_tok_s": spread([t["output_tok_s"] for t in tp]), "input_tok_s": spread([t["input_tok_s"] for t in tp]),
                         "req_s": spread([t["req_s"] for t in tp]), "prefill_tok_s_single": spread([t["prefill_tok_s_single_p50"] for t in tp]),
                         "note": "input and output throughput are separate (not summed); B=1 serial: C>1 adds queue wait only"}
    ntok = [x for pc in pcs for x in pc.get("n_tokens", [])]
    if ntok and min(ntok) != max(ntok):  # variable output length (S2 request file): same sum N / W definition, lengths recorded
        out["throughput"]["variable_length"] = {"output_tokens_per_request": {"mean": statistics.fmean(ntok), "min": min(ntok), "max": max(ntok), "n": len(ntok)},
                                                "note": "output tok/s = sum N_i / W over measured requests (DEC-089 section 2) with N_i = the request's own length"}
    if plan.get("open_loop"):
        out["open_loop"] = {k: plan["open_loop"].get(k) for k in ("lambda", "file", "sha256", "n", "max_tokens")}
    en = [pc["energy"] for pc in pcs if pc.get("energy")]
    enm = [e for e in en if e.get("J") is not None]
    if enm:
        out["energy"] = {"J": spread([e["J"] for e in enm]), "J_per_output_token": spread([e["J_per_output_token"] for e in enm]),
                         "J_per_request": spread([e["J_per_request"] for e in enm]), "mean_power_w": spread([e["mean_power_w"] for e in enm]),
                         "reference": any(e["reference"] for e in enm), "label": ("참고 (window < 30 s) " if any(e["reference"] for e in enm) else "") +
                         f"2 NPU cards summed, host power excluded, L_in={plens}, L_out={plan['out_len']}", "processes_unmeasured": len(en) - len(enm)}
    else:
        out["energy"] = {"status": UNMEASURED, "reasons": sorted({e.get("reason", "") for e in en})}
    hb = [pc["hbm"] for pc in pcs if pc.get("hbm")]
    hbm = [h for h in hb if "peak_gib" in h]
    out["memory"] = {"hbm": {"peak_gib": spread([h["peak_gib"] for h in hbm]), "mean_gib": spread([h["mean_gib"] for h in hbm])} if hbm else
                     {"status": UNMEASURED, "reasons": sorted({h.get("reason") or "" for h in hb})},
                     "state_logical_bytes": p0["residents"]["bytes"] if p0.get("residents") else UNMEASURED,
                     "state_note": "fixed-capacity preallocation, independent of the input length; B=1: one request slot",
                     "host_rss": {"vmrss_mean_mib": spread([pc["host_rss"]["vmrss_mean_mib"] for pc in pcs if pc.get("host_rss")]),
                                  "vmrss_peak_mib": spread([pc["host_rss"]["vmrss_peak_mib"] for pc in pcs if pc.get("host_rss")]),
                                  "vmhwm_end_mib": spread([pc["host_rss"]["vmhwm_end_mib"] for pc in pcs if pc.get("host_rss")])},
                     "sram": UNMEASURED}
    out["failures"] = failures_block(pcs_all)
    shas = {}
    for pc in pcs_all:
        for k, v in pc["accuracy"]["token_sha_by_input"].items():
            shas.setdefault(k, set()).update(v)
    nfs = [pc["accuracy"]["nonfinite_logits"] for pc in pcs_all]
    out["accuracy"] = {"accuracy_set_requests": sum(pc["accuracy"]["accuracy_set_requests"] for pc in pcs),
                       "token_sha_consistent": {k: len(v) == 1 for k, v in shas.items()},
                       "nonfinite_logits": UNMEASURED if UNMEASURED in nfs else sum(nfs),
                       "verdict": UNMEASURED + ": judge p5 rule vs CPU reference on accuracy-set inputs (DEC-089 section 7, DEC-090 section 7)"}
    soaks = [pc["soak"] for pc in pcs if pc.get("soak")]
    if soaks:
        out["soak"] = soaks
    out["comparison"] = UNSUPPORTED + " here: improvement claims only from the paired same-job design with a preregistered MDE (DEC-089 section 8)"
    out["status"] = "ok"
    return out


def failures_block(pcs: list[dict]) -> dict:
    att = sum(pc["failures"]["attempted"] for pc in pcs)
    fl = sum(pc["failures"]["failed"] for pc in pcs)
    na = sum(pc["failures"]["not_attempted"] for pc in pcs)
    by = {}
    for pc in pcs:
        for k, v in pc["failures"]["by_type"].items():
            by[k] = by.get(k, 0) + v
    return {"attempted": att, "failed": fl, "by_type": by, "not_attempted": na, "failure_rate": fl / att if att else None,
            "upper95_rule_of_three": (3 / att if att else None) if fl == 0 else None, "stable": all(pc["complete"] for pc in pcs) and na == 0,
            "texts": [t for pc in pcs for t in pc["failures"]["texts"]][:5], "warmup_failed": sum(pc["failures"]["warmup_failed"] for pc in pcs)}


def max_no_fail(cells: dict) -> dict:
    """DEC-089 section 6: per (lever, entry, sampler, engine, dry) the largest C with every C <= it failure-free and stable in all processes."""
    groups = {}
    for key, c in cells.items():
        parts = key.split("|")
        g = "|".join(parts[:2] + parts[3:])
        groups.setdefault(g, []).append(c)
    out = {}
    for g, cs in groups.items():
        cs = sorted(cs, key=lambda c: c["C"])
        best = None
        for c in cs:
            f = c["failures"]
            if f["failed"] == 0 and f["stable"] and f["attempted"] > 0:
                best = c["C"]
            else:
                break
        tested = [c["C"] for c in cs]
        val = (f">={best}" if best == 8 else best) if best is not None else 0
        n = sum(c["failures"]["attempted"] for c in cs if best is not None and c["C"] <= best)
        out[g] = {"max_no_fail_C": val, "C_tested": tested, "grid_complete": tested == [1, 2, 4, 8], "attempts": n, "upper95_rule_of_three": 3 / n if n else None,
                  "note": "B=1 serial engine: not a capacity metric (only queue wait grows)" if all(c["schedule"]["policy"] == "B1_serial_fifo" for c in cs) else ""}
    return out


ENV_FIELDS = [("furiosa_smi", "devices / firmware (furiosa-smi info, --version)"), ("packages", "SDK / runtime packages"), ("python", "python"),
              ("driver", "driver"), ("host", "host CPU / cores / RAM / kernel"), ("job", "job (rss cap via meta)"), ("model", "model snapshot / sha"),
              ("code", "engine commit / engine.py sha256 / bench sha"), ("levers", "levers T105_ / T106_ + T106_CS_SITES"), ("cache", "compile cache"),
              ("inputs", "inputs sha"), ("tol", "tol sha"), ("golden_manifest", "golden sha"), ("utc", "UTC")]


def env_check(p: dict) -> dict:
    env = p["header"]["env"]
    out = {}
    for k, desc in ENV_FIELDS:
        v = env.get(k)
        out[desc] = "present" if v not in (None, {}, "") else UNMEASURED
    out["torch"] = "present" if (env.get("packages") or {}).get("torch") else UNMEASURED
    out["job rss cap"] = "present" if ((env.get("job") or {}).get("meta") or {}).get("rss_cap_kb") else UNMEASURED
    out["engine.py sha256"] = env["code"].get("engine_py_sha256") or UNMEASURED
    out["git commit"] = env["code"].get("git_commit")
    has_temp = any(((s.get("dev") or {}).get(d) or {}).get("temp_c") is not None for s in p["samples"][:5] for d in devices_of(p))
    out["device temperature / clock (sampler)"] = "present" if has_temp else UNMEASURED
    out["co-resident processes (furiosa-smi ps)"] = "present" if p["samples"] and any(s.get("ps") is not None for s in p["samples"]) else UNMEASURED
    out["schedule policy"] = p["header"]["schedule"]
    return out


def idle_power(p: dict) -> dict:
    iw = mark_win(p, "idle_start", "idle_end")
    if not p["header"]["sampler"]["on"] or not iw:
        return {"status": UNMEASURED}
    J = integrate(power_points(p), *iw)
    d = (iw[1] - iw[0]) / 1e9
    if J is None or d <= 0:
        return {"status": UNMEASURED, "reason": "power samples do not cover the idle window"}
    return {"mean_w": J / d, "seconds": d, "reference": d < J_MIN_WINDOW_S}


def summarize(dirs: list[str]) -> dict:
    procs = [load_process(d) for d in dirs]
    groups, plist = {}, []
    for p in procs:
        p["hbm"] = hbm_observability(p)
        planned = {c["cell_id"]: c for c in p["header"]["cells"]}
        for cid in p["cells"]:
            pc = process_cell(p, cid)
            groups.setdefault(cell_key(p, planned[cid]), []).append((p, planned[cid], pc))
        not_started = [cid for cid in planned if cid not in p["cells"]]
        for cid in not_started:  # process died before the cell: every planned request is not attempted (DEC-089 section 6)
            stub = {"dir": p["dir"], "job": (p["header"]["env"].get("job") or {}).get("id"), "cell_id": cid, "complete": False, "valid": False,
                    "invalid_reasons": ["cell not started (process ended before it)"], "prompt_lens": [],
                    "failures": {"attempted": 0, "failed": 0, "by_type": {}, "texts": [], "not_attempted": planned[cid]["n_req"], "warmup_failed": 0},
                    "accuracy": {"accuracy_set_requests": 0, "token_sha_by_input": {}, "nonfinite_logits": 0}}
            groups.setdefault(cell_key(p, planned[cid]), []).append((p, planned[cid], stub))
        plist.append({"dir": p["dir"], "pid": p["header"]["env"]["pid"], "job": (p["header"]["env"].get("job") or {}).get("id"), "dry": p["header"]["dry"],
                      "sampler_on": p["header"]["sampler"]["on"],
                      "lever_config": p["header"]["env"]["levers"]["config"], "run_status": (p["end"] or {}).get("run_status", "no end line (process died)"),
                      "cells_not_started": not_started, "hbm_observability": p["hbm"], "idle_power": idle_power(p), "residents": p["residents"],
                      "environment": env_check(p), "bad_lines": p["bad_lines"]})
    cells = {key: aggregate_cell(key, items) for key, items in groups.items()}
    soak = [c["soak"] for c in cells.values() if c.get("soak")]
    doc = {"format": "qwen4_serve_bench_summary_v1", "labels": LABELS, "processes": plist, "cells": cells, "max_no_fail_C": max_no_fail(cells),
           "soak": soak if soak else {"status": UNMEASURED, "reason": "no --soak-minutes cell"}, "sampler_aa": sampler_aa(cells),
           "sram": UNMEASURED + " (no means found, DEC-089 section 0)",
           "comparison": UNSUPPORTED + " here (DEC-089 section 8: paired same-job blocks, n >= 12, preregistered MDE)"}
    doc["coverage"] = coverage(doc)
    return doc


def sampler_aa(cells: dict) -> dict:
    """DEC-089 section 5: TPOT P50 of the same cell with the sampler on and off (record only)."""
    out = {}
    for key, c in cells.items():
        if "|sampler=on|" not in key:
            continue
        other = cells.get(key.replace("|sampler=on|", "|sampler=off|"))
        if other and c.get("latency") and other.get("latency"):
            g = key.replace("|sampler=on", "")
            out[g] = {"tpot_p50_on": (c["latency"]["tpot"].get("p50") or {}).get("median"), "tpot_p50_off": (other["latency"]["tpot"].get("p50") or {}).get("median")}
    return out or {"status": UNMEASURED, "reason": "no cell measured with the sampler both on and off"}


def coverage(doc: dict) -> dict:
    """Every DEC-089 item -> 'measured' / 'unmeasured' / 'unsupported' / 'not judged here', derived from the summary contents."""
    cs = [c for c in doc["cells"].values() if c.get("status") == "ok"]

    def have(f) -> str:
        return "measured" if any(f(c) for c in cs) else UNMEASURED

    hb_obs = any(p["hbm_observability"].get("status") == "observable" for p in doc["processes"])
    return {
        "1 TTFT / TPOT / ITL / E2E / queue wait": have(lambda c: c["latency"]["tpot"].get("p50") is not None),
        "1 TPOT first gap excluded (DEC-090 6)": have(lambda c: c["latency"]["tpot_x1"].get("p50") is not None),
        "1 P95 / P99 pooled (n >= 100 rule)": have(lambda c: c["latency"]["tpot"].get("p95") is not None),
        "1 TTFT parts wait / reset / prefill / first pick": have(lambda c: c["latency"]["ttft_parts_p50_ms"]["prefill"] is not None),
        "1 TTFT parts row wait / migration (DEC-090 6)": ("measured" if any(isinstance(c["latency"]["ttft_parts_p50_ms"]["migration"], (int, float)) for c in cs)
                                                          else UNSUPPORTED + " (B=1 serial)"),
        "1 interleaved decode steps / per-row pick time (DEC-092 5)": have(lambda c: isinstance(c["latency"]["interleaved_decode"], dict)),
        "2 output / input tok/s, req/s, window W": have(lambda c: c["throughput"]["output_tok_s"] is not None),
        "2 single-request prefill tok/s": have(lambda c: c["throughput"]["prefill_tok_s_single"] is not None),
        "3 batch decode": UNSUPPORTED + " (serial)",
        "3 replication (>= 3 processes; representative >= 6 / 2 jobs)": "ok" if cs and all(c["replication"]["ok"] for c in cs) else "insufficient",
        "4 HBM idle / after load": "measured" if hb_obs else UNMEASURED,
        "4 HBM peak / mean per cell": have(lambda c: "peak_gib" in c["memory"]["hbm"]),
        "4 validity (furiosa-smi ps in window)": "checked" if any(p["sampler_on"] for p in doc["processes"]) else UNMEASURED + " (sampler off)",
        "4 KV / state logical bytes": have(lambda c: isinstance(c["memory"]["state_logical_bytes"], dict)),
        "4 host VmRSS mean / peak, VmHWM": have(lambda c: (c["memory"]["host_rss"]["vmrss_peak_mib"] or {}).get("median") is not None),
        "4 SRAM": UNMEASURED,
        "5 J, J / output token, J / request": have(lambda c: "J" in c["energy"]),
        "5 idle W": "measured" if any("mean_w" in p["idle_power"] for p in doc["processes"]) else UNMEASURED,
        "5 sampler on / off TPOT A/A": "measured" if "status" not in doc["sampler_aa"] else UNMEASURED,
        "6 failures / failure rate / 3/n": "measured" if doc["cells"] else UNMEASURED,
        "6 max no-fail C": "measured (B=1 serial: not a capacity metric)" if doc["max_no_fail_C"] else UNMEASURED,
        "6 soak 60 min slopes": "measured" if isinstance(doc["soak"], list) else UNMEASURED,
        "7 accuracy verdict": UNMEASURED + " (judge, CPU reference)",
        "7 16K / 32K": "uncertified (serve_bench refuses until CERTIFIED_MAX_TOKENS is raised)",
        "8 before / after improvement": "not judged here",
        "9 environment": "per process, see processes[].environment",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None, help="summary JSON (default stdout)")
    a = ap.parse_args(argv)
    doc = summarize(a.dirs)
    txt = json.dumps(doc, ensure_ascii=False, indent=1, default=str)
    if a.out:
        tmp = a.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        os.replace(tmp, a.out)
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
