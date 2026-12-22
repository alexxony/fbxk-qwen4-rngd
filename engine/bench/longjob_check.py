#!/usr/bin/env python3
# Run (conductor, before submitting a long serve_bench job; CPU, < 1 s):
#   python3 longjob_check.py --plan-args "<serve_bench args of the long run>" --smoke <smoke>/bench.jsonl \
#     --arm-wall <off arm>/bench.jsonl <on arm>/bench.jsonl --blocks 3 --limit-min 120
"""Pre-submission gate for long serve_bench jobs (FAIL-069, FAIL-067). Exit 0 = pass, 2 = refused (one 'REJECT: ...' line per reason on stderr).

--smoke FILE (needs --plan-args): the smoke run of the same setup must have run with --ensure, have no failed request, no abort line, an end line with
run_status OK and a cell_end for every cell, and match the plan in engine, code_root, cache_dir, input dirs, levers file, B (--slots), out_len, dry flag
and the cell list in run order (entry and C of each cell). The plan is parsed by serve_bench.parse (the same argparse and cell list as the real run).
Request count, warm-up and soak length are not compared (a smoke is shorter by design). --engine batchA (DEC-092): the smoke must carry the 'warmup'
and 'warmup_end' lines with warmup_end.valid (same op order as its fill / itself, no new trace or program after the warm-up), and match the plan's
schedule (S1 / S2; for S2 also k, eager reset, fragments and the request file) and the TASK-109 options --split / --lite-staging / --device-reset
(a smoke header without them counts as their defaults).
--arm-wall FILE... --blocks K --limit-min M: one measured process per arm (bench.jsonl of a finished run, wall = header time_ns -> end time_ns; files
written before the header carried time_ns use the first record with time_ns). Expected job time = sum(arm wall) x K x 1.25; refused above M minutes,
refused without arm files (no estimate stands in for a measurement), refused for arm runs that are dry (unless the plan is dry), aborted or not OK.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_bench as sb  # noqa: E402 - stdlib-only at import

MARGIN = 1.25


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def norm(p):
    return os.path.normpath(p) if isinstance(p, str) else p


def check_smoke(path: str, plan) -> list[str]:
    try:
        recs = load(path)
    except (OSError, ValueError) as ex:
        return [f"smoke {path}: cannot read ({ex})"]
    hdr = next((r for r in recs if r.get("kind") == "header"), None)
    if hdr is None:
        return [f"smoke {path}: no header line"]
    args, bad = hdr.get("args") or {}, []
    if not args.get("ensure"):
        bad.append(f"smoke {path}: ran without --ensure (compile misses were allowed)")
    reqs = [r for r in recs if r.get("kind") == "request"]
    nfail = sum(r.get("failure") is not None for r in reqs)
    if not reqs:
        bad.append(f"smoke {path}: no request lines")
    if nfail:
        first = next(r["failure"]["text"][:160] for r in reqs if r.get("failure") is not None)
        bad.append(f"smoke {path}: {nfail} failed request(s) of {len(reqs)} (first: {first})")
    if any(r.get("kind") == "abort" for r in recs):
        bad.append(f"smoke {path}: abort line present")
    end = next((r for r in recs if r.get("kind") == "end"), None)
    if end is None:
        bad.append(f"smoke {path}: no end line (process died)")
    elif end.get("run_status") != "OK":
        bad.append(f"smoke {path}: end run_status {end.get('run_status')}")
    cells = hdr.get("cells") or []
    ended = {r.get("cell_id") for r in recs if r.get("kind") == "cell_end"}
    if any(c.get("cell_id") not in ended for c in cells):
        bad.append(f"smoke {path}: {sum(c.get('cell_id') not in ended for c in cells)} cell(s) without cell_end")
    want = {"engine": plan.engine, "code_root": norm(plan.code_root), "cache_dir": norm(plan.cache_dir), "input_dirs": [norm(d) for d in plan.input_dirs],
            "levers_env": norm(plan.levers_env), "slots (B)": plan.slots, "out_len": plan.out_len, "dry_schedule": plan.dry_schedule, "schedule": plan.schedule}
    have = {"engine": args.get("engine"), "code_root": norm(args.get("code_root")), "cache_dir": norm(args.get("cache_dir")),
            "input_dirs": [norm(d) for d in args.get("input_dirs") or []], "levers_env": norm(args.get("levers_env")), "slots (B)": args.get("slots"),
            "out_len": args.get("out_len"), "dry_schedule": hdr.get("dry"), "schedule": args.get("schedule", "S1")}
    if plan.schedule == "S2":
        for k in ("k", "eager_reset", "fragments"):
            want[k], have[k] = getattr(plan, k), args.get(k)
    reqs = lambda v: [norm(x) for x in (v if isinstance(v, list) else [v] if v else [])]  # noqa: E731 - list (repeatable --requests) or an older single path
    want["requests"], have["requests"] = reqs(plan.requests), reqs(args.get("requests"))
    if plan.engine == "batchA":
        for k, default in (("split", "off"), ("lite_staging", False), ("device_reset", False)):  # TASK-109 options; a smoke written before them = default
            want[k], have[k] = getattr(plan, k, default), args.get(k, default)
        wl = [r for r in recs if r.get("kind") == "warmup"]
        we = next((r for r in recs if r.get("kind") == "warmup_end"), None)
        if not wl:
            bad.append(f"smoke {path}: no warmup line (batchA warm-up not run, DEC-092)")
        elif we is None:
            bad.append(f"smoke {path}: no warmup_end line (warm-up validity not checked)")
        elif not we.get("valid"):
            bad.append(f"smoke {path}: warm-up invalid: {we.get('reasons')} (new traces {we.get('new_traces')}, new programs {we.get('new_programs')})")
    for k in want:
        if want[k] != have[k]:
            bad.append(f"smoke {path}: {k} differs: plan {want[k]!r} vs smoke {have[k]!r}")
    p_cells = [(e, c) for e, c in plan.cell_list]
    for rp in plan.requests or []:  # serve_bench.load_requests: one cell per file, entry 'requests:<file stem>', C from a closed-loop spec line else None
        stem = re.sub(r"\W", "_", os.path.splitext(os.path.basename(rp))[0])
        try:
            spec = next((x for x in load(rp) if x.get("kind") == "spec"), None) or {}
        except (OSError, ValueError):
            spec = {}
        p_cells.append((f"requests:{stem}", int(spec["C"]) if spec.get("loop") == "closed" else None))
    s_cells = [(c.get("entry"), c.get("C")) for c in cells]
    if p_cells != s_cells:
        fmt = lambda xs: ",".join(f"{e}@{c}" for e, c in xs)  # noqa: E731
        bad.append(f"smoke {path}: cell order differs: plan {fmt(p_cells)} vs smoke {fmt(s_cells)} (the same order must pass an --ensure smoke first, FAIL-069)")
    bad += [f"smoke {path}: cell {c.get('cell_id')} out_len {c.get('out_len')} != plan {plan.out_len}" for c in cells
            if c.get("out_len") is not None and c.get("out_len") != plan.out_len]
    return bad


def arm_wall(path: str, dry_ok: bool) -> tuple[dict, list[str]]:
    row = {"file": path, "start": None, "wall_s": None, "status": None, "requests": None}
    try:
        recs = load(path)
    except (OSError, ValueError) as ex:
        return row, [f"arm {path}: cannot read ({ex}); no estimate stands in for a measured arm (FAIL-067)"]
    hdr = next((r for r in recs if r.get("kind") == "header"), None)
    end = next((r for r in recs if r.get("kind") == "end"), None)
    bad = []
    if hdr is None:
        bad.append(f"arm {path}: no header line")
    elif hdr.get("dry") and not dry_ok:
        bad.append(f"arm {path}: dry (fake engine) run, not a measured arm")
    if "t_ns" in (hdr or {}):
        t0, row["start"] = hdr["t_ns"], "header"
    else:
        first = next((r for r in recs if "t_ns" in r), None)
        t0, row["start"] = (first["t_ns"], f"{first['kind']}:{first.get('name', '')}") if first else (None, None)
    if any(r.get("kind") == "abort" for r in recs):
        bad.append(f"arm {path}: abort line present (wall of an aborted run)")
    row["requests"] = sum(r.get("kind") == "request" for r in recs)
    if end is None:
        bad.append(f"arm {path}: no end line (process died), wall unknown")
    else:
        row["status"] = end.get("run_status")
        if row["status"] != "OK":
            bad.append(f"arm {path}: end run_status {row['status']}")
        if t0 is None:
            bad.append(f"arm {path}: no record with time_ns before end")
        else:
            row["wall_s"] = (end["t_ns"] - t0) / 1e9
    return row, bad


def check_time(files: list[str], blocks: int, limit_min: float, dry_ok: bool) -> list[str]:
    rows, bad = [], []
    for p in files:
        r, b = arm_wall(p, dry_ok)
        rows.append(r)
        bad += b
    print(f"{'arm':>3}  {'wall_s':>10}  {'status':<22} {'requests':>8}  {'start':<18} file")
    for i, r in enumerate(rows):
        w = f"{r['wall_s']:.1f}" if r["wall_s"] is not None else "-"
        print(f"{i:>3}  {w:>10}  {str(r['status']):<22} {str(r['requests']):>8}  {str(r['start']):<18} {r['file']}")
    if any(r["wall_s"] is None for r in rows):
        print("expected: not computed (an arm has no measured wall)")
        return bad
    s = sum(r["wall_s"] for r in rows)
    exp_min = s * blocks * MARGIN / 60
    verdict = "PASS" if exp_min <= limit_min else "REJECT"
    print(f"sum(arm wall) = {s:.1f} s; x blocks {blocks} x margin {MARGIN} = {exp_min:.1f} min; limit {limit_min:g} min -> {verdict}")
    if exp_min > limit_min:
        bad.append(f"time: expected {exp_min:.1f} min (sum arm wall {s:.1f} s x {blocks} blocks x {MARGIN}) > limit {limit_min:g} min (FAIL-067)")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan-args", default=None, help="serve_bench argument string of the long run (parsed by serve_bench.parse)")
    ap.add_argument("--smoke", default=None, help="bench.jsonl of the --ensure smoke of the same setup")
    ap.add_argument("--arm-wall", nargs="+", default=None, help="bench.jsonl of one measured process per arm")
    ap.add_argument("--blocks", type=int, default=None, help="blocks per job (each block runs every arm once)")
    ap.add_argument("--limit-min", type=float, default=None, help="job time limit in minutes")
    a = ap.parse_args(argv)
    bad, plan = [], None
    if a.plan_args is not None:
        try:
            plan = sb.parse(shlex.split(a.plan_args))
        except sb.SetupError as ex:
            bad.append(f"plan args: {ex}")
        except SystemExit:
            bad.append("plan args: serve_bench argparse refused them (see above)")
    if a.smoke is None and a.arm_wall is None and a.blocks is None and a.limit_min is None:
        bad.append("nothing to check: give --smoke with --plan-args and/or --arm-wall with --blocks and --limit-min")
    if a.smoke is not None:
        if a.plan_args is None:
            bad.append("--smoke needs --plan-args (the long run to compare against)")
        elif plan is not None:
            bad += check_smoke(a.smoke, plan)
    if a.arm_wall is not None or a.blocks is not None or a.limit_min is not None:
        if not a.arm_wall:
            bad.append("time: no --arm-wall file (measure one process per arm first; no estimate stands in for it, FAIL-067)")
        if a.blocks is None or a.blocks < 1:
            bad.append("time: --blocks >= 1 required")
        if a.limit_min is None or a.limit_min <= 0:
            bad.append("time: --limit-min > 0 required")
        if a.arm_wall and a.blocks and a.blocks >= 1 and a.limit_min and a.limit_min > 0:
            bad += check_time(a.arm_wall, a.blocks, a.limit_min, plan is not None and plan.dry_schedule)
    for b in bad:
        print(f"REJECT: {b}", file=sys.stderr)
    print("longjob_check: " + ("PASS" if not bad else f"REFUSED ({len(bad)} reason(s))"))
    return 2 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
