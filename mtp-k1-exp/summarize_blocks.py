#!/usr/bin/env python3
"""Per cell block ratios of a blocks.jsonl written by reproduce.sh (block / measure), stdlib only.

s_k = TPOT_A,k / TPOT_B,k per block and cell (TPOT = value_ms of the s2_stats.py proc line), the MTP acceptance rate of the arm-B process, and per cell the geometric mean of
s_k and the sample sd of ln s_k over the valid complete blocks. NOT A VERDICT: the pre-registered decision (S* = 1.15, one-sided 95 % bound over 12 blocks, re-run rules) is
`reproduce.sh measure` = s2_stats.py stats. Exit 0 whenever the file could be read; 1 when it is unreadable / has no process line.

usage: summarize_blocks.py <blocks.jsonl> [--json]
"""
from __future__ import annotations

import json
import math
import statistics
import sys


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    as_json = "--json" in argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    rows, stops, bad = [], [], 0
    try:
        with open(args[0], encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    bad += 1
                    continue
                (rows if r.get("kind") == "process" else stops).append(r)
    except OSError as e:
        print(f"summarize_blocks: {e}", file=sys.stderr)
        return 1
    if not rows:
        print(f"summarize_blocks: no process line in {args[0]}", file=sys.stderr)
        return 1
    by: dict[tuple, dict] = {}
    for r in rows:
        by.setdefault((r.get("cell"), r.get("block")), {})[r.get("arm")] = r
    cells = sorted({c for c, _ in by})
    doc: dict = {"not_a_verdict": True, "blocks_file": args[0], "unreadable_lines": bad, "stops": [s for s in stops if s.get("kind") == "stop"], "cells": {}}
    print("NOT A VERDICT (판정 아님): per-block ratios only. The pre-registered verdict is `reproduce.sh measure` (s2_stats.py stats).")
    for cell in cells:
        print(f"\ncell {cell}")
        print(f"  {'block':>5} {'order':>5} {'TPOT_A ms':>10} {'TPOT_B ms':>10} {'s_k=A/B':>8} {'accept':>7} {'n2 acc/rej':>11}  valid")
        per, lns = [], []
        for (c, k), b in sorted(((c, k), v) for (c, k), v in by.items() if c == cell):
            a, bb = b.get("A"), b.get("B")
            ok = bool(a and bb and a.get("valid") is True and bb.get("valid") is True and a.get("value_ms") and bb.get("value_ms"))
            s = a["value_ms"] / bb["value_ms"] if ok else None
            if s is not None:
                lns.append(math.log(s))
            acc = bb.get("accept_rate") if bb else None
            n2 = f"{bb.get('n2_acc')}/{bb.get('n2_rej')}" if bb else "-"
            f = lambda x, fmt: "-" if x is None else format(x, fmt)  # noqa: E731
            print(f"  {k:>5} {(a or bb or {}).get('order') or '-':>5} {f(a and a.get('value_ms'), '.3f'):>10} {f(bb and bb.get('value_ms'), '.3f'):>10} {f(s, '.3f'):>8} "
                  f"{f(acc, '.3f'):>7} {n2:>11}  {'yes' if ok else 'NO (arm missing or invalid)'}")
            per.append({"block": k, "order": (a or bb or {}).get("order"), "tpot_a_ms": a and a.get("value_ms"), "tpot_b_ms": bb and bb.get("value_ms"), "s": s, "accept_rate": acc, "valid": ok})
        gm = math.exp(statistics.fmean(lns)) if lns else None
        sd = statistics.stdev(lns) if len(lns) >= 2 else None
        print(f"  blocks {len(lns)}/{len(per)} valid; geometric mean s = {'-' if gm is None else format(gm, '.3f')}; sd(ln s) = {'-' if sd is None else format(sd, '.3f')} (record only)")
        doc["cells"][cell] = {"per_block": per, "geomean_s": gm, "sd_ln_s": sd}
    for s in doc["stops"]:
        print(f"\nSTOP line: {s}")
    if as_json:
        print(json.dumps(doc, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
