# Run (server, CPU only, < 1 min; the conductor runs it ONCE, before the first 16K / 32K NPU run, DEC-091 section 8 a-b):
#   /root/ksh/env/conda_torch2606b0/bin/python /root/ksh/handoff/serving/task107/cert/make_tol_long.py
#   -> /root/ksh/handoff/serving/task107/out/tol_long_qwen4_dec091.json; prints its sha256 and frozen_utc for the PREREG.
"""TASK-107 DEC-091 frozen tolerance file for the 16K / 32K certification (tol_long_qwen4_dec091.json).

Contents:
  p5_model  copied unchanged from the TASK-103 tol (tol_qwen4_35b_a3b_fp8.json, sha256 pinned): margin_m 3.5 and its rule / source / limitation.
  basis     golden_long v1 (chunk 1024) / v2 (chunk 512) / v3 (chunk 768, null measurement only) manifest paths + sha256, inputs manifest sha256,
            sha256 of out/dec091_pre_7ab.json / 7c / 7de, sha256 of golden/judge_long.py (the judge refuses to run when its own sha differs).
  long_rule DEC-091 section 2-4: constrained = v1 argmax == v2 argmax and both margins > m; per class V_c <= k_c with k_c = smallest k with
            P(Poisson(f * r_hat * B_c) > k) <= 0.05, f = 2, r_hat = violations / constrained over the 7d null runs, B_c = v1 / v2 consensus
            constrained count (7de, v3 as the tested path); k16 = 2, k32 = 3 (recomputed here and required to equal the DEC values).
  frozen_utc time of writing; first 16K / 32K NPU run must start after it (section 8 b; run_long_cert.py and judge_long.py refuse otherwise).
Checks before writing (any mismatch: exit 2, nothing written): sha256 prefixes of the manifests / inputs manifest equal the DEC-091 values, src tol sha256,
p5_model margin_m == 3.5, r_hat == 3 / 137,988, B16 == 17,577, B32 == 28,397, k16 == 2, k32 == 3, and (unless --no-golden-check) the constrained counts
recomputed from the v1 / v2 final.pt files (all T rows, like dec091_pre_7c both_constrained) equal B16 / B32. The output file is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge_long as J  # noqa: E402

T107 = "/root/ksh/handoff/serving/task107"
GL = "/root/.cache/huggingface/ksh/t107"
SRC_TOL_SHA = "6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931"
PIN_PREFIX = {"golden_long_v1": "f561f20f", "golden_long_v2": "cdd7dc63", "golden_long_v3": "d52eac57", "inputs_manifest": "e15075ef"}
DEC = {"m": 3.5, "f": 2.0, "alpha": 0.05, "r_num": 3, "r_den": 137988, "B": {"16K": 17577, "32K": 28397}, "k": {"16K": 2, "32K": 3}}
CLASSES = {"16K": {"inputs": ["C0", "C1"], "length": 16384}, "32K": {"inputs": ["D0", "D1"], "length": 32640}}
NULL_KEYS = ("v1_vs_v2+v3_16K", "v1_vs_v2+v3_32K", "v2_vs_v1+v3_16K", "v2_vs_v1+v3_32K", "v3_vs_v1+v2_16K", "v3_vs_v1+v2_32K")


class Abort(Exception):
    pass


def golden_counts(v1_manifest: str, v2_manifest: str, sha1: str, sha2: str, m: float) -> dict:
    """Constrained counts from the reference files themselves (all T rows and scored rows 0..T-2), per input and class."""
    g1, g2 = J.Golden(v1_manifest, sha1, "golden_long_v1"), J.Golden(v2_manifest, sha2, "golden_long_v2")
    out = {}
    for c, spec in CLASSES.items():
        per = {}
        for n in spec["inputs"]:
            a, b = g1.final(n), g2.final(n)
            if a["top_val"].shape[0] != spec["length"] or b["top_val"].shape[0] != spec["length"]:
                raise Abort(f"{n}: golden rows {a['top_val'].shape[0]} / {b['top_val'].shape[0]} != {spec['length']}")
            cons = J.constrained_mask(a["top_val"], a["top_idx"], b["top_val"], b["top_idx"], m)
            per[n] = {"all_rows": int(cons.sum()), "scored_rows_0..L-2": int(cons[:-1].sum())}
        out[c] = {"per_input": per, "all_rows": sum(v["all_rows"] for v in per.values()), "scored_rows": sum(v["scored_rows_0..L-2"] for v in per.values())}
    return out


def build(a) -> dict:
    src_sha = J.sha256_file(a.src_tol)
    if src_sha != SRC_TOL_SHA:
        raise Abort(f"src tol sha256 {src_sha} != {SRC_TOL_SHA}")
    with open(a.src_tol, encoding="utf-8") as f:
        src = json.load(f)
    p5 = src["p5_model"]
    m = float(p5["margin_m"])
    if m != DEC["m"]:
        raise Abort(f"p5_model margin_m {m} != {DEC['m']}")
    shas = {"golden_long_v1": J.sha256_file(a.v1), "golden_long_v2": J.sha256_file(a.v2), "golden_long_v3": J.sha256_file(a.v3),
            "inputs_manifest": J.sha256_file(a.inputs_manifest)}
    for k, s in shas.items():
        if not s.startswith(PIN_PREFIX[k]):
            raise Abort(f"{k} sha256 {s} does not start with the DEC-091 value {PIN_PREFIX[k]}")
    pre = {}
    for nm in ("dec091_pre_7ab.json", "dec091_pre_7c.json", "dec091_pre_7de.json"):
        p = os.path.join(a.pre_dir, nm)
        pre[nm] = {"file": p, "sha256": J.sha256_file(p)}
    with open(pre["dec091_pre_7de.json"]["file"], encoding="utf-8") as f:
        d7 = json.load(f)["7d"]
    r_num, r_den = sum(int(d7[k]["violations"]) for k in NULL_KEYS), sum(int(d7[k]["constrained"]) for k in NULL_KEYS)
    if (r_num, r_den) != (DEC["r_num"], DEC["r_den"]):
        raise Abort(f"r_hat {r_num}/{r_den} from 7de != DEC {DEC['r_num']}/{DEC['r_den']}")
    B = {"16K": int(d7["v3_vs_v1+v2_16K"]["constrained"]), "32K": int(d7["v3_vs_v1+v2_32K"]["constrained"])}
    if B != DEC["B"]:
        raise Abort(f"B from 7de {B} != DEC {DEC['B']}")
    r_hat = r_num / r_den
    classes = {}
    for c, spec in CLASSES.items():
        lam = DEC["f"] * r_hat * B[c]
        k = J.poisson_k(lam, DEC["alpha"])
        if k != DEC["k"][c]:
            raise Abort(f"k_{c} = {k} (lambda {lam:.4f}) != DEC {DEC['k'][c]}")
        classes[c] = {**spec, "k": k, "B": B[c], "lambda": round(lam, 6)}
    gcheck = None
    if not a.no_golden_check:
        gcheck = golden_counts(a.v1, a.v2, shas["golden_long_v1"], shas["golden_long_v2"], m)
        for c in CLASSES:
            if gcheck[c]["all_rows"] != B[c]:
                raise Abort(f"constrained count recomputed from v1 / v2 {c} = {gcheck[c]['all_rows']} != B {B[c]}")
    judge = os.path.abspath(a.judge)
    return {
        "name": J.TOL_NAME, "task": "TASK-107", "dec": "DEC-091", "status": "FIXED",
        "source_tol": {"file": os.path.abspath(a.src_tol), "sha256": src_sha, "name": src.get("name"), "fixed_utc": src.get("fixed_utc")},
        "p5_model": p5,
        "basis": {
            "decs": ["DEC-077", "DEC-081", "DEC-089", "DEC-091"],
            "inputs_manifest": {"file": os.path.abspath(a.inputs_manifest), "sha256": shas["inputs_manifest"]},
            "golden_long_v1": {"manifest": os.path.abspath(a.v1), "manifest_sha256": shas["golden_long_v1"], "chunk": 1024, "role": "reference"},
            "golden_long_v2": {"manifest": os.path.abspath(a.v2), "manifest_sha256": shas["golden_long_v2"], "chunk": 512, "role": "reference"},
            "golden_long_v3": {"manifest": os.path.abspath(a.v3), "manifest_sha256": shas["golden_long_v3"], "chunk": 768, "role": "null measurement only (7d), not a reference"},
            "analysis": pre,
            "judge_script": {"file": judge, "sha256": J.sha256_file(judge)},
            "made_by": {"file": os.path.abspath(__file__), "sha256": J.sha256_file(os.path.abspath(__file__))},
        },
        "long_rule": {
            "margin_m": m,
            "constrained": "v1 argmax == v2 argmax and v1 top1-top2 margin > m and v2 top1-top2 margin > m (DEC-091 section 2)",
            "violation": "constrained scored position with NPU argmax != v1 argmax",
            "classes": classes,
            "k_rule": "k_c = smallest k with P(Poisson(lambda_c) > k) <= alpha, lambda_c = f * r_hat * B_c",
            "f": DEC["f"], "alpha": DEC["alpha"], "r_hat": {"violations": r_num, "constrained": r_den, "value": r_hat, "source": "dec091_pre_7de.json 7d, three tested paths"},
            "tf": {"tail": 32, "positions": "0..L-2, all rows scored (L-32 prefill rows + 32 teacher-forced decode steps)", "segment_rows": J.SEG,
                   "also_required": ["cold / hot bit-identical", "non-finite 0", "compile failures 0", "full coverage"]},
            "greedy": {"tokens": 128, "prompt": "whole input", "cpu_chunk": 1024,
                       "rule": "first position where the CPU argmax (long_golden.py --run-dir, chunk 1024) differs from the NPU token must have CPU top1-top2 margin <= m "
                               "(DEC-091 section 4, DEC-081 item 3); NPU token sha recorded before the CPU pass"},
            "record_only": "DEC-091 section 6 items per input, per 4096-row segment, decode rows separately",
            "procedure": "DEC-091 section 8 a-f: frozen before the first 16K / 32K NPU run (smoke included), --expect-tol-sha on every run and judge, first complete run per class "
                         "is the verdict, FAIL keeps k / m / constrained / inputs / f; rule change only by DEC amendment + final-reviewer",
            "claim_scope": "DEC-091 section 9: 16K / 32K length classes, 2 inputs each (GNU info English text); index_shift-class faults are not detected by p5",
        },
        "golden_check": gcheck,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src-tol", default="/root/ksh/handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json")
    ap.add_argument("--v1", default=f"{GL}/golden_long/golden_manifest.json")
    ap.add_argument("--v2", default=f"{GL}/golden_long_v2/golden_manifest.json")
    ap.add_argument("--v3", default=f"{GL}/golden_long_v3/golden_manifest.json")
    ap.add_argument("--inputs-manifest", default=f"{T107}/inputs/inputs_manifest.json")
    ap.add_argument("--pre-dir", default=f"{T107}/out")
    ap.add_argument("--judge", default=os.path.join(HERE, "judge_long.py"))
    ap.add_argument("--out", default=f"{T107}/out/tol_long_qwen4_dec091.json")
    ap.add_argument("--no-golden-check", action="store_true", help="skip the recount of B from the v1 / v2 final.pt files (tests only)")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if os.path.exists(a.out):
            raise Abort(f"{a.out} exists, not overwritten")
        doc = build(a)
    except (Abort, J.Refuse, OSError, KeyError, ValueError) as e:
        print(f"ABORT: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 2
    doc["frozen_utc"] = time.strftime(J.UTC_FMT, time.gmtime())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = f"{a.out}.{os.getpid()}.part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    if os.path.exists(a.out):
        os.unlink(tmp)
        print(f"ABORT: {a.out} appeared while writing", file=sys.stderr, flush=True)
        return 2
    os.replace(tmp, a.out)
    sha = J.sha256_file(a.out)
    cls = doc["long_rule"]["classes"]
    print(f"[make_tol_long] {a.out}", flush=True)
    print(f"PREREG tol_sha256={sha} frozen_utc={doc['frozen_utc']} judge_sha256={doc['basis']['judge_script']['sha256']} "
          f"k16={cls['16K']['k']} k32={cls['32K']['k']} m={doc['long_rule']['margin_m']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
