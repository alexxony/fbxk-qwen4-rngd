# Run (server, CPU only, < 2 min; the conductor runs it after the certification runs, DEC-091 section 8 a):
#   /root/ksh/env/conda_torch2606b0/bin/python /root/ksh/handoff/serving/task107/cert/judge_long.py \
#     --tol /root/ksh/handoff/serving/task107/out/tol_long_qwen4_dec091.json --expect-tol-sha <PREREG sha> \
#     --tf-run-dir <run_long_cert tf dir (C0,C1)> --tf-run-dir <tf dir (D0,D1)> [--greedy-run-dir <greedy dir after long_golden --run-dir>] --out <verdict json>
"""TASK-107 DEC-091 verdict of the 16K / 32K certification runs (engine/run_long_cert.py) against golden_long v1 + v2.

Teacher forced (DEC-091 section 3), per length class c (16K = C0 + C1, 32K = D0 + D1):
  scored positions 0..L-2 of every input (run_long_cert --mode tf: L-32 prefill rows + 32 teacher-forced decode steps, all rows scored);
  constrained position = v1 argmax == v2 argmax and both v1 and v2 top1-top2 margins > m (section 2; v3 is not a basis);
  violation = constrained position whose NPU argmax != the v1 (= v2) argmax;  class PASS iff V_c <= k_c (k16 = 2, k32 = 3 from the tol file)
  AND per input: cold / hot bit-identical, every scored tensor finite, compile failures 0, full coverage 0..L-2, prefill length L-32.
  Every violation row lists the position, both reference margins and top-1 ids, the NPU top-5 ids / values.
Record items (section 6, not part of the verdict), per input, per 4,096-row segment, the prefill rows and the decode rows (positions >= L-32) separately:
  argmax agreement with v1 (and v2), mismatches at v1 margin <= m, v1 margin max at a mismatch, delta NLL mean / mean |.| (NPU - v1), KL top-64 lower bound
  (sum over the v1 top-64 ids of p_v1 (log p_v1 - log q_npu); an id missing in the NPU top-64 gets the NPU 64th value), max |lse diff|, max |top-1 value diff|,
  v1-only rule violations (v1 margin > m and NPU argmax != v1 argmax), constrained count and violations.
Greedy (section 4): run_long_cert --mode greedy records completed by golden/long_golden.py --run-dir (chunk 1024): token sha re-computed from the cold file and equal to
  the record, hot tokens == cold tokens, npu_tokens_recorded_utc < cpu_tf_started_utc, CPU file sha == record; the first position where the CPU argmax differs from the
  NPU token must have CPU margin <= m (DEC-081 item 3; later mismatches recorded).
Refusals (exit 2, nothing judged): tol sha256 != --expect-tol-sha, tol not FIXED / wrong name, sha256 of this script != tol basis judge_script, golden manifest or
  file sha mismatch, run made with another tol sha, run started before tol frozen_utc (section 8 b), an input in two runs, output file exists.
Validity (section 8 d): with --ledger (run_long_cert ledger.jsonl) a judged run must be the first COMPLETE run of its inputs: an earlier run of the same input that
  ended with every record done and no infrastructure fault (compile failure, non-finite, process death) makes the verdict INVALID.
Exit: 0 every judged class PASS, 1 a class FAIL or INVALID, 2 refusal. Classes whose inputs are not all present are reported as incomplete (not PASS).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import torch

TOL_NAME = "tol_long_qwen4_dec091"
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"
SEG = 4096
KL_BLOCK = 4096
TF_TYPE = "long_teacher_forced"
GREEDY_TYPE = "p5_greedy"


class Refuse(Exception):
    """exit 2: nothing judged."""


# ---------------------------------------------------------------------------------------------- helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ids_sha(ids) -> str:
    """judge.ids_sha / run_model.ids_sha: 8-byte little-endian signed per id."""
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def parse_utc(s) -> datetime:
    if not isinstance(s, str):
        raise ValueError(f"not a UTC string: {s!r}")
    return datetime.strptime(s, UTC_FMT).replace(tzinfo=timezone.utc)


def margin(top_val: torch.Tensor) -> torch.Tensor:
    return top_val[:, 0].double() - top_val[:, 1].double()


def bytes_equal(a: dict, b: dict) -> bool:
    def raw(t):
        return t.contiguous().reshape(-1).view(torch.uint8)

    return set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and bool(torch.equal(raw(a[k]), raw(b[k]))) for k in a)


def fmax(t: torch.Tensor):
    return float(t.max()) if t.numel() else None


def check(name: str, value, expected, ok: bool, **kw) -> dict:
    return {"name": name, "value": value, "expected": expected, "pass": bool(ok), **kw}


# ---------------------------------------------------------------------------------------------- rule (pure functions, tested by test_judge_long.py)
def poisson_k(lam: float, alpha: float = 0.05) -> int:
    """Smallest k with P(Poisson(lam) > k) <= alpha (DEC-091 section 3)."""
    k, term, cdf = 0, math.exp(-lam), math.exp(-lam)
    while 1.0 - cdf > alpha:
        k += 1
        term *= lam / k
        cdf += term
    return k


def constrained_mask(g1_top_val, g1_top_idx, g2_top_val, g2_top_idx, m: float) -> torch.Tensor:
    """DEC-091 section 2: v1 argmax == v2 argmax and both top1-top2 margins > m (strict)."""
    return (g1_top_idx[:, 0].long() == g2_top_idx[:, 0].long()) & (margin(g1_top_val) > m) & (margin(g2_top_val) > m)


def kl_top64_lower_bound(gtv, gti, glse, ntv, nti, nlse) -> torch.Tensor:
    """Per row: sum over the reference top-64 ids of p_ref (log p_ref - log q_npu); a reference id missing in the NPU top-64 gets the NPU 64th value."""
    out = []
    for s in range(0, gtv.shape[0], KL_BLOCK):
        g_v, g_i, g_l = gtv[s:s + KL_BLOCK].double(), gti[s:s + KL_BLOCK].long(), glse[s:s + KL_BLOCK].double()
        n_v, n_i, n_l = ntv[s:s + KL_BLOCK].double(), nti[s:s + KL_BLOCK].long(), nlse[s:s + KL_BLOCK].double()
        eq = g_i[:, :, None] == n_i[:, None, :]
        found = eq.any(2)
        nval = torch.where(eq, n_v[:, None, :], torch.full_like(n_v[:, None, :], float("-inf"))).max(2).values
        nval = torch.where(found, nval, n_v[:, -1:].expand_as(nval))
        lp = g_v - g_l[:, None]
        out.append((lp.exp() * (lp - (nval - n_l[:, None]))).sum(1))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.float64)


def compare_input(npu: dict, g1: dict, g2: dict, m: float, pre: int, seg: int = SEG) -> dict:
    """npu: run_long_cert .pt (positions, argmax, top_val, top_idx, lse, nll); g1 / g2: golden_long final.pt (lse [T], top_val [T,64], top_idx [T,64], nll [T-1]).
    Rows of g1 / g2 are taken at the NPU positions. pre = first decode position (L-32)."""
    pos = npu["positions"].long()
    am = npu["argmax"].long()
    g1v, g1i, g2v, g2i = g1["top_val"][pos], g1["top_idx"][pos], g2["top_val"][pos], g2["top_idx"][pos]
    m1, m2 = margin(g1v), margin(g2v)
    a1, a2 = g1i[:, 0].long(), g2i[:, 0].long()
    cons = constrained_mask(g1v, g1i, g2v, g2i, m)
    viol = cons & (am != a1)
    mism1, mism2 = am != a1, am != a2
    dn = npu["nll"].double() - g1["nll"].double()[pos]
    kl = kl_top64_lower_bound(g1v, g1i, g1["lse"][pos], npu["top_val"], npu["top_idx"], npu["lse"])
    lse_d = (npu["lse"].double() - g1["lse"].double()[pos]).abs()
    top1_d = (npu["top_val"][:, 0].double() - g1v[:, 0].double()).abs()
    nm = margin(npu["top_val"])

    def items(sel: torch.Tensor) -> dict:
        k = int(sel.sum())
        if k == 0:
            return {"positions": 0}
        mm1, mm2 = mism1 & sel, mism2 & sel
        return {"positions": k, "from": int(pos[sel].min()), "to": int(pos[sel].max()) + 1,
                "argmax_match_rate_v1": 1.0 - int(mm1.sum()) / k, "argmax_mismatches_v1": int(mm1.sum()),
                "argmax_match_rate_v2": 1.0 - int(mm2.sum()) / k, "argmax_mismatches_v2": int(mm2.sum()),
                "mismatches_v1_margin_le_m": int((mm1 & (m1 <= m)).sum()), "v1_margin_at_mismatch_max": fmax(m1[mm1]),
                "delta_nll_mean": float(dn[sel].mean()), "delta_nll_abs_mean": float(dn[sel].abs().mean()),
                "kl_top64_lower_bound_mean": float(kl[sel].mean()), "lse_abs_diff_max": float(lse_d[sel].max()), "top1_value_abs_diff_max": float(top1_d[sel].max()),
                "v1_only_rule_violations": int((mm1 & (m1 > m)).sum()), "constrained": int((cons & sel).sum()), "violations": int((viol & sel).sum())}

    rows = [{"position": int(pos[i]), "v1_top1": int(a1[i]), "v2_top1": int(a2[i]), "v1_margin": float(m1[i]), "v2_margin": float(m2[i]),
             "npu_top5_idx": [int(x) for x in npu["top_idx"][i, :5]], "npu_top5_val": [float(x) for x in npu["top_val"][i, :5]], "npu_margin": float(nm[i]),
             "decode": bool(pos[i] >= pre)} for i in viol.nonzero().flatten().tolist()]
    end = int(pos.max()) + 1 if pos.numel() else 0
    dec = pos >= pre
    return {"positions": int(pos.numel()), "constrained": int(cons.sum()), "violations": int(viol.sum()), "violation_rows": rows,
            "record": {"all": items(torch.ones_like(dec)), "prefill_rows": items(~dec), "decode_rows": items(dec),
                       "segments": [items((pos >= s) & (pos < s + seg)) for s in range(0, end, seg)]}}


def class_verdict(names: list[str], results: dict, k: int) -> dict:
    """results[name] = {"compare": compare_input(...), "checks": [check, ...]}; V_c = sum of the violations over the class inputs."""
    present = [n for n in names if n in results]
    complete = len(present) == len(names)
    V = sum(results[n]["compare"]["violations"] for n in present)
    checks_ok = all(c["pass"] for n in present for c in results[n]["checks"])
    return {"inputs": names, "present": present, "complete": complete, "violations": V, "k": k,
            "constrained": sum(results[n]["compare"]["constrained"] for n in present), "checks_pass": checks_ok,
            "pass": bool(complete and checks_ok and V <= k)}


def greedy_first_divergence(cpu_top_val: torch.Tensor, cpu_top_idx: torch.Tensor, npu_tokens: torch.Tensor, m: float) -> dict:
    """DEC-081 item 3: row j of the CPU teacher forcing predicts NPU token j; the first j with CPU argmax != NPU token needs CPU margin <= m."""
    toks = npu_tokens.reshape(-1).long()
    N = toks.numel()
    if N == 0 or cpu_top_val.shape[0] != N or cpu_top_idx.shape[0] != N:
        return {"tokens": N, "cpu_rows": int(cpu_top_val.shape[0]), "pass": False, "error": "row count != token count (or 0)"}
    cm = margin(cpu_top_val)
    mism = toks != cpu_top_idx[:, 0].long()
    rec = {"tokens": N, "mismatches": int(mism.sum()), "first_divergence": None, "cpu_margin_at_first": None, "later_mismatch_margin_over_m": 0}
    if not bool(mism.any()):
        return rec | {"pass": True}
    first = int(mism.nonzero()[0, 0])
    later = mism.clone()
    later[: first + 1] = False
    rec.update(first_divergence=first, cpu_margin_at_first=float(cm[first]), later_mismatch_margin_over_m=int((later & (cm > m)).sum()),
               npu_token=int(toks[first]), cpu_top1=int(cpu_top_idx[first, 0]))
    return rec | {"pass": bool(float(cm[first]) <= m)}


# ---------------------------------------------------------------------------------------------- files
def load_tol(path: str, expected_sha: str, judge_sha: str) -> tuple[dict, str]:
    sha = sha256_file(path)
    if sha != expected_sha:
        raise Refuse(f"tol sha256 {sha} != --expect-tol-sha {expected_sha} ({path})")
    with open(path, encoding="utf-8") as f:
        tol = json.load(f)
    if tol.get("name") != TOL_NAME or tol.get("status") != "FIXED":
        raise Refuse(f"tol name / status {tol.get('name')!r} / {tol.get('status')!r}, {TOL_NAME!r} / 'FIXED' required")
    pinned = tol["basis"]["judge_script"]["sha256"]
    if judge_sha != pinned:
        raise Refuse(f"sha256 of this judge {judge_sha} != tol basis judge_script {pinned} (section 8 a)")
    parse_utc(tol["frozen_utc"])
    return tol, sha


class Golden:
    """golden_long manifest pinned by the tol basis; final.pt files checked against the manifest."""

    def __init__(self, manifest: str, expected_sha: str, label: str):
        sha = sha256_file(manifest)
        if sha != expected_sha:
            raise Refuse(f"{label} manifest sha256 {sha} != tol basis {expected_sha} ({manifest})")
        with open(manifest, encoding="utf-8") as f:
            self.doc = json.load(f)
        self.root, self.label, self.sha = os.path.dirname(os.path.abspath(manifest)), label, sha

    def final(self, name: str) -> dict:
        rec = self.doc["final"].get(name)
        if rec is None:
            raise Refuse(f"{self.label}: no final record for {name}")
        path = os.path.join(self.root, rec["file"])
        if sha256_file(path) != rec["sha256"]:
            raise Refuse(f"{self.label}: {path} sha256 differs from the manifest")
        return torch.load(path, weights_only=True)


def load_run(run_dir: str, tol_sha: str, frozen: datetime) -> dict:
    with open(os.path.join(run_dir, "npu_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    run = meta["run"]
    if run.get("tol", {}).get("sha256") != tol_sha:
        raise Refuse(f"{run_dir}: run tol sha256 {run.get('tol', {}).get('sha256')} != judged tol {tol_sha}")
    if not parse_utc(run["start_utc"]) > frozen:
        raise Refuse(f"{run_dir}: run start {run['start_utc']} is not after tol frozen_utc (section 8 b)")
    return meta


def load_pt(run_dir: str, rel: str) -> dict:
    root = os.path.realpath(run_dir)
    p = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([root, p]) != root:
        raise Refuse(f"file path escapes the run dir: {rel!r}")
    return torch.load(p, weights_only=True)


def read_ledger(path: str | None) -> list[dict]:
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def first_run_check(ledger: list[dict] | None, run_dir: str, mode: str, name: str) -> dict:
    """Section 8 d: no earlier run of this input in this mode ended complete without an infrastructure fault."""
    if ledger is None:
        return check("first_complete_run", None, "ledger", False, note="--ledger not given")
    run_dir = os.path.realpath(run_dir)
    starts = [i for i, e in enumerate(ledger) if e.get("event") == "start" and e.get("mode") == mode and name in e.get("inputs", [])]
    mine = [i for i in starts if os.path.realpath(ledger[i]["run_dir"]) == run_dir]
    if not mine:
        return check("first_complete_run", None, "run in ledger", False, note=f"{run_dir} not in the ledger")
    blocking = []
    for i in starts:
        if i >= mine[0]:
            break
        rd = os.path.realpath(ledger[i]["run_dir"])
        ends = [e for e in ledger[i + 1:] if e.get("event") == "end" and os.path.realpath(e.get("run_dir", "")) == rd]
        if ends and name in ends[0].get("inputs_done", []) and ends[0].get("infra_ok"):
            blocking.append(rd)
    return check("first_complete_run", blocking, [], not blocking)


# ---------------------------------------------------------------------------------------------- judge
def judge_tf(tol: dict, run_dirs: list[str], g1: Golden, g2: Golden, ledger, frozen: datetime, tol_sha: str) -> tuple[dict, dict]:
    rule = tol["long_rule"]
    m = float(tol["p5_model"]["margin_m"])
    tail = int(rule["tf"]["tail"])
    by_name: dict[str, tuple[str, dict, dict]] = {}
    for rd in run_dirs:
        meta = load_run(rd, tol_sha, frozen)
        for r in meta["records"]:
            if r.get("type") != TF_TYPE:
                continue
            if r["input"] in by_name:
                raise Refuse(f"input {r['input']} appears in two tf runs ({by_name[r['input']][0]}, {rd})")
            by_name[r["input"]] = (rd, r, meta)
    results = {}
    for name, (rd, r, meta) in sorted(by_name.items()):
        L = int(g1.doc["inputs"][name]["length"])
        cold, hot = load_pt(rd, r["cold_file"]), load_pt(rd, r["hot_file"])
        G1, G2 = g1.final(name), g2.final(name)
        if G1["top_val"].shape[0] != L or G2["top_val"].shape[0] != L:
            raise Refuse(f"{name}: golden rows {G1['top_val'].shape[0]} / {G2['top_val'].shape[0]} != input length {L}")
        finite = {k: int((~torch.isfinite(v)).sum()) for k, v in cold.items() if v.is_floating_point()}
        checks = [
            check("input_ids_sha256", r.get("ids_sha256"), g1.doc["inputs"][name]["ids_sha256"], r.get("ids_sha256") == g1.doc["inputs"][name]["ids_sha256"]),
            check("full_coverage_0..L-2", int(cold["positions"].numel()), L - 1, torch.equal(cold["positions"].long(), torch.arange(L - 1))),
            check("prefill_len", r.get("prefill_len"), L - tail, r.get("prefill_len") == L - tail),
            check("cold_hot_bit_identical", r["cold_file"] + " vs " + r["hot_file"], "equal", r["cold_file"] != r["hot_file"] and bytes_equal(cold, hot)),
            check("nonfinite", finite, 0, sum(finite.values()) == 0),
            check("compile_fail", r.get("compile_fail"), 0, r.get("compile_fail") == 0),
            first_run_check(ledger, rd, "tf", name),
        ]
        cmp_ = compare_input(cold, G1, G2, m, L - tail)
        results[name] = {"run_dir": rd, "record_id": r["id"], "length": L, "checks": checks, "compare": cmp_}
        print(json.dumps({"input": name, "constrained": cmp_["constrained"], "violations": cmp_["violations"],
                          "checks_pass": all(c["pass"] for c in checks), "argmax_match_rate_v1": cmp_["record"]["all"].get("argmax_match_rate_v1")}), flush=True)
    classes = {c: class_verdict(list(spec["inputs"]), results, int(spec["k"])) | {"B_reference": spec["B"]} for c, spec in rule["classes"].items()}
    return classes, results


def judge_greedy(tol: dict, run_dirs: list[str], ledger, frozen: datetime, tol_sha: str) -> dict:
    m = float(tol["p5_model"]["margin_m"])
    g = tol["long_rule"]["greedy"]
    out = {}
    for rd in run_dirs:
        meta = load_run(rd, tol_sha, frozen)
        cpu = meta.get("cpu_tf", {})
        lengths = {n: int(spec["length"]) for spec in tol["long_rule"]["classes"].values() for n in spec["inputs"]}
        for r in meta["records"]:
            if r.get("type") != GREEDY_TYPE:
                continue
            name = r["input_name"]
            if name in out:
                raise Refuse(f"greedy input {name} appears twice")
            cold, hot = load_pt(rd, r["cold_file"]), load_pt(rd, r["hot_file"])
            toks = cold["tokens"].reshape(-1)
            checks = [
                check("prompt_len_full_input", r.get("prompt_len"), lengths.get(name), name in lengths and r.get("prompt_len") == lengths[name]),
                check("tokens", int(toks.numel()), g["tokens"], int(toks.numel()) == int(g["tokens"])),
                check("cold_hot_tokens_equal", None, True, torch.equal(toks, hot["tokens"].reshape(-1))),
                check("npu_token_sha_matches_record", ids_sha(toks.tolist()), r.get("npu_tokens_sha256"), ids_sha(toks.tolist()) == r.get("npu_tokens_sha256")),
                check("cpu_tf_done", r.get("cpu_tf_file"), "file", bool(r.get("cpu_tf_file"))),
                check("cpu_tf_chunk", cpu.get("chunk"), g["cpu_chunk"], cpu.get("chunk") == g["cpu_chunk"]),
                first_run_check(ledger, rd, "greedy", name),
            ]
            try:
                order_ok = parse_utc(r["npu_tokens_recorded_utc"]) < parse_utc(r["cpu_tf_started_utc"])
            except (KeyError, ValueError):
                order_ok = False
            checks.append(check("npu_token_sha_recorded_before_cpu_tf", [r.get("npu_tokens_recorded_utc"), r.get("cpu_tf_started_utc")], "<", order_ok))
            res = {"run_dir": rd, "record_id": r["id"], "checks": checks, "first_divergence": None}
            if r.get("cpu_tf_file"):
                path = os.path.join(rd, r["cpu_tf_file"])
                ok_sha = sha256_file(path) == r.get("cpu_tf_sha256")
                checks.append(check("cpu_tf_file_sha256", r.get("cpu_tf_sha256"), "file sha", ok_sha))
                if ok_sha:
                    c = load_pt(rd, r["cpu_tf_file"])
                    res["first_divergence"] = greedy_first_divergence(c["top_val"], c["top_idx"], toks, m)
            res["pass"] = bool(all(c["pass"] for c in checks) and res["first_divergence"] and res["first_divergence"]["pass"])
            out[name] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tol", required=True)
    ap.add_argument("--expect-tol-sha", required=True)
    ap.add_argument("--tf-run-dir", action="append", default=[])
    ap.add_argument("--greedy-run-dir", action="append", default=[])
    ap.add_argument("--ledger", default="/root/ksh/handoff/serving/task107/out/long_cert/ledger.jsonl", help="run_long_cert ledger ('none' = no section 8 d check: INVALID)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if os.path.exists(a.out):
            raise Refuse(f"{a.out} exists, not overwritten")
        if not a.tf_run_dir and not a.greedy_run_dir:
            raise Refuse("nothing to judge: give --tf-run-dir and / or --greedy-run-dir")
        judge_sha = sha256_file(os.path.abspath(__file__))
        tol, tol_sha = load_tol(a.tol, a.expect_tol_sha, judge_sha)
        frozen = parse_utc(tol["frozen_utc"])
        ledger = None if a.ledger == "none" else read_ledger(a.ledger)
        b = tol["basis"]
        doc = {"task": "TASK-107", "dec": "DEC-091", "judged_utc": time.strftime(UTC_FMT, time.gmtime()), "tol": {"file": os.path.abspath(a.tol), "sha256": tol_sha},
               "judge_sha256": judge_sha, "margin_m": float(tol["p5_model"]["margin_m"]), "tf_run_dirs": a.tf_run_dir, "greedy_run_dirs": a.greedy_run_dir,
               "ledger": a.ledger}
        tf_classes, tf_inputs = {}, {}
        if a.tf_run_dir:
            g1 = Golden(b["golden_long_v1"]["manifest"], b["golden_long_v1"]["manifest_sha256"], "golden_long_v1")
            g2 = Golden(b["golden_long_v2"]["manifest"], b["golden_long_v2"]["manifest_sha256"], "golden_long_v2")
            tf_classes, tf_inputs = judge_tf(tol, a.tf_run_dir, g1, g2, ledger, frozen, tol_sha)
        greedy = judge_greedy(tol, a.greedy_run_dir, ledger, frozen, tol_sha) if a.greedy_run_dir else {}
    except Refuse as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 2

    classes = {}
    for c, spec in tol["long_rule"]["classes"].items():
        tfv = tf_classes.get(c)
        gin = [n for n in spec["inputs"] if n in greedy]
        gv = {"inputs": spec["inputs"], "present": gin, "complete": len(gin) == len(spec["inputs"]),
              "pass": bool(len(gin) == len(spec["inputs"]) and all(greedy[n]["pass"] for n in gin))} if gin else None
        judged = bool((tfv and tfv["present"]) or gv)
        if not judged:
            continue
        complete = bool(tfv and tfv["complete"] and gv and gv["complete"])
        fail = bool((tfv and tfv["complete"] and not tfv["pass"]) or (gv and gv["complete"] and not gv["pass"]))
        invalid = any(not ch["pass"] and ch["name"] == "first_complete_run"
                      for n in spec["inputs"] for src in (tf_inputs, greedy) if n in src for ch in src[n]["checks"])
        classes[c] = {"teacher_forced": tfv, "greedy": gv, "status": "INVALID" if invalid else "FAIL" if fail else ("PASS" if complete else "INCOMPLETE")}
    doc.update(classes=classes, tf_inputs=tf_inputs, greedy_inputs=greedy)
    tmp = a.out + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, a.out)
    print(json.dumps({c: {"status": v["status"], "V": (v["teacher_forced"] or {}).get("violations"), "k": (v["teacher_forced"] or {}).get("k")} for c, v in classes.items()}), flush=True)
    print(f"[judge_long] {a.out} sha256={sha256_file(a.out)}", flush=True)
    return 0 if classes and all(v["status"] == "PASS" for v in classes.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
