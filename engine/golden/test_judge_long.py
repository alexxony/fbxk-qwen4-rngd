"""Unit tests of judge_long.py (DEC-091): Poisson k, constrained set, violation counting, k boundary, record items per segment / decode rows, greedy first
divergence, and the CLI refusals (tol sha, judge sha, run before frozen_utc) plus a synthetic end-to-end PASS / FAIL / INVALID. Synthetic tensors only, deterministic.
Run: python -m unittest serving/qwen4_port/golden/test_judge_long.py -v   (needs torch)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_long as J  # noqa: E402

M = 3.5
V = 1000  # synthetic vocabulary


def golden(argmax: list[int], margins: list[float]) -> dict:
    """final.pt-like record: top-1 value 20, top-2 value 20 - margin, the rest strictly below; ids top-1 = argmax, others distinct."""
    T = len(argmax)
    tv = torch.zeros(T, 64)
    ti = torch.zeros(T, 64, dtype=torch.int32)
    for t in range(T):
        tv[t, 0], tv[t, 1] = 20.0, 20.0 - margins[t]
        tv[t, 2:] = torch.linspace(tv[t, 1].item() - 0.25, tv[t, 1].item() - 8.0, 62)
        others = [i for i in range(V) if i != argmax[t]][(t * 7) % 50:(t * 7) % 50 + 63]
        ti[t, 0] = argmax[t]
        ti[t, 1:] = torch.tensor(others, dtype=torch.int32)
    lse = torch.logsumexp(tv.double(), 1).float()
    return {"top_val": tv, "top_idx": ti, "lse": lse, "nll": torch.full((T - 1,), 1.0), "top1_hit": torch.ones(T - 1, dtype=torch.bool)}


def npu_from(g: dict, flip: dict[int, int] | None = None) -> dict:
    """NPU record over positions 0..T-2 equal to g, with the argmax of the positions in `flip` replaced (top-1 / top-2 ids swapped values kept)."""
    T = g["top_val"].shape[0]
    pos = torch.arange(T - 1, dtype=torch.int32)
    tv, ti = g["top_val"][:-1].clone(), g["top_idx"][:-1].clone()
    for p, new in (flip or {}).items():
        ti[p, 0] = new
    return {"positions": pos, "argmax": ti[:, 0].long(), "top_val": tv, "top_idx": ti, "lse": g["lse"][:-1].clone(), "nll": g["nll"].clone()}


class Poisson(unittest.TestCase):
    def test_dec_values(self):
        r = 3 / 137988
        self.assertEqual(J.poisson_k(2 * r * 17577), 2)
        self.assertEqual(J.poisson_k(2 * r * 28397), 3)

    def test_boundary(self):
        # P(Poisson(lam) > 0) = 1 - exp(-lam) <= 0.05  <=>  lam <= -ln 0.95
        lam0 = -math.log(0.95)
        self.assertEqual(J.poisson_k(lam0 * 0.999), 0)
        self.assertEqual(J.poisson_k(lam0 * 1.001), 1)


class Constrained(unittest.TestCase):
    def test_mask(self):
        a1, m1 = [5, 5, 5, 5, 5, 6], [4.0, M, 4.0, 3.0, 9.0, 4.0]
        a2, m2 = [5, 5, 7, 5, 5, 6], [4.0, 4.0, 4.0, 4.0, M + 2 ** -7, 4.0]
        g1, g2 = golden(a1, m1), golden(a2, m2)
        c = J.constrained_mask(g1["top_val"], g1["top_idx"], g2["top_val"], g2["top_idx"], M)
        # row 0 yes; row 1 v1 margin == m (strict >) no; row 2 argmax differs no; row 3 v1 margin < m no; row 4 yes; row 5 yes
        self.assertEqual(c.tolist(), [True, False, False, False, True, True])


class Compare(unittest.TestCase):
    def setUp(self):
        T = 12
        self.a1 = [10 + t for t in range(T)]
        self.m1 = [5.0] * T
        self.m2 = [5.0] * T
        self.a2 = list(self.a1)
        self.m1[3] = 2.0  # unconstrained (v1 margin <= m)
        self.a2[4] = 999  # unconstrained (v1 / v2 disagree), v1 margin 5 > m
        self.g1, self.g2 = golden(self.a1, self.m1), golden(self.a2, self.m2)

    def test_counts(self):
        # flips at 1 (constrained), 3 (v1 margin <= m), 4 (v1 > m but v1 / v2 disagree), 9 (constrained, decode row since pre = 8)
        npu = npu_from(self.g1, {1: 500, 3: 501, 4: 502, 9: 503})
        r = J.compare_input(npu, self.g1, self.g2, M, pre=8, seg=4)
        self.assertEqual(r["positions"], 11)
        self.assertEqual(r["constrained"], 9)  # 11 scored rows minus rows 3, 4
        self.assertEqual(r["violations"], 2)
        self.assertEqual([v["position"] for v in r["violation_rows"]], [1, 9])
        v9 = r["violation_rows"][1]
        self.assertTrue(v9["decode"])
        self.assertEqual(v9["npu_top5_idx"][0], 503)
        self.assertEqual((v9["v1_margin"], v9["v2_margin"], v9["v1_top1"], v9["v2_top1"]), (5.0, 5.0, 19, 19))
        a = r["record"]["all"]
        self.assertEqual(a["argmax_mismatches_v1"], 4)
        self.assertEqual(a["mismatches_v1_margin_le_m"], 1)
        self.assertEqual(a["v1_only_rule_violations"], 3)  # 1, 4, 9
        self.assertEqual(a["v1_margin_at_mismatch_max"], 5.0)
        self.assertEqual(a["argmax_mismatches_v2"], 4)  # the same four rows (row 4: v2 top-1 is 999)
        seg = r["record"]["segments"]
        self.assertEqual([s["positions"] for s in seg], [4, 4, 3])
        self.assertEqual([s["violations"] for s in seg], [1, 0, 1])
        self.assertEqual(r["record"]["decode_rows"]["positions"], 3)  # positions 8, 9, 10
        self.assertEqual(r["record"]["decode_rows"]["violations"], 1)
        self.assertEqual(r["record"]["prefill_rows"]["violations"], 1)
        self.assertAlmostEqual(a["delta_nll_mean"], 0.0)

    def test_identical_kl_zero(self):
        r = J.compare_input(npu_from(self.g1), self.g1, self.g2, M, pre=8)
        self.assertEqual(r["violations"], 0)
        self.assertLess(abs(r["record"]["all"]["kl_top64_lower_bound_mean"]), 1e-9)
        self.assertEqual(r["record"]["all"]["lse_abs_diff_max"], 0.0)


class ClassVerdict(unittest.TestCase):
    def res(self, v, ok=True):
        return {"compare": {"violations": v, "constrained": 100}, "checks": [J.check("x", 0, 0, ok)]}

    def test_k_boundary(self):
        self.assertTrue(J.class_verdict(["C0", "C1"], {"C0": self.res(1), "C1": self.res(1)}, 2)["pass"])
        r = J.class_verdict(["C0", "C1"], {"C0": self.res(2), "C1": self.res(1)}, 2)
        self.assertFalse(r["pass"])
        self.assertEqual(r["violations"], 3)
        self.assertTrue(J.class_verdict(["D0", "D1"], {"D0": self.res(3), "D1": self.res(0)}, 3)["pass"])
        self.assertFalse(J.class_verdict(["D0", "D1"], {"D0": self.res(3), "D1": self.res(1)}, 3)["pass"])

    def test_incomplete_and_checks(self):
        r = J.class_verdict(["C0", "C1"], {"C0": self.res(0)}, 2)
        self.assertFalse(r["complete"])
        self.assertFalse(r["pass"])
        self.assertFalse(J.class_verdict(["C0", "C1"], {"C0": self.res(0), "C1": self.res(0, ok=False)}, 2)["pass"])


class Greedy(unittest.TestCase):
    def test_rule(self):
        g = golden([1, 2, 3, 4], [5.0, 2.0, 5.0, 6.0])
        tv, ti = g["top_val"], g["top_idx"]
        self.assertTrue(J.greedy_first_divergence(tv, ti, torch.tensor([1, 2, 3, 4]), M)["pass"])
        r = J.greedy_first_divergence(tv, ti, torch.tensor([1, 9, 3, 8]), M)  # first divergence at 1 (margin 2 <= m), later at 3 (margin 6)
        self.assertTrue(r["pass"])
        self.assertEqual((r["first_divergence"], r["later_mismatch_margin_over_m"]), (1, 1))
        r = J.greedy_first_divergence(tv, ti, torch.tensor([9, 2, 3, 4]), M)
        self.assertFalse(r["pass"])
        self.assertEqual(r["cpu_margin_at_first"], 5.0)
        self.assertFalse(J.greedy_first_divergence(tv, ti, torch.tensor([1, 2, 3]), M)["pass"])


class Cli(unittest.TestCase):
    """Synthetic tol / golden / run dirs (lengths 12) through judge_long.main."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        L = self.L = 12
        names = ["C0", "C1"]
        self.g = {}
        for ver, chunk in (("v1", 1024), ("v2", 512)):
            root = os.path.join(d, ver)
            final = {}
            for i, n in enumerate(names):
                g = golden([20 + t + i for t in range(L)], [5.0] * L)
                self.g[(ver, n)] = g
                os.makedirs(os.path.join(root, n))
                p = os.path.join(root, n, "final.pt")
                torch.save(g, p)
                final[n] = {"file": f"{n}/final.pt", "sha256": J.sha256_file(p)}
            man = {"chunk": chunk, "final": final, "inputs": {n: {"length": L, "ids_sha256": f"sha_{n}"} for n in names}}
            with open(os.path.join(root, "golden_manifest.json"), "w") as f:
                json.dump(man, f)
        judge = os.path.abspath(J.__file__)
        self.tol = {"name": J.TOL_NAME, "status": "FIXED", "frozen_utc": "2026-01-01T00:00:00Z", "p5_model": {"margin_m": M},
                    "basis": {"judge_script": {"file": judge, "sha256": J.sha256_file(judge)},
                              **{f"golden_long_{v}": {"manifest": os.path.join(d, v, "golden_manifest.json"),
                                                      "manifest_sha256": J.sha256_file(os.path.join(d, v, "golden_manifest.json"))} for v in ("v1", "v2")}},
                    "long_rule": {"classes": {"16K": {"inputs": names, "length": L, "k": 2, "B": 20}, "32K": {"inputs": ["D0", "D1"], "length": 99, "k": 3, "B": 1}},
                                  "tf": {"tail": 4}, "greedy": {"tokens": 4, "cpu_chunk": 1024}}}
        self.tol_path = os.path.join(d, "tol.json")
        self.write_tol()
        self.ledger = os.path.join(d, "ledger.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def write_tol(self):
        with open(self.tol_path, "w") as f:
            json.dump(self.tol, f)
        self.tol_sha = J.sha256_file(self.tol_path)

    def make_run(self, tag: str, flips: dict[str, dict], start="2026-06-01T00:00:00Z", hot_differs=False, ledger_end=True) -> str:
        rd = os.path.join(self.d, tag)
        os.makedirs(rd)
        recs = []
        for n in ("C0", "C1"):
            out = npu_from(self.g[("v1", n)], flips.get(n))
            torch.save(out, os.path.join(rd, f"cold_{n}.pt"))
            hot = {k: v.clone() for k, v in out.items()}
            if hot_differs:
                hot["lse"][0] += 1.0
            torch.save(hot, os.path.join(rd, f"hot_{n}.pt"))
            recs.append({"id": f"long_tf_{n}", "type": J.TF_TYPE, "input": n, "ids_sha256": f"sha_{n}", "prefill_len": self.L - 4, "compile_fail": 0,
                         "cold_file": f"cold_{n}.pt", "hot_file": f"hot_{n}.pt"})
        with open(os.path.join(rd, "npu_meta.json"), "w") as f:
            json.dump({"records": recs, "run": {"start_utc": start, "tol": {"sha256": self.tol_sha}}}, f)
        with open(self.ledger, "a") as f:
            f.write(json.dumps({"event": "start", "run_dir": rd, "mode": "tf", "inputs": ["C0", "C1"]}) + "\n")
            if ledger_end:
                f.write(json.dumps({"event": "end", "run_dir": rd, "mode": "tf", "inputs_done": ["C0", "C1"], "infra_ok": True}) + "\n")
        return rd

    def run_main(self, *args) -> tuple[int, dict | None]:
        out = os.path.join(self.d, f"verdict_{len(os.listdir(self.d))}.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = J.main(["--tol", self.tol_path, "--out", out, "--ledger", self.ledger, *args])
        if not os.path.exists(out):
            return rc, None
        with open(out, encoding="utf-8") as f:
            return rc, json.load(f)

    def test_pass_and_k_boundary_fail(self):
        rd = self.make_run("ok", {"C0": {1: 900, 5: 901}})  # 2 violations = k16
        rc, doc = self.run_main("--expect-tol-sha", self.tol_sha, "--tf-run-dir", rd)
        self.assertEqual(rc, 1)  # 16K tf PASS but greedy missing -> INCOMPLETE
        c = doc["classes"]["16K"]
        self.assertEqual((c["status"], c["teacher_forced"]["violations"], c["teacher_forced"]["pass"]), ("INCOMPLETE", 2, True))
        self.assertNotIn("32K", doc["classes"])
        rd2 = self.make_run("bad", {"C0": {1: 900}, "C1": {2: 900, 7: 901}})  # 3 > k16, but an earlier complete run exists -> INVALID
        rc, doc = self.run_main("--expect-tol-sha", self.tol_sha, "--tf-run-dir", rd2)
        self.assertEqual(doc["classes"]["16K"]["status"], "INVALID")
        self.assertEqual(doc["classes"]["16K"]["teacher_forced"]["violations"], 3)

    def test_fail_when_first(self):
        rd = self.make_run("bad", {"C1": {2: 900, 3: 901, 7: 902}})
        rc, doc = self.run_main("--expect-tol-sha", self.tol_sha, "--tf-run-dir", rd)
        self.assertEqual((rc, doc["classes"]["16K"]["status"]), (1, "FAIL"))

    def test_rerun_after_infra_fault_allowed(self):
        self.make_run("died", {}, ledger_end=False)  # no end line = process died
        rd = self.make_run("rerun", {})
        rc, doc = self.run_main("--expect-tol-sha", self.tol_sha, "--tf-run-dir", rd)
        self.assertEqual(doc["classes"]["16K"]["status"], "INCOMPLETE")
        self.assertTrue(doc["classes"]["16K"]["teacher_forced"]["pass"])

    def test_cold_hot_differs_fails(self):
        rd = self.make_run("nd", {}, hot_differs=True)
        rc, doc = self.run_main("--expect-tol-sha", self.tol_sha, "--tf-run-dir", rd)
        self.assertEqual(doc["classes"]["16K"]["status"], "FAIL")

    def test_refusals(self):
        rd = self.make_run("r", {})
        rc, doc = self.run_main("--expect-tol-sha", "0" * 64, "--tf-run-dir", rd)
        self.assertEqual((rc, doc), (2, None))
        self.tol["basis"]["judge_script"]["sha256"] = "f" * 64
        self.write_tol()
        rc, doc = self.run_main("--expect-tol-sha", self.tol_sha, "--tf-run-dir", rd)
        self.assertEqual((rc, doc), (2, None))  # judge sha differs (also the run tol sha now differs)

    def test_run_before_frozen_refused(self):
        rd = self.make_run("early", {}, start="2025-12-31T23:59:59Z")
        rc, doc = self.run_main("--expect-tol-sha", self.tol_sha, "--tf-run-dir", rd)
        self.assertEqual((rc, doc), (2, None))


if __name__ == "__main__":
    unittest.main()
