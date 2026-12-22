"""Unit tests of judge.py: PASS and FAIL path of every decision function, tol/golden sha pinning, no-overwrite, a synthetic end-to-end CLI run.
Synthetic tensors only (no golden files, no NPU). Run: python3 -m unittest serving/qwen4_port/judge/test_judge.py -v   (needs torch)."""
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
import judge as J  # noqa: E402

REAL_TOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "handoff", "serving", "task103", "out", "tol_qwen4_35b_a3b_fp8.json")
EPS = 2.0 ** -10  # exact in f32


def names(r):
    return {c["name"]: c for c in r["checks"]}


class ExactChecks(unittest.TestCase):
    def test_finite(self):
        self.assertTrue(J.judge_finite({"a": torch.ones(4), "i": torch.arange(3)})["pass"])
        for bad in (float("nan"), float("inf"), -float("inf")):
            t = torch.ones(4)
            t[2] = bad
            r = J.judge_finite({"a": t})
            self.assertFalse(r["pass"])
            self.assertEqual(r["checks"][0]["measured"], 1)

    def test_cold_hot(self):
        a = torch.randn(8, dtype=torch.float32).to(torch.bfloat16)
        self.assertTrue(J.judge_cold_hot({"x": a}, {"x": a.clone()})["pass"])
        b = a.clone()
        b[3] = a[3] + 1.0  # clearly different bits
        self.assertFalse(J.judge_cold_hot({"x": a}, {"x": b})["pass"])
        z, nz = torch.zeros(2), torch.zeros(2)
        nz[0] = -0.0
        self.assertFalse(J.judge_cold_hot({"x": z}, {"x": nz})["pass"])  # -0 vs +0 differ bitwise although ==
        self.assertFalse(J.judge_cold_hot({"x": a}, {"y": a})["pass"])
        self.assertFalse(J.judge_cold_hot({"x": a}, {"x": a.float()})["pass"])  # dtype differs
        nan = torch.tensor([float("nan")])
        self.assertTrue(J.judge_cold_hot({"x": nan}, {"x": nan.clone()})["pass"])  # same NaN bits are bit-identical (finite is a separate check)

    def test_compile_fail(self):
        self.assertTrue(J.judge_compile_fail(0)["pass"])
        self.assertFalse(J.judge_compile_fail(1)["pass"])
        self.assertFalse(J.judge_compile_fail(None)["pass"])
        self.assertFalse(J.judge_compile_fail(False)["pass"])

    def test_exact(self):
        g = torch.arange(10, dtype=torch.int32)
        self.assertTrue(J.judge_exact(g.clone(), g)["pass"])
        n = g.clone()
        n[7] += 1
        r = J.judge_exact(n, g)
        self.assertFalse(r["pass"])
        self.assertEqual(r["checks"][0]["measured"], 1)
        self.assertFalse(J.judge_exact(g.to(torch.int64), g)["pass"])
        self.assertFalse(J.judge_exact(g[:9], g)["pass"])
        b = torch.randn(5, 3).to(torch.bfloat16)
        self.assertTrue(J.judge_exact(b.clone(), b)["pass"])

    def test_slots_preserved(self):
        before = torch.randn(2, 6, 4)
        after = before.clone()
        after[:, 5] += 1  # slot 5 is the new write: allowed to change
        self.assertTrue(J.judge_slots_preserved(before, after, 1, [0, 1, 2, 3, 4])["pass"])
        after[1, 2, 3] = torch.nextafter(after[1, 2, 3], torch.tensor(1e9))
        r = J.judge_slots_preserved(before, after, 1, [0, 1, 2, 3, 4])
        self.assertFalse(r["pass"])
        self.assertEqual(r["checks"][0]["changed_slots"], [2])
        self.assertFalse(J.judge_slots_preserved(before, after.double(), 1, [0])["pass"])
        with self.assertRaises(J.JudgeInputError):
            J.judge_slots_preserved(before, before, 1, [])
        with self.assertRaises(J.JudgeInputError):
            J.judge_slots_preserved(before, before, 1, [6])


class Numeric(unittest.TestCase):
    def setUp(self):
        self.gold = torch.ones(100)

    def pert(self, d):
        n = self.gold.clone()
        n[0] += d
        return n

    def test_rel_l2_just_below_and_above(self):
        self.assertTrue(J.judge_numeric(self.pert(0.28), self.gold, 0.029)["pass"])  # rel_l2 0.028
        r = J.judge_numeric(self.pert(0.30), self.gold, 0.029)  # 0.030
        self.assertFalse(r["pass"])
        self.assertFalse(names(r)["rel_l2"]["pass"])

    def test_threshold_is_inclusive(self):
        n = self.pert(0.25)
        m = J.tensor_metrics(n, self.gold)["rel_l2"]
        self.assertTrue(J.judge_numeric(n, self.gold, m)["pass"])
        self.assertFalse(J.judge_numeric(n, self.gold, math.nextafter(m, 0.0))["pass"])

    def test_rel_max_loose(self):
        n = self.pert(0.2)  # rel_l2 0.02, rel_max 0.2 (+ f32 rounding)
        self.assertTrue(J.judge_numeric(n, self.gold, 0.029, 0.25)["pass"])
        r = J.judge_numeric(n, self.gold, 0.029, 0.15)
        self.assertFalse(r["pass"])
        self.assertFalse(names(r)["rel_max_loose"]["pass"])
        self.assertTrue(J.judge_numeric(n, self.gold, 0.029, None)["pass"])  # rel_max recorded only
        self.assertNotIn("rel_max_loose", names(J.judge_numeric(n, self.gold, 0.029, None)))

    def test_nan_and_shape(self):
        n = self.gold.clone()
        n[5] = float("nan")
        r = J.judge_numeric(n, self.gold, 0.5, 0.5)
        self.assertFalse(r["pass"])
        self.assertFalse(names(r)["finite"]["pass"])
        self.assertFalse(names(r)["rel_l2"]["pass"])  # NaN never passes
        self.assertFalse(J.judge_numeric(self.gold[:99], self.gold, 0.5)["pass"])

    def test_zero_gold(self):
        z = torch.zeros(4)
        self.assertTrue(J.judge_numeric(z.clone(), z, 0.01, 0.01)["pass"])
        self.assertFalse(J.judge_numeric(z + 1e-9, z, 0.01)["pass"])


class Router(unittest.TestCase):
    E = 16

    def case(self, gap, npu_set=(0, 1, 2, 3, 4, 5, 6, 8), ties=False):
        """one token: experts 0-7 at 10.0, expert 8 at 10-gap (9th)"""
        lg = torch.zeros(1, self.E, dtype=torch.float32)
        lg[0, :8] = 10.0
        lg[0, 8] = 10.0 - gap
        gold_idx = torch.arange(8)[None]
        return lg, gold_idx, torch.tensor([list(npu_set)])

    def test_no_mismatch(self):
        lg, gi, _ = self.case(0.5)
        r = J.judge_router(lg, gi, gi.clone())
        self.assertTrue(r["pass"])
        self.assertEqual(r["record"]["mismatched_tokens"], 0)

    def test_mismatch_gap_boundary(self):
        for gap, ok in ((0.0, True), (0.03125, True), (0.0625, True), (0.09375, False), (0.5, False)):
            lg, gi, ni = self.case(gap)
            r = J.judge_router(lg, gi, ni)
            self.assertEqual(r["pass"], ok, gap)
            self.assertEqual(r["record"]["mismatched_tokens"], 1)
            self.assertEqual(r["record"]["exempted_tokens"], 1 if ok else 0)
            self.assertEqual(r["record"]["band_fraction"], 1.0 if ok else 0.0)

    def test_order_within_set_is_irrelevant(self):
        lg, gi, _ = self.case(0.5)
        self.assertTrue(J.judge_router(lg, gi, torch.tensor([[7, 6, 5, 4, 3, 2, 1, 0]]))["pass"])

    def test_duplicate_and_out_of_range_ids(self):
        lg, gi, _ = self.case(0.0)  # gap 0 would exempt a plain mismatch, but invalid ids are never exempt
        r = J.judge_router(lg, gi, torch.tensor([[0, 1, 2, 3, 4, 5, 6, 6]]))
        self.assertFalse(r["pass"])
        self.assertEqual(r["record"]["invalid_id_tokens"], 1)
        r = J.judge_router(lg, gi, torch.tensor([[0, 1, 2, 3, 4, 5, 6, 99]]))
        self.assertFalse(r["pass"])
        self.assertEqual(r["record"]["invalid_id_tokens"], 1)
        r = J.judge_router(lg, gi, torch.tensor([[0, 1, 2, 3, 4, 5, 6, -1]]))
        self.assertFalse(r["pass"])

    def test_duplicate_id_is_set_mismatch(self):
        lg, gi, _ = self.case(0.5)
        self.assertFalse(J.judge_router(lg, gi, torch.tensor([[0, 1, 2, 3, 4, 5, 6, 6]]))["pass"])

    def test_exempted_fraction_recorded(self):
        lg = torch.zeros(4, self.E, dtype=torch.float32)
        lg[:, :8] = 10.0
        lg[:, 8] = torch.tensor([10.0, 10.0, 9.5, 9.5])  # gaps 0,0,0.5,0.5
        gi = torch.arange(8).repeat(4, 1)
        ni = gi.clone()
        ni[0, 7] = 8  # mismatch with gap 0: exempt
        r = J.judge_router(lg, gi, ni)
        self.assertTrue(r["pass"])
        self.assertEqual((r["record"]["exempted_fraction"], r["record"]["band_fraction"], r["record"]["gap_zero_fraction"]), (0.25, 0.5, 0.5))
        ni[3, 7] = 8  # mismatch with gap 0.5: violation
        self.assertFalse(J.judge_router(lg, gi, ni)["pass"])

    def test_float_ids_rejected(self):
        lg, gi, ni = self.case(0.0)
        with self.assertRaises(J.JudgeInputError):
            J.judge_router(lg, gi, ni.float())


class Indexer(unittest.TestCase):
    RATIO, K, G, T, DELTA = 4, 4, 10, 40, 0.125  # queries t>=19 are sparse (nv=(t+1)//4 > 4); query 39 sees nv=10

    def gold(self):
        return torch.arange(self.G, dtype=torch.float32)[None].repeat(self.T, 1)  # score of group g = g

    def ideal(self, gs):
        out = torch.full((self.T, self.K), -1, dtype=torch.int64)
        for t in range(self.T):
            nv = (t + 1) // self.RATIO
            ids = list(range(nv)) if nv <= self.K else gs[t, :nv].topk(self.K).indices.tolist()
            out[t, : len(ids)] = torch.tensor(ids)
        return out

    def run_(self, gs, groups, delta=None):
        return J.judge_indexer(gs[None], groups[None], self.RATIO, self.K, self.DELTA if delta is None else delta)

    def test_ideal_passes(self):
        gs = self.gold()
        r = self.run_(gs, self.ideal(gs))
        self.assertTrue(r["pass"], r)
        self.assertGreater(r["record"]["sparse_queries"], 0)
        self.assertGreater(r["record"]["dense_queries"], 0)

    def test_must_include_boundary(self):
        # query 39: gold top-4 = {9,8,7,6}, s512 analog = 6. group 7 at s+delta is band (may be dropped), at s+delta+eps must be selected.
        for score7, ok in ((6.0 + self.DELTA, True), (6.0 + self.DELTA + EPS, False)):
            gs = self.gold()
            gs[:, 7] = score7
            g = self.ideal(gs)
            g[39] = torch.tensor([9, 8, 6, 5])  # 7 replaced by 5 (5 stays inside the band: score 5 vs s-delta 5.875 -> must_out!)
            gs[39, 5] = 6.0 - self.DELTA  # put 5 on the lower band edge so only the include side is under test
            r = self.run_(gs, g)
            self.assertEqual(r["pass"], ok, (score7, r["checks"]))
            if not ok:
                self.assertEqual(r["record"]["missing"], 1)

    def test_must_exclude_boundary(self):
        # group 5 selected instead of 6 (6 = s512 itself stays in band). 5 at s-delta is band, at s-delta-eps must be excluded.
        for score5, ok in ((6.0 - self.DELTA, True), (6.0 - self.DELTA - EPS, False)):
            gs = self.gold()
            gs[39, 5] = score5
            g = self.ideal(gs)
            g[39] = torch.tensor([9, 8, 7, 5])
            r = self.run_(gs, g)
            self.assertEqual(r["pass"], ok, (score5, r["checks"]))
            if not ok:
                self.assertEqual(r["record"]["extra"], 1)

    def test_band_fraction_recorded(self):
        gs = self.gold()
        gs[39, 5] = 6.0 - self.DELTA
        gs[39, 7] = 6.0 + self.DELTA
        r = self.run_(gs, self.ideal(gs))
        self.assertTrue(r["pass"])
        self.assertGreater(r["record"]["band_elements"], 0)
        self.assertTrue(0 < r["record"]["band_exempt_fraction"] < 1)

    def test_band_mismatch_counted_but_exempt(self):
        gs = self.gold()
        gs[39, 5] = 6.0 - self.DELTA
        g = self.ideal(gs)
        g[39] = torch.tensor([9, 8, 7, 5])  # 6 -> 5 swap, both in band
        r = self.run_(gs, g)
        self.assertTrue(r["pass"])
        self.assertEqual(r["record"]["band_mismatch_elements"], 2)

    def test_dense_mismatch_one_query(self):
        gs = self.gold()
        g = self.ideal(gs)
        self.assertEqual((10 + 1) // self.RATIO, 2)
        g[10] = torch.tensor([0, -1, -1, -1])  # dense query 10 sees groups {0,1}: one missing
        r = self.run_(gs, g)
        self.assertFalse(r["pass"])
        self.assertEqual(r["record"]["dense_mismatch_queries"], 1)
        self.assertFalse(names(r)["indexer_dense_mismatch_queries"]["pass"])

    def test_dense_selects_incomplete_group(self):
        gs = self.gold()
        g = self.ideal(gs)
        g[10] = torch.tensor([0, 1, 2, -1])  # group 2 is not complete for query 10
        self.assertFalse(self.run_(gs, g)["pass"])

    def test_selected_count_minus_one(self):
        gs = self.gold()
        g = self.ideal(gs)
        g[39] = torch.tensor([9, 8, 7, -1])  # s512 analog (group 6, in band) dropped: no include violation, count 3 != 4
        r = self.run_(gs, g)
        self.assertFalse(r["pass"])
        self.assertEqual((r["record"]["missing"], r["record"]["count_not_k_queries"]), (0, 1))

    def test_duplicate_selection_counts_once(self):
        gs = self.gold()
        g = self.ideal(gs)
        g[39] = torch.tensor([9, 8, 7, 7])
        r = self.run_(gs, g)
        self.assertFalse(r["pass"])
        self.assertEqual(r["record"]["count_not_k_queries"], 1)

    def test_invalid_group_selected_in_sparse(self):
        gs = self.gold()
        g = self.ideal(gs)
        g[20] = torch.tensor([5, 4, 3, 2])  # query 20: nv=5 valid groups 0..4, group 5 not complete
        r = self.run_(gs, g)
        self.assertFalse(r["pass"])
        self.assertGreaterEqual(r["record"]["invalid_selected"], 1)

    def test_out_of_range_id(self):
        gs = self.gold()
        g = self.ideal(gs)
        g[39, 3] = 99
        self.assertFalse(self.run_(gs, g)["pass"])

    def test_bad_inputs(self):
        gs = self.gold()
        with self.assertRaises(J.JudgeInputError):
            J.judge_indexer(gs, self.ideal(gs).float(), 4, 4, 0.1)
        with self.assertRaises(J.JudgeInputError):
            J.judge_indexer(gs, self.ideal(gs), 0, 4, 0.1)


class P5(unittest.TestCase):
    M = 3.5

    def gold(self, margins, n_extra=1):
        rows = len(margins) + n_extra
        tv = torch.zeros(rows, 64)
        tv[:, 0] = 10.0
        tv[: len(margins), 1] = 10.0 - torch.tensor(margins)
        tv[len(margins):, 1] = 9.0
        ti = torch.arange(64)[None].repeat(rows, 1)  # argmax token id = 0 everywhere
        return tv, ti

    def test_all_match(self):
        tv, ti = self.gold([0.0, 1.0, 5.0])
        r = J.judge_margin(tv, ti, torch.zeros(3, dtype=torch.long), self.M)
        self.assertTrue(r["pass"])
        self.assertEqual(r["record"]["argmax_mismatches"], 0)

    def test_margin_boundary(self):
        tv, ti = self.gold([3.5, 3.5 + 2.0 ** -4])
        r = J.judge_margin(tv, ti, torch.tensor([1, 0]), self.M)  # mismatch at margin == m: allowed
        self.assertTrue(r["pass"])
        self.assertEqual(r["record"]["mismatches_within_margin"], 1)
        self.assertEqual(r["record"]["gold_margin_at_mismatch_max"], 3.5)
        r = J.judge_margin(tv, ti, torch.tensor([0, 1]), self.M)  # mismatch at margin m + 1/16: FAIL
        self.assertFalse(r["pass"])
        self.assertEqual(r["checks"][0]["measured"], 1)

    def test_positions_covered(self):
        tv, ti = self.gold([1.0, 1.0, 1.0])  # 4 rows
        self.assertTrue(J.judge_margin(tv, ti, torch.zeros(4, dtype=torch.long), self.M)["pass"])
        self.assertTrue(J.judge_margin(tv, ti, torch.zeros(3, dtype=torch.long), self.M)["pass"])
        self.assertFalse(J.judge_margin(tv, ti, torch.zeros(2, dtype=torch.long), self.M)["pass"])

    def test_delta_nll_recorded(self):
        tv, ti = self.gold([1.0])
        r = J.judge_margin(tv, ti, torch.zeros(1, dtype=torch.long), self.M, torch.tensor([1.5]), torch.tensor([1.0]))
        self.assertEqual(r["record"]["delta_nll_mean"], 0.5)

    def test_greedy_first_divergence(self):
        tv, ti = self.gold([5.0, 2.0, 5.0], n_extra=0)
        r = J.judge_greedy(tv, ti, torch.tensor([0, 0, 0]), self.M)
        self.assertTrue(r["pass"])
        self.assertIsNone(r["record"]["first_divergence"])
        r = J.judge_greedy(tv, ti, torch.tensor([0, 7, 0]), self.M)  # first divergence at margin 2.0 <= 3.5
        self.assertTrue(r["pass"])
        self.assertEqual(r["record"]["first_divergence"], 1)
        r = J.judge_greedy(tv, ti, torch.tensor([7, 7, 7]), self.M)  # first divergence at margin 5.0 > 3.5 -> FAIL
        self.assertFalse(r["pass"])
        r = J.judge_greedy(tv, ti, torch.tensor([0, 7, 7]), self.M)  # later mismatch with margin > m is recorded, not judged
        self.assertTrue(r["pass"])
        self.assertEqual(r["record"]["later_mismatch_margin_over_m"], 1)
        tv2, ti2 = self.gold([3.5, 3.5 + 2.0 ** -4], n_extra=0)
        self.assertTrue(J.judge_greedy(tv2, ti2, torch.tensor([7, 0]), self.M)["pass"])  # margin == m
        self.assertFalse(J.judge_greedy(tv2, ti2, torch.tensor([0, 7]), self.M)["pass"])  # m + 1/16
        self.assertFalse(J.judge_greedy(tv, ti, torch.tensor([0, 0]), self.M)["pass"])  # length mismatch

    def test_token_order(self):
        toks = torch.tensor([5, 6, 7])
        sha = J.ids_sha([5, 6, 7])
        ok = J.judge_token_order(toks, sha, "2026-12-08T10:00:00Z", "2026-12-08T10:00:01Z")
        self.assertTrue(ok["pass"])
        self.assertFalse(J.judge_token_order(toks, sha, "2026-12-08T10:00:01Z", "2026-12-08T10:00:01Z")["pass"])  # not strictly before
        self.assertFalse(J.judge_token_order(toks, sha, "2026-12-08T10:00:02Z", "2026-12-08T10:00:01Z")["pass"])
        self.assertFalse(J.judge_token_order(toks, "0" * 64, "2026-12-08T10:00:00Z", "2026-12-08T10:00:01Z")["pass"])
        self.assertFalse(J.judge_token_order(toks, sha, "yesterday", "2026-12-08T10:00:01Z")["pass"])
        self.assertFalse(J.judge_token_order(toks, sha, None, "2026-12-08T10:00:01Z")["pass"])

    def test_shapes_and_rss(self):
        a, b = {"T": 128, "kind": "prefill"}, {"T": 1, "kind": "decode"}
        self.assertTrue(J.judge_shapes([a, b], [b, a])["pass"])
        r = J.judge_shapes([a, b], [a])
        self.assertFalse(r["pass"])
        self.assertEqual(r["checks"][0]["measured"], 1)
        self.assertFalse(J.judge_shapes([], [a])["pass"])
        self.assertTrue(J.judge_rss(20.0, 24.0)["pass"])
        self.assertTrue(J.judge_rss(24.0, 24.0)["pass"])
        self.assertFalse(J.judge_rss(24.5, 24.0)["pass"])
        self.assertFalse(J.judge_rss(0, 24.0)["pass"])
        self.assertFalse(J.judge_rss(float("nan"), 24.0)["pass"])
        with self.assertRaises(J.JudgeInputError):
            J.judge_rss(1.0, 0)


class Collective(unittest.TestCase):
    def test_match_and_mismatch(self):
        self.assertTrue(J.judge_collective(2, 2)["pass"])
        self.assertFalse(J.judge_collective(1, 2)["pass"])
        self.assertFalse(J.judge_collective(3, 2)["pass"])

    def test_zero_counter_does_not_match_design(self):
        r = J.judge_collective(0, 2)
        self.assertFalse(r["pass"])
        self.assertEqual(r["checks"][0]["measured"], 0)

    def test_design_zero_rejected(self):
        for bad in (0, -1, None, True, 1.5):
            with self.assertRaises(J.JudgeInputError):
                J.judge_collective(0, bad)

    def test_measured_must_be_real_int(self):
        self.assertFalse(J.judge_collective(None, 2)["pass"])
        self.assertFalse(J.judge_collective(True, 1)["pass"])
        self.assertFalse(J.judge_collective(2.0, 2)["pass"])
        self.assertFalse(J.judge_collective(-2, 2)["pass"])


def synth_tol(golden_sha="0" * 64):
    return {
        "name": "synth", "task": "TASK-103", "status": "FIXED", "basis": {"golden_manifest_sha256": golden_sha},
        "p3_op": {"gdn_block": {"rel_l2": 0.029}, "router": {"selection": "gold set ... gap <= 0.0625"}, "indexer": {"delta_layer": 0.125}},
        "p4_layer": {
            "indexed_attention": {"block_out.rel_l2": 0.037, "hc_out.rel_l2": 0.03, "mlp_out.rel_l2": 0.085,
                                  "rel_max_loose": {"block_out": 0.053, "hc_out": 0.042, "mlp_out": 0.101}},
            "linear_attention": {"block_out.rel_l2": 0.029, "rel_max_loose": {"block_out": 0.091}},
        },
        "p5_model": {"margin_m": 3.5},
    }


class TolResolve(unittest.TestCase):
    def test_resolve(self):
        t = synth_tol()
        self.assertEqual(J.resolve_tol(t, "p4", {"table": "p4_layer", "layer_type": "indexed_attention", "tensor": "mlp_out"})[:2], (0.085, 0.101))
        self.assertEqual(J.resolve_tol(t, "p3", {"table": "p3_op", "block": "gdn_block"})[:2], (0.029, None))
        self.assertEqual(J.resolve_tol(t, "p3", {"table": "p3_op", "block": "rmsnorm_linear_bf16_small_ops", "layer_type": "linear_attention",
                                                 "tensor": "block_out"})[:2], (0.029, 0.091))

    def test_bad_specs_rejected(self):
        t = synth_tol()
        for gate, spec in (("p4", {"table": "p3_op", "block": "gdn_block"}), ("p3", {"table": "p4_layer", "layer_type": "indexed_attention", "tensor": "mlp_out"}),
                           ("p4", {"table": "p4_layer", "layer_type": "indexed_attention", "tensor": "ple_out"}),
                           ("p3", {"table": "p3_op", "block": "nope"}), ("p4", {})):
            with self.assertRaises(J.JudgeInputError, msg=(gate, spec)):
                J.resolve_tol(t, gate, spec)

    def test_injection_requirement(self):
        self.assertEqual(J.needs_injection({"table": "p4_layer", "layer_type": "indexed_attention", "tensor": "block_out"}), (False, True))
        self.assertEqual(J.needs_injection({"table": "p4_layer", "layer_type": "linear_attention", "tensor": "mlp_out"}), (True, False))
        self.assertEqual(J.needs_injection({"table": "p3_op", "block": "gdn_block"}), (False, False))

    @unittest.skipUnless(os.path.isfile(REAL_TOL), "real tol file not present")
    def test_real_tol_pinned(self):
        tol, sha = J.load_tol(REAL_TOL)
        self.assertEqual(sha, J.TOL_SHA256_EXPECTED)
        for gate, spec in (("p4", {"table": "p4_layer", "layer_type": lt, "tensor": t}) for lt in ("linear_attention", "linear_attention_ple", "indexed_attention")
                           for t in ("block_out", "hc_out", "mlp_out")):
            J.resolve_tol(tol, gate, spec)
        self.assertEqual(float(tol["p5_model"]["margin_m"]), 3.5)
        self.assertEqual(float(tol["p3_op"]["indexer"]["delta_layer"]), 0.12)


# ------------------------------------------------------------------------------------------------ CLI end to end (synthetic golden + NPU dir)
class Cli(unittest.TestCase):
    T, E, G, D = 40, 16, 10, 8

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.addCleanup(self._td.cleanup)
        torch.manual_seed(0)
        self.gdir, self.ndir = os.path.join(self.td, "golden"), os.path.join(self.td, "npu")
        os.makedirs(self.gdir)
        os.makedirs(self.ndir)
        T, E, G, D = self.T, self.E, self.G, self.D
        self.logits = torch.zeros(T, E, dtype=torch.bfloat16)
        self.logits[:, :8] = 10.0
        self.logits[:, 8] = 9.5
        self.scores = torch.arange(G, dtype=torch.float32)[None].repeat(T, 1)
        self.layer = {
            "block_out": torch.randn(1, T, D).to(torch.bfloat16), "router_logits": self.logits, "router_topk_idx": torch.arange(8)[None].repeat(T, 1),
            "indexer_scores": self.scores[None].clone(),
        }
        self.embed = {"embed_out": torch.randn(1, T, D).to(torch.bfloat16)}
        self.final = {"top_val": torch.zeros(T, 64), "top_idx": torch.arange(64)[None].repeat(T, 1), "nll": torch.ones(T - 1)}
        self.final["top_val"][:, 0] = 10.0
        self.final["top_val"][:, 1] = 5.0  # margin 5 > 3.5 everywhere
        man = {"layers": {"0": {"S0": self._save_g("S0/layer_00.pt", self.layer)}}, "embed": {"S0": self._save_g("S0/embed.pt", self.embed)},
               "final": {"S0": self._save_g("S0/final.pt", self.final)}, "mtp": {}}
        self.man_path = os.path.join(self.gdir, "golden_manifest.json")
        json.dump(man, open(self.man_path, "w"))
        self.tol_path = os.path.join(self.td, "tol.json")
        json.dump(synth_tol(J.sha256_file(self.man_path)), open(self.tol_path, "w"))
        self.tol_sha = J.sha256_file(self.tol_path)
        self.records = []

    def _save_g(self, rel, tensors):
        p = os.path.join(self.gdir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(tensors, p)
        return {"file": rel, "sha256": J.sha256_file(p), "bytes": os.path.getsize(p)}

    def add(self, rid, typ, cold, hot=None, collective=True, input_source="golden", **extra):
        hot = cold if hot is None else hot
        for tag, tens in (("cold", cold), ("hot", hot)):
            torch.save(tens, os.path.join(self.ndir, f"{rid}.{tag}.pt"))
        rec = {"id": rid, "type": typ, "cold_file": f"{rid}.cold.pt", "hot_file": f"{rid}.hot.pt", "compile_fail": 0, "input_source": input_source,
               "tensors": {k: {"shape": list(t.shape), "dtype": str(t.dtype)} for k, t in cold.items()}}
        if collective:
            rec["collective"] = {"measured": 2, "design_key": "tp2_block", "counter_source": "run.log:12"}
        rec.update(extra)
        self.records.append(rec)
        return rec

    def write_meta(self, gate, **extra):
        meta = {"format": J.FORMAT, "gate": gate, "env_freeze_sha256": "ab" * 32, "indexer_geometry": {"ratio": 4, "k": 4}, "records": self.records}
        meta.update(extra)
        json.dump(meta, open(os.path.join(self.ndir, "npu_meta.json"), "w"))

    def p4_records(self):
        g = self.layer
        self.add("blk", "numeric", {"block_out": g["block_out"].float().add(0.001).to(torch.bfloat16)}, gold={"kind": "layer", "layer": 0, "input": "S0", "key": "block_out"},
                 tol={"table": "p4_layer", "layer_type": "indexed_attention", "tensor": "block_out"}, injected_sparse_indices=True)
        self.add("emb", "exact", {"embed_out": self.embed["embed_out"].clone()}, gold={"kind": "embed", "input": "S0", "key": "embed_out"})
        self.add("rt", "router", {"router_topk_idx": g["router_topk_idx"].clone()}, gold={"kind": "layer", "layer": 0, "input": "S0"})
        ideal = torch.full((self.T, 4), -1, dtype=torch.int64)
        for t in range(self.T):
            nv = (t + 1) // 4
            ids = list(range(nv)) if nv <= 4 else self.scores[t, :nv].topk(4).indices.tolist()
            ideal[t, : len(ids)] = torch.tensor(ids)
        self.add("idx", "indexer", {"indexer_groups": ideal}, gold={"kind": "layer", "layer": 0, "input": "S0"})
        st = torch.randn(1, 6, 3)
        after = st.clone()
        after[:, 5] += 1
        self.add("kv", "state_preserve", {"before": st, "after": after}, collective=False, dim=1, preserve_slots=[0, 1, 2, 3, 4])
        # collective not applicable record
        self.records[-1]["collective"] = {"applicable": False, "reason": "single-chip state op"}

    def cli(self, gate, out=None, extra=None, tol=None, expect_sha=None):
        out = out or os.path.join(self.td, f"{gate}.json")
        args = ["--gate", gate, "--tol", tol or self.tol_path, "--golden-manifest", self.man_path, "--npu", self.ndir, "--out", out,
                "--expect-tol-sha", expect_sha or self.tol_sha, "--collective-design", json.dumps({"tp2_block": 2})] + (extra or [])
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            rc = J.main(args)
        return rc, out, err.getvalue()

    def test_p4_pass_and_artifact_fields(self):
        self.p4_records()
        self.write_meta("p4")
        rc, out, err = self.cli("p4")
        doc = json.load(open(out))
        self.assertEqual(rc, 0, (err, [(i["id"], i["error"], [c for c in i["checks"] if not c["pass"]]) for i in doc["items"]]))
        self.assertEqual(doc["status"], "PASS")
        self.assertEqual(doc["tol"]["sha256"], self.tol_sha)
        self.assertEqual(doc["golden"]["sha256"], J.sha256_file(self.man_path))
        self.assertEqual(doc["env"]["freeze_sha256"], "ab" * 32)
        self.assertEqual(doc["judge"]["sha256"], J.sha256_file(J.__file__))
        self.assertEqual(doc["summary"]["records"], 5)
        self.assertTrue(all(i["pass"] and i["checks"] for i in doc["items"]))

    def test_overwrite_refused(self):
        self.p4_records()
        self.write_meta("p4")
        rc, out, _ = self.cli("p4")
        self.assertEqual(rc, 0)
        before = open(out).read()
        rc2, _, err = self.cli("p4", out=out)
        self.assertEqual(rc2, 2)
        self.assertIn("not overwritten", err)
        self.assertEqual(open(out).read(), before)
        self.assertEqual([f for f in os.listdir(self.td) if f.endswith(".tmp")], [])

    def test_tol_sha_mismatch_rc2(self):
        self.p4_records()
        self.write_meta("p4")
        rc, out, err = self.cli("p4", expect_sha="0" * 64)
        self.assertEqual(rc, 2)
        self.assertIn("tol sha256 mismatch", err)
        self.assertFalse(os.path.exists(out))
        tampered = os.path.join(self.td, "tol2.json")
        t = synth_tol(J.sha256_file(self.man_path))
        t["p4_layer"]["indexed_attention"]["block_out.rel_l2"] = 9.0
        json.dump(t, open(tampered, "w"))
        rc, out, err = self.cli("p4", tol=tampered)  # tampered file against the sha of the original
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(out))

    def test_default_pin_is_the_real_tol_sha(self):
        self.p4_records()
        self.write_meta("p4")
        args = ["--gate", "p4", "--tol", self.tol_path, "--golden-manifest", self.man_path, "--npu", self.ndir, "--out", os.path.join(self.td, "x.json")]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(J.main(args), 2)  # synthetic tol vs the built-in TOL_SHA256_EXPECTED

    def test_golden_manifest_sha_mismatch_rc2(self):
        self.p4_records()
        self.write_meta("p4")
        with open(self.man_path, "a") as f:
            f.write(" ")
        rc, out, err = self.cli("p4")
        self.assertEqual(rc, 2)
        self.assertIn("golden manifest sha256 mismatch", err)

    def test_fail_paths_write_fail_artifact(self):
        self.p4_records()
        bad = self.records[0]
        hot = torch.load(os.path.join(self.ndir, bad["hot_file"]))
        hot["block_out"] = hot["block_out"].float().add(1e-2).to(torch.bfloat16)  # cold != hot
        torch.save(hot, os.path.join(self.ndir, bad["hot_file"]))
        self.records[1]["compile_fail"] = 1
        self.records[2]["collective"]["measured"] = 1  # != design 2
        self.write_meta("p4")
        rc, out, _ = self.cli("p4")
        doc = json.load(open(out))
        self.assertEqual(rc, 1)
        self.assertEqual(doc["status"], "FAIL")
        self.assertEqual(sorted(doc["summary"]["failed_ids"]), ["blk", "emb", "rt"])

    def test_numeric_over_tol_and_missing_injection_flag(self):
        self.p4_records()
        self.records[0]["injected_sparse_indices"] = False
        self.write_meta("p4")
        rc, out, _ = self.cli("p4")
        self.assertEqual(rc, 1)
        blk = [i for i in json.load(open(out))["items"] if i["id"] == "blk"][0]
        self.assertFalse({c["name"]: c for c in blk["checks"]}["injected_gold_sparse_indices"]["pass"])

    def test_input_source_not_golden_fails(self):
        self.p4_records()
        self.records[2]["input_source"] = "npu_previous_layer"
        self.write_meta("p4")
        rc, out, _ = self.cli("p4")
        self.assertEqual(rc, 1)

    def test_missing_npu_file_fails_item_not_crash(self):
        self.p4_records()
        os.unlink(os.path.join(self.ndir, self.records[1]["cold_file"]))
        self.write_meta("p4")
        rc, out, _ = self.cli("p4")
        doc = json.load(open(out))
        self.assertEqual(rc, 1)
        self.assertIn("FileNotFoundError", [i for i in doc["items"] if i["id"] == "emb"][0]["error"])

    def test_golden_file_tamper_fails_item(self):
        self.p4_records()
        with open(os.path.join(self.gdir, "S0/embed.pt"), "ab") as f:
            f.write(b"x")
        self.write_meta("p4")
        rc, out, _ = self.cli("p4")
        self.assertEqual(rc, 1)

    def test_design_zero_and_unknown_key_rc2(self):
        self.p4_records()
        self.write_meta("p4")
        rc, _, err = self.cli("p4", extra=["--collective-design", json.dumps({"tp2_block": 0})])
        self.assertEqual(rc, 2)
        rc, _, err = self.cli("p4", out=os.path.join(self.td, "o2.json"), extra=["--collective-design", json.dumps({"other": 2})])
        self.assertEqual(rc, 2)

    def test_empty_records_and_expected_ids(self):
        self.write_meta("p4")
        rc, out, _ = self.cli("p4")
        self.assertEqual(rc, 1)  # no vacuous PASS
        self.p4_records()
        self.write_meta("p4")
        ids = os.path.join(self.td, "ids.json")
        json.dump(["blk", "emb", "rt", "idx"], open(ids, "w"))  # kv missing from the expectation
        rc, out, _ = self.cli("p4", out=os.path.join(self.td, "o3.json"), extra=["--expect-records", ids])
        self.assertEqual(rc, 1)
        json.dump(["blk", "emb", "rt", "idx", "kv"], open(ids, "w"))
        rc, out, _ = self.cli("p4", out=os.path.join(self.td, "o4.json"), extra=["--expect-records", ids])
        self.assertEqual(rc, 0)

    def test_gate_mismatch_and_wrong_type_rc2(self):
        self.p4_records()
        self.write_meta("p3")
        rc, _, err = self.cli("p4")
        self.assertEqual(rc, 2)
        self.write_meta("p5")
        rc, _, err = self.cli("p5", extra=["--rss-limit-gib", "24"])  # p4 record types are not allowed in p5
        self.assertEqual(rc, 2)

    def test_p5_pass_and_fail(self):
        T = self.T
        argmax = torch.zeros(T - 1, dtype=torch.long)
        argmax[3] = 7  # mismatch with gold margin 5 > 3.5 -> must FAIL
        self.add("tf_ok", "p5_teacher_forced", {"argmax": torch.zeros(T - 1, dtype=torch.long), "nll": torch.ones(T - 1)}, collective=False, input_source="x",
                 gold={"kind": "final", "input": "S0"})
        tokens = torch.tensor([0, 7, 0])
        tf = {"top_val": torch.tensor([[10.0, 5.0], [10.0, 9.0], [10.0, 5.0]]), "top_idx": torch.tensor([[0, 1], [0, 1], [0, 1]])}  # first divergence margin 1.0
        torch.save(tf, os.path.join(self.ndir, "tf.pt"))
        self.add("greedy", "p5_greedy", {"tokens": tokens}, collective=False, cpu_tf_file="tf.pt", cpu_tf_sha256=J.sha256_file(os.path.join(self.ndir, "tf.pt")),
                 npu_tokens_sha256=J.ids_sha([0, 7, 0]), npu_tokens_recorded_utc="2026-12-08T10:00:00Z", cpu_tf_started_utc="2026-12-08T10:05:00Z")
        shapes = {"enumerated": [{"T": 128}, {"T": 1}], "compiled": [{"T": 1}, {"T": 128}]}
        self.write_meta("p5", shapes=shapes, short_run={"rss_peak_gib": 12.5, "compile_fail": 0, "steps": 4})
        rc, out, err = self.cli("p5", extra=["--rss-limit-gib", "24"])
        doc = json.load(open(out))
        self.assertEqual(rc, 0, (err, doc["items"], doc["global_checks"]))
        # failing variants, each judged from a fresh artifact path
        self.write_meta("p5", shapes={"enumerated": [{"T": 128}, {"T": 1}], "compiled": [{"T": 1}]}, short_run={"rss_peak_gib": 12.5, "compile_fail": 0, "steps": 4})
        rc, out, _ = self.cli("p5", out=os.path.join(self.td, "p5b.json"), extra=["--rss-limit-gib", "24"])
        self.assertEqual(rc, 1)
        self.write_meta("p5", shapes=shapes, short_run={"rss_peak_gib": 30.0, "compile_fail": 0, "steps": 4})
        rc, out, _ = self.cli("p5", out=os.path.join(self.td, "p5c.json"), extra=["--rss-limit-gib", "24"])
        self.assertEqual(rc, 1)
        self.write_meta("p5", shapes=shapes, short_run={"rss_peak_gib": 12.5, "compile_fail": 1, "steps": 4})
        rc, out, _ = self.cli("p5", out=os.path.join(self.td, "p5d.json"), extra=["--rss-limit-gib", "24"])
        self.assertEqual(rc, 1)
        # teacher-forced mismatch with margin 5 > m
        self.records[0] = dict(self.records[0])
        bad = {"argmax": argmax, "nll": torch.ones(T - 1)}
        torch.save(bad, os.path.join(self.ndir, "tf_ok.cold.pt"))
        torch.save(bad, os.path.join(self.ndir, "tf_ok.hot.pt"))
        self.write_meta("p5", shapes=shapes, short_run={"rss_peak_gib": 12.5, "compile_fail": 0, "steps": 4})
        rc, out, _ = self.cli("p5", out=os.path.join(self.td, "p5e.json"), extra=["--rss-limit-gib", "24"])
        self.assertEqual(rc, 1)
        # NPU token sha recorded after CPU teacher forcing started
        self.records[1]["npu_tokens_recorded_utc"] = "2026-12-08T10:06:00Z"
        self.records[0]["compile_fail"] = 0
        torch.save({"argmax": torch.zeros(T - 1, dtype=torch.long), "nll": torch.ones(T - 1)}, os.path.join(self.ndir, "tf_ok.cold.pt"))
        torch.save({"argmax": torch.zeros(T - 1, dtype=torch.long), "nll": torch.ones(T - 1)}, os.path.join(self.ndir, "tf_ok.hot.pt"))
        self.write_meta("p5", shapes=shapes, short_run={"rss_peak_gib": 12.5, "compile_fail": 0, "steps": 4})
        rc, out, _ = self.cli("p5", out=os.path.join(self.td, "p5f.json"), extra=["--rss-limit-gib", "24"])
        doc = json.load(open(out))
        self.assertEqual(rc, 1)
        self.assertEqual(doc["summary"]["failed_ids"], ["greedy"])

    def test_p5_requires_rss_limit(self):
        self.write_meta("p5")
        rc, _, err = self.cli("p5")
        self.assertEqual(rc, 2)

    def test_p3_gold_rows_file_indexer_offset_and_logits_margin(self):
        T, D = self.T, self.D
        gold_layer = {"kind": "layer", "layer": 0, "input": "S0"}
        last = self.layer["block_out"][:, -1].clone()  # [1, D]: decode judges the golden LAST row
        self.add("dec", "numeric", {"out0": last}, key="out0", gold=dict(gold_layer, key="block_out", rows=[-1, None], reshape_to_npu=True),
                 tol={"table": "p3_op", "block": "gdn_block"})
        ref = torch.randn(2, 5).to(torch.bfloat16)
        p = os.path.join(self.td, "ref.pt")
        torch.save({"r": ref}, p)
        gfile = {"kind": "file", "file": p, "sha256": J.sha256_file(p), "key": "r"}
        self.add("fil", "exact", {"out0": ref.clone()}, key="out0", gold=gfile)
        # prefill bucket padded with zero rows: npu has 5 rows (2 real), gold file has 5 rows whose real rows are the first 2 -> npu_rows [0,2] + gold rows [0,2] along dim 0
        pad = torch.cat([ref, torch.zeros(3, 5, dtype=ref.dtype)])
        refpad = torch.cat([ref, torch.ones(3, 5, dtype=ref.dtype)])
        p2 = os.path.join(self.td, "refpad.pt")
        torch.save({"r": refpad}, p2)
        self.add("pad", "exact", {"out0": pad}, key="out0", npu_rows=[0, 2], gold=gfile)
        self.add("pad2", "exact", {"out0": pad}, key="out0", npu_rows=[0, 2],
                 gold={"kind": "file", "file": p2, "sha256": J.sha256_file(p2), "key": "r", "rows": [0, 2], "rows_dim": 0})
        t = T - 1
        ids = self.scores[t, : (t + 1) // 4].topk(4).indices
        self.add("ix", "indexer", {"out2": ids[None].long()}, key="out2", gold=dict(gold_layer, rows=[-1, None], query_offset=t))
        logits = torch.zeros(1, 100)
        logits[0, 0] = 5.0  # gold top_idx[:, 0] == 0
        self.add("lm", "logits_margin", {"out0": logits}, key="out0", gold={"kind": "final", "input": "S0", "rows": [-1, None]})
        self.write_meta("p3")
        rc, out, err = self.cli("p3")
        doc = json.load(open(out))
        self.assertEqual(rc, 0, (err, [(i["id"], i["error"], [c for c in i["checks"] if not c["pass"]]) for i in doc["items"]]))
        ix = [i for i in doc["items"] if i["id"] == "ix"][0]
        self.assertEqual(ix["record"]["sparse_queries"], 1)  # query_offset made the single judged row position 39 (nv = 10 > K = 4)
        # failing variants: wrong logits argmax at gold margin 5 > 3.5, wrong file sha, last-row mismatch
        self.records.clear()
        wrong = torch.zeros(1, 100)
        wrong[0, 3] = 5.0
        self.add("lm", "logits_margin", {"out0": wrong}, key="out0", gold={"kind": "final", "input": "S0", "rows": [-1, None]})
        self.add("bad", "exact", {"out0": ref.clone()}, key="out0", gold=dict(gfile, sha256="0" * 64))
        self.add("dec", "numeric", {"out0": self.layer["block_out"][:, 0].clone()}, key="out0",
                 gold=dict(gold_layer, key="block_out", rows=[-1, None], reshape_to_npu=True), tol={"table": "p3_op", "block": "gdn_block"})
        self.write_meta("p3")
        rc, out, _ = self.cli("p3", out=os.path.join(self.td, "p3f.json"))
        self.assertEqual(rc, 1)
        self.assertEqual(sorted(json.load(open(out))["summary"]["failed_ids"]), ["bad", "dec", "lm"])

    def test_p3_state_preserve_except_before_gold_exempt_and_int16_router(self):
        na = {"applicable": False, "reason": "unit test: no collective"}
        before = torch.randn(6, 3)
        pb = os.path.join(self.td, "before.pt")
        torch.save({"state": before}, pb)
        bg = {"kind": "file", "file": pb, "sha256": J.sha256_file(pb), "key": "state"}
        after = before.clone()
        after[2] += 1  # slot 2 is the written slot
        self.add("sp", "state_preserve", {"after": after}, collective=False, after_key="after", dim=0, preserve_except=[2], before_gold=bg)
        self.records[-1]["collective"] = na
        zero = torch.zeros(4, dtype=torch.int32)
        self.add("ex", "exact", {"out0": zero}, key="out0", input_source="synthetic", input_source_exempt_reason="state reset has no data input",
                 gold={"kind": "file", "file": pb, "sha256": J.sha256_file(pb), "key": "state"})  # gold differs: the exempt reason must not hide a wrong value
        ids16 = self.layer["router_topk_idx"].to(torch.int16)
        self.add("rt", "router", {"out2": ids16}, key="out2", gold={"kind": "layer", "layer": 0, "input": "S0"})
        self.write_meta("p3")
        rc, out, _ = self.cli("p3")
        by = {i["id"]: i for i in json.load(open(out))["items"]}
        self.assertTrue(by["sp"]["pass"] and by["rt"]["pass"], by)
        self.assertFalse(by["ex"]["pass"])  # value check fails, but not because of the input-source check
        self.assertTrue({c["name"]: c for c in by["ex"]["checks"]}["input_source_exempt"]["pass"])
        # a stray write in a preserved slot is caught; the exemption is not honoured for numeric records
        self.records.clear()
        bad = after.clone()
        bad[4] += 1
        self.add("sp", "state_preserve", {"after": bad}, collective=False, after_key="after", dim=0, preserve_except=[2], before_gold=bg)
        self.records[-1]["collective"] = na
        self.add("nm", "numeric", {"block_out": self.layer["block_out"].clone()}, input_source="synthetic", input_source_exempt_reason="x",
                 gold={"kind": "layer", "layer": 0, "input": "S0", "key": "block_out"}, tol={"table": "p3_op", "block": "gdn_block"})
        self.write_meta("p3")
        rc, out, _ = self.cli("p3", out=os.path.join(self.td, "p3g.json"))
        self.assertEqual(sorted(json.load(open(out))["summary"]["failed_ids"]), ["nm", "sp"])


if __name__ == "__main__":
    unittest.main()
