#!/usr/bin/env python3
"""CPU test of warmup_a.py over batch_engine_a.FakeBackend (DEC-092 Selected Approach 2); no torch / furiosa, < 30 s.

  python3 serving/qwen4_port/engine/test_warmup_a.py

1. Deterministic: two warm-ups of fresh engines -> identical call list (walls aside) and identical op order / counters, per layout 2 / 4 / B4x2.
2. Chunk classes of the warm prompts by state.plan_chunks = every (bucket, chunk 0 / later) class; KN-025 table: warm-up shapes == every shape the batch
   arm can call (prefill of prompt lengths 1..32767 + enumerate_batch_shapes of the layout, on14 levers), per layout.
3. verify: same order + S2 traffic after warm-up without a new trace -> valid; a fill process that ran one extra prefill first (other op order) -> invalid;
   a warm-up without the 1024-tail prompt then a 3072 prompt in traffic -> new trace -> invalid (and classes incomplete); no end snapshot -> invalid.
"""
from __future__ import annotations

import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["T106_CS_SITES"] = "U12:decode,ATT:decode"  # DEC-088 on14 value (engine.cs_select reads it)
import batch_engine_a as BA  # noqa: E402
import engine as eng  # noqa: E402
import s2_scheduler as SS  # noqa: E402
import warmup_a as W  # noqa: E402

S = eng.S
LEV = {k: True for k in eng.LEVERS}
LAYERS = list(range(S.NUM_LAYERS))


def fake_bea(slots: int) -> BA.BatchEngineA:
    return BA.BatchEngineA(None, slots, backend=BA.FakeBackend(BA.POOL_SPLIT[slots], S, decode_ms=0.0, prefill_us_per_tok=0.0, row_us=0.0))


def strip(rec: dict) -> list:
    return [{k: v for k, v in c.items() if k != "wall_ns"} for c in rec["calls"]]


def traffic(bea, lengths) -> None:
    sch = SS.S2Scheduler(bea, SS.Policy("S2", 2, True, True))
    t = time.perf_counter_ns()
    for i, L in enumerate(lengths):
        sch.submit(SS.Request(i, W.warm_ids(L), t + i, 5))
    done = sch.run()
    assert all(r.failure is None for r in done), [r.failure for r in done]


class WarmupTest(unittest.TestCase):
    def test_1_deterministic(self):
        for slots in (2, 4, 8):
            a, b = W.warmup(fake_bea(slots)), W.warmup(fake_bea(slots))
            self.assertEqual(strip(a), strip(b))
            self.assertEqual(a["after"], b["after"])
            self.assertEqual(a["before"]["op_order_len"], 0)
            self.assertGreater(a["after"]["trace_tokens"], 0)
            ops = [c["op"] for c in a["calls"]]
            self.assertEqual(ops, ["prefill", "prefill", "prefill", "admit"] + ["admit"] * (len(BA.POOL_SPLIT[slots]) - 1) + ["step", "release", "reset"])
            self.assertEqual(sorted(c["pool"] for c in a["calls"] if c["op"] == "admit"), list(range(len(BA.POOL_SPLIT[slots]))))
            step = next(c for c in a["calls"] if c["op"] == "step")
            self.assertEqual(step["pools"], list(range(len(BA.POOL_SPLIT[slots]))))
            self.assertEqual(W.plan(BA.POOL_SPLIT[slots]), W.plan(BA.POOL_SPLIT[slots]))

    def test_2_classes_and_kn025_table(self):
        self.assertEqual(W.chunk_classes(S, W.WARM_PROMPTS), sorted((P, f) for P in S.BUCKETS for f in (True, False)))
        self.assertEqual([[c.P for c in S.plan_chunks(L)] for L in W.WARM_PROMPTS], [[256], [1024], [2048, 1024], [2048, 2048, 256]])
        for slots in (2, 4, 8):
            bea = fake_bea(slots)
            rec = W.warmup(bea)
            self.assertTrue(rec["classes_complete"])
            self.assertEqual(bea.busy(), [])
            self.assertIsNone(bea.staging)
            self.assertIsNotNone(bea.pre_reset)
            for merge in (True, False):
                cov = W.coverage(rec, eng, LAYERS, LEV, merge)
                self.assertTrue(cov["pass"], (slots, merge, cov["missing"], cov["extra"]))
                self.assertGreater(cov["callable"], 30)
        partial = W.warmup(fake_bea(4), prompts=(256, 1024, 4352))
        cov = W.coverage(partial, eng, LAYERS, LEV)
        self.assertFalse(partial["classes_complete"])
        self.assertFalse(cov["pass"])  # the 1024 tail (sparse P1024 prefill: U10 / U11b at P1024) is missing
        self.assertTrue(any(s == "P1024" and u == "U10" for u, s in cov["missing"]), cov["missing"])

    def test_3_verify(self):
        fill_bea = fake_bea(4)
        fill = W.warmup(fill_bea)
        traffic(fill_bea, [37, 1024, 2100, 4352, 3072, 300])
        W.mark_end(fill, fill_bea)
        self.assertTrue(W.verify(fill, fill)["valid"])

        bea = fake_bea(4)
        rec = W.warmup(bea)
        traffic(bea, [4352, 37, 3072, 1, 2048])
        W.mark_end(rec, bea)
        v = W.verify(rec, fill)
        self.assertTrue(v["valid"], v)
        self.assertEqual((v["new_traces"], v["new_programs"]), (0, []))

        other = fake_bea(4)  # a process that met one prefill before its warm-up: other op order
        other.admit(0, W.warm_ids(1024))
        other.release(0)
        rec_o = W.warmup(other)
        W.mark_end(rec_o, other)
        v = W.verify(rec_o, fill)
        self.assertFalse(v["valid"])
        self.assertFalse(v["op_order_equal"])
        self.assertEqual(v["new_traces"], 0)

        part_bea = fake_bea(4)  # warm-up without the 1024-tail prompt, then a 3072 prompt in traffic: one new trace
        part = W.warmup(part_bea, prompts=(256, 1024, 4352))
        traffic(part_bea, [3072])
        W.mark_end(part, part_bea)
        v = W.verify(part, part)
        self.assertFalse(v["valid"])
        self.assertEqual(v["new_traces"], 1)
        self.assertEqual(v["new_programs"], ["P1024_cN"])
        self.assertIn("new traces after warm-up", v["reasons"])

        rec["end"] = None
        self.assertFalse(W.verify(rec, fill)["valid"])
        busy = fake_bea(4)
        busy.admit(0, W.warm_ids(10))
        with self.assertRaises(RuntimeError):
            W.warmup(busy)  # not right after creation (a row in use)


if __name__ == "__main__":
    unittest.main(verbosity=2)
