#!/usr/bin/env python3
"""CPU test of s2_scheduler.py over batch_engine_a.FakeBackend (DEC-092 Selected Approach 1, design draft section 7 row 3); no torch / furiosa, < 30 s.

  python3 serving/qwen4_port/engine/test_s2_scheduler.py

1. Invariants over random open-loop traffic (slots 4 / 8, S2 k in {0, 1, 2, 4} x eager reset x fragments): no batched step without an active row, one
   staging request at a time, every live (migrated) region's row active in every step (no padding step between migration and activation), positions
   <= 32767, no region-ownership error; tokens = the independent fake rule, cut at the stop token / max_tokens.
2. S1 and S2 (k=0, fragments off, eager off) with a fixed output length: same admission groups / rows and end order / tokens as serve_bench.run_cell_batch
   + serve_cohort_a (the current S1 path, called over the same FakeBackend).
3. Variable stop: a stop token ends a row at the step boundary, the waiting request is admitted on that row by the very next piece.
4. interleaved_decode, hand counts: k=2, 2-chunk prompt, no eager reset -> k * 2 = 4; k=1, 3-chunk prompt after an eager reset -> k * (3 - 1) = 2.
5. Position cap 32767 (row ends 'position_cap', its padding position stays 32767), timeouts (running and queued), admission error.
"""
from __future__ import annotations

import os
import random
import sys
import time
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))
import batch_engine_a as BA  # noqa: E402
import engine as eng  # noqa: E402  (no torch at module level; state.py by path)
import s2_scheduler as SS  # noqa: E402
import serve_bench as sb  # noqa: E402  (stdlib only at module level)

S = eng.S


def ids_of(n: int, seed: int = 1) -> list[int]:
    return [(seed * 7919 + i * 104729) % 200000 + 1000 for i in range(n)]


def ref_tokens(ids: list[int], n: int) -> list[int]:
    """The fake device rule written out independently: token 1 = f(last 8 ids, len), next = g(token, position)."""
    out = [(sum(ids[-8:]) * 31 + len(ids)) % 248000]
    for i in range(n - 1):
        out.append((out[-1] * 1103515245 + len(ids) + i) % 248000)
    return out


def fake_bea(slots: int, decode_ms: float = 0.0) -> BA.BatchEngineA:
    return BA.BatchEngineA(None, slots, backend=BA.FakeBackend(BA.POOL_SPLIT[slots], S, decode_ms=decode_ms, prefill_us_per_tok=0.0, row_us=0.0))


class Watch:
    """Wraps BatchEngineA.decode_batch / begin to check the invariants on every call."""

    def __init__(self, bea):
        self.bea, self.steps, self.max_staging = bea, 0, 0
        fb, dec, beg = bea.backend, bea.decode_batch, bea.begin

        def decode_batch(toks, active):
            assert any(active), "batched step without an active row"
            for r in bea.rows:
                if fb.pools[r.pool]["live"][r.region]:
                    assert active[r.index], f"row {r.index}: live region but a padding row in this step"
            out = dec(toks, active)
            assert all(0 <= p <= SS.MAX_POS for p in bea.last_step["positions"]), bea.last_step["positions"]
            self.steps += 1
            return out

        def begin(row, ids, row_cb=None):
            assert bea.staging is None, "second staging request"
            s = beg(row, ids, row_cb)
            self.max_staging = max(self.max_staging, 1)
            return s

        bea.decode_batch, bea.begin = decode_batch, begin


def check_tokens(tc, req):
    ref = ref_tokens(req.ids, len(req.tokens))
    tc.assertEqual(req.tokens, ref, req.req_id)
    tc.assertFalse(any(t in req.stop for t in req.tokens[:-1]), req.req_id)
    if req.reason == "stop":
        tc.assertIn(req.tokens[-1], req.stop)
    else:
        tc.assertEqual(req.reason, "length", req.req_id)
        tc.assertEqual(len(req.tokens), req.max_tokens)


# ------------------------------------------------------------------------------------------------ S1 path of serve_bench, over the same FakeBackend
class _Rec:
    def __init__(self):
        self.lines = []

    def put(self, kind, **kw):
        self.lines.append((kind, kw))


class _En:
    dry = True

    def __init__(self, bea):
        self.bea = bea

    def admit(self, row, ids):
        return self.bea.admit(row, ids)

    def decode_batch(self, toks, act):
        return self.bea.decode_batch(toks, act)

    def release(self, row):
        self.bea.release(row)

    def pick(self, lg):
        return int(lg)

    def nonfinite(self, lg):
        return 0

    def take_phases(self):
        return {"prefill_chunks": [], "reset_U22_s": [], "collective_mismatch": 0, "phase_errors": []}

    def compile_state(self):
        return {}


def make_inputs(lengths):
    return [{"name": f"S{i}", "prompt_len": L, "ids_sha256": None, "accuracy_set": False, "ids": ids_of(L, seed=i + 11)} for i, L in enumerate(lengths)]


def run_serve_bench(slots, inputs, C, per_client, out_len):
    rec = _Rec()
    sb.fail_streak, sb.rm_ids_sha = sb.FailStreak(0, rec), (lambda t: None)
    a = SimpleNamespace(engine="batchA", slots=slots, out_len=out_len, timeout_s=600.0, nan_check="off", dry_fail_set=set(), soak_minutes=0.0)
    cell = {"cell_id": "c0", "cell_index": 0, "inputs": inputs, "C": C, "warmup": 0, "per_client": per_client, "n_req": C * per_client}
    sb.run_cell_batch(a, _En(fake_bea(slots)), rec, cell, [0])
    return [kw for k, kw in rec.lines if k == "request"]


def run_closed(policy, slots, inputs, C, per_client, out_len):
    """run_cell_batch's closed loop (C clients, next request the instant the previous one ended, inputs round robin by arrival) over S2Scheduler."""
    bea = fake_bea(slots)
    w = Watch(bea)
    n = [0]
    sch = None

    def arrive(client, k):
        sch.submit(SS.Request(n[0], inputs[n[0] % len(inputs)]["ids"], time.perf_counter_ns(), out_len, meta={"client": client, "k": k}))
        n[0] += 1

    def done(r):
        if r.meta["k"] + 1 < per_client:
            arrive(r.meta["client"], r.meta["k"] + 1)

    sch = SS.S2Scheduler(bea, policy, on_done=done)
    for c in range(C):
        arrive(c, 0)
    sch.run()
    return sch, w


def admit_groups(sch):
    g = {}
    for ev in sch.events:
        if ev[0] == "admit":
            g.setdefault(ev[3], []).append((ev[1], ev[2]))
    return [g[k] for k in sorted(g)]


class S2SchedulerTest(unittest.TestCase):
    def test_1_invariants_random(self):
        rnd = random.Random(108)
        lengths = (1, 300, 1024, 2100, 4352, 6000)
        for slots in (4, 8):
            for policy in [SS.Policy("S2", k, er, fr) for k in (0, 1, 2, 4) for er in (False, True) for fr in (False, True)]:
                bea = fake_bea(slots)
                w = Watch(bea)
                sch = SS.S2Scheduler(bea, policy)
                t0 = time.perf_counter_ns()
                reqs = []
                for i in range(14):
                    ids = ids_of(rnd.choice(lengths), seed=rnd.randrange(1, 10 ** 6))
                    mt = rnd.randint(1, 40)
                    stop = frozenset()
                    if rnd.random() < 0.4:
                        ref = ref_tokens(ids, mt)
                        j = rnd.randrange(mt)
                        if ref[j] not in ref[:j]:
                            stop = frozenset({ref[j]})
                    r = SS.Request(i, ids, t0 + rnd.randrange(0, 30_000_000), mt, stop)
                    reqs.append(r)
                    sch.submit(r)
                done = sch.run()
                self.assertEqual(sorted(r.req_id for r in done), list(range(14)), policy)
                for r in done:
                    self.assertIsNone(r.failure, (policy, r.req_id, r.failure))
                    check_tokens(self, r)
                self.assertTrue(all(st["active"] >= 1 for st in sch.steps))
                self.assertEqual(w.steps, len(sch.steps))
                self.assertIsNone(bea.staging)
                self.assertEqual(bea.busy(), [])

    def test_2_s1_and_s2a_equal_serve_cohort_a(self):
        inputs = make_inputs((37, 1024, 2100, 4352))
        for slots, C, per in ((2, 4, 3), (4, 4, 3), (8, 4, 2), (4, 3, 3)):
            ref = run_serve_bench(slots, inputs, C, per, 8)
            ref_end = [(o["req_id"], o["slot"], o["tokens"]) for o in ref]
            coh = {}
            for o in ref:
                coh.setdefault(o["cohort"], []).append((o["req_id"], o["slot"]))
            ref_groups = [sorted(coh[k], key=lambda x: x[1]) for k in sorted(coh)]
            self.assertTrue(all(o["failure"] is None for o in ref))
            for policy in (SS.S1, SS.Policy("S2", 0, False, False)):
                sch, _w = run_closed(policy, slots, inputs, C, per, 8)
                self.assertEqual([(r.req_id, r.row, r.tokens) for r in sch.done], ref_end, (slots, policy))
                self.assertEqual(admit_groups(sch), ref_groups, (slots, policy))
                self.assertTrue(all(r.reason == "length" for r in sch.done))

    def test_3_stop_token_row_reused_next_piece(self):
        bea = fake_bea(2)
        Watch(bea)
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 1, False, True))
        a_ids, b_ids, c_ids = ids_of(37, 1), ids_of(37, 2), ids_of(1024, 3)
        ra = ref_tokens(a_ids, 4)
        self.assertNotIn(ra[3], ra[:3])
        t = time.perf_counter_ns()
        A = SS.Request("A", a_ids, t, 50, {ra[3]})
        B = SS.Request("B", b_ids, t + 1, 50)
        C = SS.Request("C", c_ids, t + 2, 5)
        for r in (A, B, C):
            sch.submit(r)
        sch.run()
        self.assertEqual((A.reason, len(A.tokens)), ("stop", 4))
        i = next(j for j, ev in enumerate(sch.events) if ev[0] == "end" and ev[1] == "A")
        self.assertEqual(sch.events[i + 1], ("admit", "C", A.row, sch.events[i][4]))  # next piece, no batched step in between
        self.assertEqual(C.row, A.row)
        for r in (A, B, C):
            check_tokens(self, r)

    def test_4_interleaved_decode_hand_counts(self):
        # case 1: k=2, no eager reset, X = 4096 tokens (2 chunks): reset | 2 steps | chunk 0 | 2 steps | chunk 1 + migration -> 4
        bea = fake_bea(2)
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 2, False, True))
        t = time.perf_counter_ns()
        A, X = SS.Request("A", ids_of(37), t, 100), SS.Request("X", ids_of(4096, 5), t + 1, 3)
        sch.submit(A)
        sch.submit(X)
        sch.run()
        self.assertEqual(A.interleaved_decode, 0)
        self.assertEqual(X.interleaved_decode, 4)
        self.assertEqual([s["kind"] for s in X.slices], ["reset", "chunk", "chunk", "migrate"])
        # case 2: k=1, eager reset, X = 4352 tokens (3 chunks) arriving after the eager reset: chunk 0 | 1 step | chunk 1 | 1 step | chunk 2 + migration -> 2
        bea = fake_bea(2)
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 1, True, True))
        X = SS.Request("X", ids_of(4352, 6), 0, 3)

        def on_token(rid, tok, t_ns, reason):
            if rid == "A" and len(A.tokens) == 5:
                X.t_arr = time.perf_counter_ns()
                sch.submit(X)

        sch.on_token = on_token
        A = SS.Request("A", ids_of(37), time.perf_counter_ns(), 100)
        sch.submit(A)
        sch.run()
        self.assertEqual(X.interleaved_decode, 2)
        self.assertEqual([s["kind"] for s in X.slices], ["reset", "chunk", "chunk", "chunk", "migrate"])
        pieces = [st["piece"] for st in sch.steps if st["piece"]]
        self.assertIn([["reset", None]], pieces)  # the eager reset ran as its own piece
        self.assertIn([["chunk", 2048]], pieces)  # X chunk 0 right after its begin (no second reset)

    def test_5_position_cap_timeout_error(self):
        bea = fake_bea(2)
        w = Watch(bea)
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 2, True, True))
        t = time.perf_counter_ns()
        A, B = SS.Request("A", ids_of(32700, 7), t, 500), SS.Request("B", ids_of(10, 8), t + 1, 100)
        sch.submit(A)
        sch.submit(B)
        sch.run()
        self.assertEqual((A.reason, len(A.tokens)), ("position_cap", 32768 - 32700 + 1))
        self.assertEqual(B.reason, "length")
        pos = [st["positions"] for st in sch.steps]
        self.assertIn(32767, [p[A.row] for p in pos])
        self.assertTrue(all(max(p) <= 32767 for p in pos))
        self.assertEqual(pos[-1][A.row], 32767)  # A's padding position after its release
        check_tokens(self, B)
        self.assertGreater(w.steps, 69)
        # timeouts: two running rows end 'timeout', the queued third ends at its turn without an admission
        bea = fake_bea(2, decode_ms=3.0)
        got = []
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 1, False, True), timeout_s=0.05, on_token=lambda *x: got.append(x))
        t = time.perf_counter_ns()
        R = [SS.Request(i, ids_of(37, i + 1), t + i, 10_000) for i in range(3)]
        for r in R:
            sch.submit(r)
        sch.run()
        self.assertEqual([r.reason for r in R], ["timeout"] * 3)
        self.assertIsNone(R[2].row)
        self.assertTrue(R[2].failure["text"].startswith("wait"))
        self.assertEqual(sum(1 for x in got if x[1] is None and x[3] == "timeout"), 3)
        self.assertEqual(bea.busy(), [])
        # admission error: the row stays free, the next request is admitted
        bea = fake_bea(2)
        bea.backend.fail_next = True
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 1, False, True))
        t = time.perf_counter_ns()
        E, F = SS.Request("E", ids_of(3000), t, 4), SS.Request("F", ids_of(40), t + 1, 4)
        sch.submit(E)
        sch.submit(F)
        sch.run()
        self.assertEqual((E.reason, F.reason), ("error", "length"))
        self.assertIn("dry injected failure", E.failure["text"])
        self.assertEqual(F.row, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
