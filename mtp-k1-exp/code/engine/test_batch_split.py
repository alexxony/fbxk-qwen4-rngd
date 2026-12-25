#!/usr/bin/env python3
"""CPU test of the DEC-092 admission split of batch_engine_a.py (begin / prefill_slice / finish); no torch, no furiosa, < 10 s.

  python3 serving/qwen4_port/engine/test_batch_split.py

1. Slice sequence of L in {1, 1024, 4096, 4352, 32640} == state.plan_chunks (sealed) == hand-written expected chunks.
2. Chunk driver vs the sealed Engine.prefill (engine.py, called unbound on a recording stub engine): identical call trace (phases, U1, every layer_forward
   with its Call, U20 host copy, logits_row, row_cb, _check_collectives), identical logits and request state; reset via the sealed Engine.start_request.
3. Sealed engine.py sha256 check: the repo file passes, another file raises.
4. FakeBackend dry: k in {1, 2, 4} batched decode steps after every slice; companion rows' tokens == the independent fake rule; region reuse; B4x2.
5. Ownership violations raise: second begin, wrong row, early finish, staged row decoded, migration into a live region, staging reuse without reset,
   second migration; a failing slice drops the admission; abort.
"""
from __future__ import annotations

import contextlib
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import batch_engine_a as BA  # noqa: E402
import engine as eng  # noqa: E402  (no torch / furiosa import at module level; loads state.py by path)

S = eng.S
LENGTHS = (1, 1024, 4096, 4352, 32640)
EXPECTED = {  # (p0, n, P) written out from design 4 (chunks of 2048, last chunk bucket min{256, 1024, 2048} >= r)
    1: [(0, 1, 256)],
    1024: [(0, 1024, 1024)],
    4096: [(0, 2048, 2048), (2048, 2048, 2048)],
    4352: [(0, 2048, 2048), (2048, 2048, 2048), (4096, 256, 256)],
    32640: [(2048 * i, 2048, 2048) for i in range(15)] + [(30720, 1920, 2048)],
}


def ids_of(n: int, seed: int = 1) -> list[int]:
    return [(seed * 7919 + i * 104729) % 200000 + 1000 for i in range(n)]


# ------------------------------------------------------------------------------------------------ recording stub of the sealed Engine surface
class T:
    """Shape-tracking stand-in tensor; tag = (producer, trace index) so the trace records data flow as well as order."""

    def __init__(self, shape, tag, rec=None):
        self.shape, self.tag, self.rec = tuple(shape), tag, rec

    def _new(self, shape, kind):
        self.rec.append((kind, self.tag, tuple(shape)))
        return T(shape, (kind, len(self.rec)), self.rec)

    def repeat(self, a, b):
        return self._new((self.shape[0] * a, self.shape[1] * b), "repeat")

    def contiguous(self):
        return self._new(self.shape, "contiguous")

    def reshape(self, *shape):
        return self._new(shape[0] if len(shape) == 1 else shape, "reshape")

    def __getitem__(self, sl):
        self.rec.append(("getitem", self.tag, sl.start, sl.stop))
        return T((sl.stop - sl.start,) + self.shape[1:], ("getitem", len(self.rec)), self.rec)


class FakeTorch:
    long = "int64"

    def __init__(self, rec):
        self.rec = rec

    def tensor(self, data, dtype=None):
        self.rec.append(("tensor", tuple(data), dtype))
        return T((len(data),), ("tensor", len(self.rec)), self.rec)


class StubRt:
    def __init__(self, rec):
        self.rec, self.cur = rec, None

    @contextlib.contextmanager
    def phase(self, name, **info):
        ph = S.Phase(name, **info)
        self.rec.append(("phase", name, tuple(sorted(info.items()))))
        prev, self.cur = self.cur, ph
        try:
            yield ph
        finally:
            self.rec.append(("phase_end", name))
            self.cur = prev

    def zero(self, r):
        self.rec.append(("zero", r))

    def to_host(self, t):
        self.rec.append(("to_host", t.tag, t.shape))
        return T(t.shape, ("to_host", len(self.rec)), self.rec)


class StubEmbed:
    def __init__(self, rec):
        self.rec = rec

    def rows(self, ids):
        self.rec.append(("embed", ids.tag))
        return T((ids.shape[0], 2048), ("embed", len(self.rec)), self.rec)


class StubEngine:
    """The attributes Engine.start_request / Engine.prefill touch (engine.py:1086-1092, 1374-1402), each call recorded."""

    def __init__(self, layers=(0, 1, 2, 3, 39, 40)):
        self.rec: list = []
        self.layers, self.torch, self.rt, self.embed = list(layers), FakeTorch(self.rec), StubRt(self.rec), StubEmbed(self.rec)
        self.residents, self.ngram, self.req = ["r0", "r1"], None, None

    def layer_forward(self, l, h, c):
        self.rec.append(("layer", l, h.tag, h.shape, c.shape, c.T, c.p0, c.n, c.prefill, c.ids.tag, c.rope_off))
        return T(h.shape, ("layer", len(self.rec)), self.rec)

    def logits_row(self, hrow):
        self.rec.append(("logits_row", hrow.tag, hrow.shape))
        return ("lg", len(self.rec))

    def _check_collectives(self, ph, prefill):
        self.rec.append(("check_collectives", ph.name, tuple(sorted(ph.info.items())), prefill))

    def start_request(self):
        eng.Engine.start_request(self)  # the sealed U22 reset itself (engine.py:1086-1092)


def bare_npu_backend(stub) -> BA.NpuBackend:
    """NpuBackend without pools / kernels: only the staging methods (reset_staging, plan, prefill_chunk, prefill_end) are real; migrate recorded."""
    b = BA.NpuBackend.__new__(BA.NpuBackend)
    b.e, b.eng, b.S, b.eos = stub, eng, S, S.EOS
    b.migrate = lambda pi, r, check=False: stub.rec.append(("migrate", pi, r)) or None
    return b


def ref_tokens(ids: list[int], n: int) -> list[int]:
    """Independent statement of the fake device rule (serve_bench FakeEngine): token 1 = f(last 8 ids, len), next = g(token, position)."""
    out = [(sum(ids[-8:]) * 31 + len(ids)) % 248000]
    for i in range(n - 1):
        out.append((out[-1] * 1103515245 + len(ids) + i) % 248000)
    return out


def fake_bea(slots: int) -> BA.BatchEngineA:
    return BA.BatchEngineA(None, slots, backend=BA.FakeBackend(BA.POOL_SPLIT[slots], S, decode_ms=0.0, prefill_us_per_tok=0.0, row_us=0.0))


class SplitTest(unittest.TestCase):
    def test_1_slices_equal_plan_chunks(self):
        for L in LENGTHS:
            bea = fake_bea(2)
            first = bea.begin(1, ids_of(L))
            sl = [first]
            while bea.pending_chunks():
                sl.append(bea.prefill_slice(1))
            _lg, mig = bea.finish(1)
            sl.append(mig)
            plan = S.plan_chunks(L)
            self.assertEqual([s.kind for s in sl], ["reset"] + ["chunk"] * len(plan) + ["migrate"], L)
            got = [(s.chunk, s.p0, s.n, s.P) for s in sl[1:-1]]
            self.assertEqual(got, [(i, c.p0, c.n, c.P) for i, c in enumerate(plan)], L)
            self.assertEqual([g[1:] for g in got], EXPECTED[L], L)
            self.assertTrue(all(isinstance(s.wall_ns, int) and s.wall_ns >= 0 for s in sl))
            la = bea.last_admit
            self.assertEqual(la["slices"], [s._asdict() for s in sl])
            self.assertEqual(la["migration_ns"], mig.wall_ns)
            self.assertGreaterEqual(la["migration_ns"], 1_000_000)  # FakeBackend.migrate sleeps 1 ms: measured, not a constant
            self.assertEqual(la["prefill_ns"], sum(s.wall_ns for s in sl if s.kind == "chunk"))
            self.assertEqual(bea.rows[1].req.pos, L)

    def test_2_chunk_driver_equals_sealed_prefill(self):
        for L in LENGTHS:
            ids = ids_of(L, seed=L)
            sealed = StubEngine()
            cb_s = []
            eng.Engine.start_request(sealed)
            lg_s = eng.Engine.prefill(sealed, ids, row_cb=lambda p, lg: (cb_s.append((p, lg)), sealed.rec.append(("row_cb", p, lg))))
            req_s = sealed.req

            split = StubEngine()
            cb_d = []
            bea = BA.BatchEngineA(None, 2, backend=bare_npu_backend(split))
            bea.begin(0, ids, row_cb=lambda p, lg: (cb_d.append((p, lg)), split.rec.append(("row_cb", p, lg))))
            req_d = split.req
            while bea.pending_chunks():
                bea.prefill_slice(0)
            lg_d, _ = bea.finish(0)

            self.assertEqual(split.rec[:-1], sealed.rec, L)  # everything but the recorded migration
            self.assertEqual(split.rec[-1], ("migrate", 0, 0))
            self.assertEqual(lg_d, lg_s)
            self.assertEqual(cb_d, cb_s)
            self.assertEqual(len(cb_s), len(S.plan_chunks(L)))
            self.assertIsNone(split.req)  # staging RequestState handed to the row
            self.assertEqual((req_d.pos, req_d.ids), (req_s.pos, req_s.ids))
            r = bea.rows[0].req
            self.assertEqual((r.pos, r.ids), (L, ids))

    def test_2b_npu_staging_reuse_between_chunks_raises(self):
        split = StubEngine()
        bea = BA.BatchEngineA(None, 2, backend=bare_npu_backend(split))
        bea.begin(0, ids_of(4096))
        bea.prefill_slice(0)
        eng.Engine.start_request(split)  # someone resets the staging state between two slices
        with self.assertRaisesRegex(RuntimeError, "staging request changed"):
            bea.prefill_slice(0)
        self.assertIsNone(bea.staging)

    def test_3_sealed_sha(self):
        self.assertEqual(BA.check_sealed_engine(eng), BA.SEALED_ENGINE_SHA256)

        class Other:
            __file__ = os.path.abspath(__file__)

        with self.assertRaisesRegex(RuntimeError, "sealed"):
            BA.check_sealed_engine(Other)

    def _interleave(self, slots: int, k: int, rows_live: list[int], row_new: int, L_new: int):
        bea = fake_bea(slots)
        prompts = {r: ids_of(37 + 700 * j, seed=r + 3) for j, r in enumerate(rows_live)}
        toks = {r: [bea.admit(r, p)] for r, p in prompts.items()}

        def step():
            act = [r in toks for r in range(slots)]
            out = bea.decode_batch([toks[r][-1] if r in toks else None for r in range(slots)], act)
            for r in toks:
                toks[r].append(out[r])

        ids_new = ids_of(L_new, seed=99)
        slices = [bea.begin(row_new, ids_new)]
        for _ in range(k):
            step()
        while bea.pending_chunks():
            slices.append(bea.prefill_slice(row_new))
            for _ in range(k):
                step()
        lg, _mig = bea.finish(row_new)
        prompts[row_new], toks[row_new] = ids_new, [lg]
        for _ in range(3):
            step()
        n_between = k * len(slices)
        self.assertEqual(bea.steps, n_between + 3)
        self.assertEqual([(s.chunk, s.P) for s in slices[1:]], [(i, c.P) for i, c in enumerate(S.plan_chunks(L_new))])
        for r, p in prompts.items():
            self.assertEqual(toks[r], ref_tokens(p, len(toks[r])), (slots, k, r))
        # region reuse: release a live row, admit a new request on it while the others keep decoding
        old = rows_live[0]
        bea.release(old)
        del toks[old]
        ids_re = ids_of(2100, seed=5)
        bea.begin(old, ids_re)
        while bea.pending_chunks():
            bea.prefill_slice(old)
            step()
        toks[old] = [bea.finish(old)[0]]
        prompts[old] = ids_re
        step()
        for r in toks:
            self.assertEqual(toks[r], ref_tokens(prompts[r], len(toks[r])), (slots, k, r, "reuse"))

    def test_4_dry_interleave_k(self):
        for k in (1, 2, 4):
            self._interleave(4, k, [0, 1], 2, 4352)
            self._interleave(8, k, [0, 4], 5, 4096)  # B4x2: the new row's pool 1 already has a live row
            self._interleave(2, k, [1], 0, 1)

    def test_5_violations(self):
        bea = fake_bea(4)
        fb = bea.backend
        bea.admit(0, ids_of(100))
        bea.begin(2, ids_of(4352))
        with self.assertRaisesRegex(RuntimeError, "staging busy"):
            bea.begin(3, ids_of(10))
        with self.assertRaisesRegex(RuntimeError, "no admission of this row"):
            bea.prefill_slice(3)
        with self.assertRaisesRegex(RuntimeError, "prefill chunks left"):
            bea.finish(2)
        with self.assertRaisesRegex(RuntimeError, "active without an admitted request"):
            bea.decode_batch([1, None, 1, None], [True, False, True, False])
        while bea.pending_chunks():
            bea.prefill_slice(2)
        with self.assertRaisesRegex(RuntimeError, "every prefill chunk done"):
            bea.prefill_slice(2)
        bea.finish(2)
        # staging reuse without a reset, second migration of one prefill
        with self.assertRaisesRegex(RuntimeError, "double use"):
            fb.prefill_chunk(ids_of(10), 0, S.plan_chunks(10)[0])
        with self.assertRaisesRegex(RuntimeError, "no prefilled request"):
            fb.migrate(0, 3)
        # migration into a live row's region (row 1 mapped onto row 0's region)
        bea.rows[1].region = 0
        with self.assertRaisesRegex(RuntimeError, "live row's region"):
            bea.admit(1, ids_of(50))
        self.assertIsNone(bea.rows[1].req)
        self.assertIsNone(bea.staging)
        bea.rows[1].region = 1
        bea.admit(1, ids_of(50))
        # a failing slice drops the admission; abort frees the staging state
        fb.fail_next = True
        bea.begin(3, ids_of(3000))
        with self.assertRaisesRegex(RuntimeError, "dry injected failure"):
            bea.prefill_slice(3)
        self.assertIsNone(bea.staging)
        bea.begin(3, ids_of(3000))
        bea.prefill_slice(3)
        bea.abort()
        self.assertIsNone(bea.pending_chunks())
        bea.admit(3, ids_of(3000))
        self.assertEqual(bea.busy(), [0, 1, 2, 3])
        out = bea.decode_batch([7, 8, 9, 10], [True] * 4)
        self.assertEqual(len(out), 4)

    def test_6_admit_backend_call_order(self):
        bea = fake_bea(2)
        lg = bea.admit(1, ids_of(4352))
        self.assertEqual([p[0] for p in bea.backend.ph], ["reset", "chunk", "chunk", "chunk"])
        self.assertEqual([p[1]["P"] for p in bea.backend.ph[1:]], [2048, 2048, 256])
        self.assertEqual(lg, ref_tokens(ids_of(4352), 1)[0])
        self.assertTrue({"row", "pool", "region", "reset_U22_ns", "prefill_ns", "migration_ns", "migration_check"} <= set(bea.last_admit))

    def test_7_s2_check_dry(self):
        """N3 check_s2 on the stateful FakeBackend: every rule passes, each fault (h)(i)(j) is caught; a row-dependent device bug fails R-B5b."""
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            for B in (2, 8):
                self.assertEqual(BA.check_s2_main(["--s2", "--dry", "--B", str(B), "--tag", f"t{B}", "--out-dir", d]), 0)
                with open(os.path.join(d, f"b3s2_t{B}.json")) as f:
                    doc = json.load(f)
                self.assertEqual(doc["status"], "PASS", doc["fails"])
                res = doc["results"]
                self.assertEqual([r["len"] for r in res["R-B3"]["runs"]], [1024, 1024, 4352, 4352, 3072, 3072])
                self.assertEqual([len(r["chunks"]) for r in res["R-B3"]["runs"]], [1, 1, 3, 3, 2, 2])
                self.assertEqual(res["R-B3"]["runs"][3]["steps_between"], 3)  # k=1: one companion step before each of the 3 chunks
                self.assertEqual(len(res["R-B6b"]["staging_pieces"]), 4)
                self.assertEqual(res["R-B5b"]["inputs"]["dense"]["rows"], B)
                self.assertEqual({k: v["caught_by"] for k, v in res["R-B4"]["faults"].items()}, {"h": ["R-B5a"], "i": ["R-B6p"], "j": ["R-B5a"]})
                self.assertTrue(res["R-B7"]["pass"])
            orig = BA.FakeBackend.step

            def row_bug(self_, pi, toks, poss, active, reqs):  # region 1 of every pool computes differently
                lgs, nf = orig(self_, pi, toks, poss, active, reqs)
                return [lg + (b == 1) for b, lg in enumerate(lgs)], nf
            BA.FakeBackend.step = row_bug
            try:
                self.assertEqual(BA.check_s2_main(["--s2", "--dry", "--B", "4", "--tag", "bug", "--out-dir", d]), 1)
            finally:
                BA.FakeBackend.step = orig
            with open(os.path.join(d, "b3s2_bug.json")) as f:
                doc = json.load(f)
            self.assertIn("R-B5b", doc["fails"])
            self.assertEqual(doc["results"]["R-B5b"]["inputs"]["dense"]["differing_rows"], [1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
