#!/usr/bin/env python3
"""CPU test of TASK-109 DEC-094 L0 / L2 / L2b (staging_split.py, batch_engine_a split mode, s2_scheduler split='layers'); no torch, no furiosa, < 10 s.

  python3 serving/qwen4_port/engine/test_staging_split.py

1. Static plan: six chunk classes, cuts increasing inside 1..39; derive(load_costs(t109 m0 / m5 files)) == SPLIT_PLAN and the files' sha256 == PLAN_SOURCES
   (skipped when handoff/serving/task109/out is not next to the repo); plan_sha stable.
2. Piece sequence of a split admission (FakeBackend) == the hand-written expectation of the table for 1024 / 4352 / 3072 / 256; tokens unchanged.
3. Split driver (real NpuBackend staging methods over a recording stub engine with an n-gram host): call trace (U1, every layer_forward with its Call and
   the PLE layer's n-gram rows, U20, logits_row, row_cb, _check_collectives) == the sealed Engine.prefill (engine.py, unbound) of the same prompt, with
   n-gram pieces precomputing the rows; token-1 logits and request state equal.
4. Collectives: per chunk the sealed check runs once on the summed groups; expected / explicit / match == the sealed chunk phase; groups' sum == sealed.
5. L2b proxy: e.ngram is the original NGramHost after every piece; a state change between precompute and layer, and a proxy lost inside the layer, raise
   (admission dropped) and still restore e.ngram.
6. L0: lite phase record keys == Runtime.phase record keys (engine.py:240-270, unbound on a stub) + 'lite', cache / failure fields null, rt.phase restored;
   NpuBackend(lite) resets through the lite recorder.
7. Scheduler split='layers', k = 1: every piece of the new admission is followed by exactly one batched step of the live companion; pieces in table
   order; S1 refuses split; split off never imports staging_split (subprocess).
8. L1 device reset (DEC-094 Selected Approach 2), dry: FakeBackend(device_reset_ms) resets inside finish (pre_reset set, last_admit post_reset, the next
   begin does no reset, the scheduler records the reset in the migration piece and runs no eager reset piece); abort -> the next begin resets; warm-up
   with the option skips its final reset and registers the U22D programs, without it the record and op order are unchanged; NpuBackend._device_reset
   on a stub engine calls kv / ck per attention layer and gdn once in resident order, creates the RequestState, and refuses an uncovered resident.
9. serve_bench --dry-schedule (subprocess, dry inputs written here as TASK-108 run_fill.sh DRY_INPUTS): S2 baseline (options off) and S2-T109
   (--split layers --lite-staging --device-reset), cells A@4, B@4 + one closed request file, rc 0, run_status OK, no failed request, warm-up valid;
   T109: every request has prefill_pieces, every migration piece carries the device reset, policy / t109 header; baseline: neither.
10. PRED_v2 (s2_predict.py --v2) written twice with the same command: byte-identical (skipped without the local input files).
11. N3 checker dry (batch_engine_a --s2 --dry --split layers --device-reset): every rule PASS incl. R-B3 modes chunk / layers / ngram / all, R-B3z, R-BT.
12. Fault detection (dry): a skipped layer (a layer group plan that drops the last layer of a group) and an n-gram proxy that returns the rows in
    another order both change the token-1 logits against the sealed prefill (R-B3 catches them); a device reset that leaves one staging tensor dirty fails
    R-B3z (and the clean reset passes it).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import batch_engine_a as BA  # noqa: E402
import engine as eng  # noqa: E402
import s2_scheduler as SS  # noqa: E402
import staging_split as SP  # noqa: E402

S = eng.S
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "handoff", "serving", "task109", "out"))
M = (1 << 61) - 1


def mix(*xs) -> int:
    h = 1469598103
    for x in xs:
        h = (h * 1099511628211 + (hash(x) if not isinstance(x, int) else x) + 7) % M
    return h


def ids_of(n: int, seed: int = 1) -> list[int]:
    return [(seed * 7919 + i * 104729) % 200000 + 1000 for i in range(n)]


# ------------------------------------------------------------------------------------------------ stub tensors / engine with an n-gram host
class HT:
    """Hidden-state stand-in: content hash + shape."""

    def __init__(self, h, shape):
        self.h, self.shape = h, tuple(shape)

    def repeat(self, a, b):
        return HT(mix(self.h, "rep"), (self.shape[0] * a, self.shape[1] * b))

    def contiguous(self):
        return self

    def reshape(self, *shape):
        return HT(self.h, shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape)

    def __getitem__(self, sl):
        return HT(mix(self.h, sl.start, sl.stop), (sl.stop - sl.start,) + self.shape[1:])


class DT:
    """Data tensor: a tuple of rows (ids: ints; n-gram rows: tuples)."""

    def __init__(self, rows):
        self.rows = tuple(rows)

    def reshape(self, *_s):
        return self

    def long(self):
        return self

    def clone(self):
        return DT(self.rows)

    def equal(self, o):
        return self.rows == o.rows

    def numel(self):
        return len(self.rows)

    def flatten(self, _d):
        return self

    def __getitem__(self, sl):
        return DT(self.rows[sl])

    @property
    def shape(self):
        return (len(self.rows),)


class Torch:
    long = "int64"

    @staticmethod
    def tensor(data, dtype=None):
        return DT(data)

    @staticmethod
    def cat(parts, dim=0):
        return DT(tuple(r for p in parts for r in p.rows))


class State:
    def __init__(self):
        self.prev = DT((S.EOS, S.EOS))

    def advance(self, ids, n_valid=None):
        ids = ids.rows if n_valid is None else ids.rows[:n_valid]
        self.prev = DT((self.prev.rows + ids)[-2:])


class NGram:
    """Same composition as NGramHost.rows (ngram_host.py:239-247); hash row t depends on the two previous tokens (state history, then the ids)."""

    def __init__(self):
        self.calls = self.preads = 0

    def new_state(self):
        return State()

    def hash_ids(self, ids, state):
        ctx = state.prev.rows + ids.rows
        return DT(tuple(mix(ctx[t], ctx[t + 1], ctx[t + 2]) for t in range(len(ids.rows))))

    def read_rows(self, row_ids):
        self.preads += len(row_ids.rows)
        return DT(tuple((g % 997, g % 991) for g in row_ids.rows))

    def rows(self, ids, state, n_valid=None, advance=True):
        self.calls += 1
        ids = ids.reshape(-1).long()
        row_ids = self.hash_ids(ids, state)
        emb = self.read_rows(row_ids).flatten(-2)
        if advance:
            state.advance(ids, n_valid)
        return emb


class Rt:
    def __init__(self, rec):
        self.rec, self.cur, self.phases, self.exceptions = rec, None, [], 0
        self.lev = {"T105_RELAYOUT": False}
        self.log_path = None

    @contextlib.contextmanager
    def phase(self, name, **info):
        ph = S.Phase(name, **info)
        prev, self.cur = self.cur, ph
        try:
            yield ph
        finally:
            self.phases.append(ph)
            self.cur = prev

    def zero(self, r):
        self.rec.append(("zero", r))

    def to_host(self, t):
        self.rec.append(("to_host", t.h, t.shape))
        return HT(mix(t.h, "host"), t.shape)

    def rss_gib(self):
        return 0.0


class Embed:
    def __init__(self, rec):
        self.rec = rec

    def rows(self, ids):
        self.rec.append(("embed", ids.rows))
        return HT(mix(*ids.rows), (len(ids.rows), 2048))


class NStub:
    """Engine surface of Engine.start_request / prefill / _check_collectives; the PLE layer reads e.ngram.rows as Engine._ple does (engine.py:1222);
    every layer adds the design collectives of a prefill chunk layer (6, PLE + 1) to the open phase."""

    def __init__(self, layers=tuple(range(S.NUM_LAYERS))):
        self.rec: list = []
        self.layers, self.torch, self.rt, self.embed = list(layers), Torch, Rt(self.rec), Embed(self.rec)
        self.residents, self.ngram, self.req, self.inject = ["r0", "r1"], NGram(), None, None

    def layer_forward(self, l, h, c):
        x = None
        if l == S.PLE_LAYER:
            x = mix(*self.ngram.rows(c.ids, self.req.ngram, n_valid=c.n).rows)
        self.rt.cur.explicit_collectives += 6 + (l == S.PLE_LAYER)
        self.rec.append(("layer", l, h.h, c.shape, c.T, c.p0, c.n, c.ids.rows, x))
        return HT(mix(h.h, l, c.p0, x or 0), (c.T, 8192))

    def logits_row(self, hrow):
        self.rec.append(("logits_row", hrow.h))
        return ("lg", hrow.h)

    def _check_collectives(self, ph, prefill):
        eng.Engine._check_collectives(self, ph, prefill)
        self.rec.append(("check_collectives", ph.name, tuple(sorted(ph.info.items())), prefill))

    def start_request(self):
        eng.Engine.start_request(self)


def bare_npu(stub, lite=False) -> BA.NpuBackend:
    b = BA.NpuBackend.__new__(BA.NpuBackend)
    b.e, b.eng, b.S, b.eos, b.rt, b.lite = stub, eng, S, S.EOS, stub.rt, lite
    b.migrate = lambda pi, r, check=False: stub.rec.append(("migrate", pi, r)) or None
    return b


def fake_bea(slots: int, **kw) -> BA.BatchEngineA:
    return BA.BatchEngineA(None, slots, backend=BA.FakeBackend(BA.POOL_SPLIT[slots], S, decode_ms=0.0, prefill_us_per_tok=0.0, row_us=0.0, **kw))


# hand-written from SPLIT_PLAN (layers 0..39): (kind, chunk, lo, hi)
EXP = {
    1024: [("layers", 0, 0, 8), ("layers", 0, 9, 39)],
    256: [("layers", 0, 0, 39)],
    3072: [("ngram", 0, 0, 1023), ("ngram", 0, 1024, 2047), ("layers", 0, 0, 3), ("layers", 0, 4, 24), ("layers", 0, 25, 39),
           ("ngram", 1, 0, 1023), ("layers", 1, 0, 2), ("layers", 1, 3, 10), ("layers", 1, 11, 18), ("layers", 1, 19, 26), ("layers", 1, 27, 34),
           ("layers", 1, 35, 39)],
    4352: [("ngram", 0, 0, 1023), ("ngram", 0, 1024, 2047), ("layers", 0, 0, 3), ("layers", 0, 4, 24), ("layers", 0, 25, 39),
           ("ngram", 1, 0, 1023), ("ngram", 1, 1024, 2047), ("layers", 1, 0, 0), ("layers", 1, 1, 2)]
          + [("layers", 1, a, a + 3) for a in range(3, 39, 4)] + [("layers", 1, 39, 39), ("layers", 2, 0, 18), ("layers", 2, 19, 39)],
}


def strip(rec, drop=()):
    return [r for i, r in enumerate(rec) if i not in drop]


class StagingSplitTest(unittest.TestCase):
    def test_1_plan_table(self):
        self.assertEqual(sorted(SP.SPLIT_PLAN), sorted(f"P{P}/{p}" for P in S.BUCKETS for p in ("dense", "sparse")))
        for k, v in SP.SPLIT_PLAN.items():
            self.assertEqual(v["cuts"], sorted(set(v["cuts"])), k)
            self.assertTrue(all(1 <= c < S.NUM_LAYERS for c in v["cuts"]), k)
            self.assertIn(v["ngram_rows"], (0, SP.NGRAM_ROWS), k)
        self.assertEqual(SP.plan_sha(), SP.plan_sha(json.loads(json.dumps(SP.SPLIT_PLAN))))
        m0, m5 = os.path.join(OUT, "m0_m0.json"), os.path.join(OUT, "m0_m5.json")
        if not (os.path.isfile(m0) and os.path.isfile(m5)):
            self.skipTest(f"{OUT}: measurement files not here")
        for p in (m0, m5):
            with open(p, "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), SP.PLAN_SOURCES[os.path.basename(p)])
        plan, est = SP.derive(SP.load_costs(m0, m5, S), S)
        self.assertEqual(plan, SP.SPLIT_PLAN)
        self.assertFalse(any(e["over_tau"] for e in est.values()), est)

    def test_2_pieces_equal_table(self):
        for L, exp in EXP.items():
            bea = fake_bea(2)
            bea.set_split(True)
            ids = ids_of(L, L)
            sl = [bea.begin(1, ids)]
            while bea.pending_chunks():
                sl.append(bea.prefill_slice(1))
            lg, mig = bea.finish(1)
            sl.append(mig)
            self.assertEqual([s.kind for s in sl], ["reset"] + [e[0] for e in exp] + ["migrate"], L)
            self.assertEqual([(s.kind, s.chunk, s.lo, s.hi) for s in sl[1:-1]], exp, L)
            plan = S.plan_chunks(L)
            self.assertEqual([(s.P, s.p0, s.n) for s in sl[1:-1]], [(plan[e[1]].P, plan[e[1]].p0, plan[e[1]].n) for e in exp], L)
            self.assertEqual(lg, (sum(ids[-8:]) * 31 + len(ids)) % 248000, L)  # fake device rule unchanged by the split
            self.assertEqual(bea.last_admit["prefill_ns"], sum(s.wall_ns for s in sl[1:-1]))
            self.assertEqual(bea.rows[1].req.pos, L)
            self.assertEqual(bea.backend.snapshot()["programs"], sorted({f"P{c.P}_{'c0' if c.p0 == 0 else 'cN'}" for c in plan} | {"MIG_B2"}), L)  # same keys as unsplit
        bea = fake_bea(2)
        bea.set_split(True)
        bea.begin(0, ids_of(1024))
        with self.assertRaisesRegex(RuntimeError, "between admissions"):
            bea.set_split(False)

    def _sealed(self, ids):
        st = NStub()
        cb = []
        eng.Engine.start_request(st)
        lg = eng.Engine.prefill(st, ids, row_cb=lambda p, x: (cb.append((p, x)), st.rec.append(("row_cb", p, x))))
        return st, lg, cb

    def _split(self, ids, lite=False):
        st = NStub()
        cb = []
        bea = BA.BatchEngineA(None, 2, backend=bare_npu(st, lite))
        bea.set_split(True)
        bea.begin(0, ids, row_cb=lambda p, x: (cb.append((p, x)), st.rec.append(("row_cb", p, x))))
        drop, ngs = set(), []
        while bea.pending_chunks():
            n0 = len(st.rec)
            s = bea.prefill_slice(0)
            if s.kind == "ngram":
                drop |= set(range(n0, len(st.rec)))  # the precompute's own tensor construction is not in the sealed trace
            ngs.append(st.ngram)
            self.assertIs(type(st.ngram), NGram)  # proxy removed after every piece
        lg, _ = bea.finish(0)
        return st, lg, cb, drop, bea

    def test_3_driver_trace_equals_sealed(self):
        for L in (1024, 3072, 4352):
            ids = ids_of(L, L + 3)
            sealed, lg_s, cb_s = self._sealed(ids)
            split, lg_d, cb_d, drop, bea = self._split(ids)
            self.assertEqual(strip(split.rec, drop)[:-1], sealed.rec, L)
            self.assertEqual(split.rec[-1], ("migrate", 0, 0))
            self.assertEqual((lg_d, cb_d), (lg_s, cb_s), L)
            r = bea.rows[0].req
            self.assertEqual((r.pos, r.ids, r.ngram.prev.rows), (L, ids, sealed.req.ngram.prev.rows))
            self.assertEqual(split.ngram.calls, sealed.ngram.calls)  # one rows() per chunk, counted on the real host object

    def test_4_collectives_summed(self):
        for L in (1024, 4352):
            ids = ids_of(L, 7)
            sealed, *_ = self._sealed(ids)
            split, *_ = self._split(ids)
            sp = [p for p in sealed.rt.phases if p.name == "prefill_chunk"]
            gp = [p for p in split.rt.phases if p.name == "prefill_chunk"]
            for ci, ph in enumerate(sp):
                groups = [p for p in gp if p.info["chunk"] == ci]
                self.assertEqual(sum(p.explicit_collectives for p in groups), ph.explicit_collectives, (L, ci))
                last = groups[-1].info
                self.assertTrue(last["static_collectives_match"] and ph.info["static_collectives_match"])
                self.assertEqual(last["expected_static_collectives"], ph.info["expected_static_collectives"])
                self.assertEqual(last["collectives_summed_groups"], len(groups))
                self.assertTrue(all("static_collectives_match" not in p.info for p in groups[:-1]))

    def test_5_proxy_guards(self):
        st = NStub()
        bea = BA.BatchEngineA(None, 2, backend=bare_npu(st))
        bea.set_split(True)
        bea.begin(0, ids_of(4352, 5))
        orig = st.ngram
        bea.prefill_slice(0)
        bea.prefill_slice(0)  # both n-gram pieces of chunk 0
        st.req.ngram.advance(DT((11,)))  # the history moves between precompute and the PLE layer
        with self.assertRaisesRegex(RuntimeError, "state history moved"):
            bea.prefill_slice(0)  # group [0-3] holds the PLE layer
        self.assertIs(st.ngram, orig)
        self.assertIsNone(bea.staging)

        st = NStub()
        bea = BA.BatchEngineA(None, 2, backend=bare_npu(st))
        bea.set_split(True)
        bea.begin(0, ids_of(4352, 5))
        orig = st.ngram
        bea.prefill_slice(0)
        bea.prefill_slice(0)
        lf = st.layer_forward

        def swap(l, h, c):
            if l == S.PLE_LAYER:
                st.ngram = NGram()  # someone replaces e.ngram inside the layer
            return lf(l, h, c)
        st.layer_forward = swap
        with self.assertRaisesRegex(RuntimeError, "proxy identity lost"):
            bea.prefill_slice(0)
        self.assertIs(st.ngram, orig)

    def test_6_lite_phase(self):
        class RU:
            @staticmethod
            def count_files(_d):
                return 3

            @staticmethod
            def utc():
                return "t"

        class RealLike(Rt):
            def __init__(self, rec):
                super().__init__(rec)
                self.lev = {"T105_PHASE_LITE": False, "T105_RELAYOUT": False}
                self.ru, self.cache_dir = RU, "/nonexistent"

            def new_failure_entries(self):
                return []

        with tempfile.TemporaryDirectory() as td:
            rt = RealLike([])
            rt.log_path = os.path.join(td, "log.jsonl")
            del rt.phases[:]
            rt.phases = []
            with eng.Runtime.phase(rt, "prefill_chunk", chunk=0) as ph:
                ph.calls["U2:P1024"] = 1
            real = rt.phases[-1]
            with SP.staging_phases(rt, True, S):
                self.assertIn("phase", vars(rt))
                with rt.phase("prefill_chunk", chunk=0) as ph:
                    ph.calls["U2:P1024"] = 1
            self.assertNotIn("phase", vars(rt))
            lite = rt.phases[-1]
            self.assertEqual(set(lite), set(real) | {"lite"})
            self.assertTrue(all(lite[k] is None for k in ("cache_files_before", "cache_files_after", "new_failure_entries_total",
                                                          "new_failure_entries_in_phase")))
            self.assertEqual((lite["calls"], lite["total_calls"]), (real["calls"], real["total_calls"]))
            with open(rt.log_path, encoding="utf-8") as f:
                self.assertEqual(len(f.readlines()), 2)
            with SP.staging_phases(rt, True, S), self.assertRaisesRegex(RuntimeError, "nested"):
                with SP.staging_phases(rt, True, S):
                    pass
            self.assertNotIn("phase", vars(rt))

        st = NStub()
        st.rt.phases = []
        b = bare_npu(st, lite=True)
        b.reset_staging()
        self.assertEqual([getattr(p, "name", None) or p.get("phase") for p in st.rt.phases], ["reset_state_U22"])
        self.assertTrue(st.rt.phases[-1]["lite"])
        self.assertNotIn("phase", vars(st.rt))
        split, lg_d, cb_d, _drop, _bea = self._split(ids_of(1024, 9), lite=True)
        sealed, lg_s, cb_s = self._sealed(ids_of(1024, 9))
        self.assertEqual((lg_d, cb_d), (lg_s, cb_s))
        self.assertTrue(all(isinstance(p, dict) and p["lite"] for p in split.rt.phases))

    def test_7_scheduler_split_k1(self):
        bea = fake_bea(4)
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 1, True, True, "layers"))
        self.assertTrue(bea.split)
        comp, big = ids_of(256, 2), ids_of(4352, 3)
        t = time.perf_counter_ns()
        sch.submit(SS.Request("c", comp, t, 80))
        sch.submit(SS.Request("b", big, t, 3))
        done = {r.req_id: r for r in sch.run()}
        self.assertEqual(done["c"].reason, "length")
        self.assertEqual(done["b"].tokens[0], (sum(big[-8:]) * 31 + len(big)) % 248000)
        pieces = [s["piece"] for s in sch.steps if s["piece"] is not None]
        b_pieces = [[["reset", None]]] + [[[e[0], S.plan_chunks(4352)[e[1]].P, e[2], e[3]]] for e in EXP[4352]]  # steps record kind, P, lo, hi
        b_pieces[-1] = b_pieces[-1] + [["migrate", None]]
        i = pieces.index(b_pieces[0], 1)  # the companion's own reset / admission come first
        self.assertEqual(pieces[i:i + len(b_pieces)], b_pieces)
        steps_b = [s for s in sch.steps if s["piece"] is not None][i:i + len(b_pieces)]
        self.assertEqual([s["active"] for s in steps_b], [1] * (len(steps_b) - 1) + [2])  # k = 1 step of the live companion after every piece; the last one activates "b"
        ids_step = [s["step"] for s in steps_b]
        self.assertEqual(ids_step, list(range(ids_step[0], ids_step[0] + len(ids_step))))
        self.assertEqual([x["kind"] for x in done["b"].slices][1:-1], [e[0] for e in EXP[4352]])
        with self.assertRaisesRegex(ValueError, "S1 takes no"):
            SS.S2Scheduler(fake_bea(2), SS.Policy("S1", 0, False, False, "layers"))
        SS.S2Scheduler(bea, SS.Policy("S2", 1, True, True))
        self.assertFalse(bea.split)

    def test_8_split_off_never_imports(self):
        code = ("import sys; sys.path.insert(0, %r); import batch_engine_a as BA, engine as eng, s2_scheduler as SS\n"
                "b = BA.BatchEngineA(None, 2, backend=BA.FakeBackend(BA.POOL_SPLIT[2], eng.S, 0.0, 0.0, 0.0))\n"
                "s = SS.S2Scheduler(b, SS.Policy('S2', 1, True, True)); s.submit(SS.Request('a', list(range(1000, 5352)), 0, 2)); s.run()\n"
                "print('staging_split' in sys.modules)") % HERE
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "False", out.stderr)

    def test_9_cost_model(self):
        m0, m5 = os.path.join(OUT, "m0_m0.json"), os.path.join(OUT, "m0_m5.json")
        if not (os.path.isfile(m0) and os.path.isfile(m5)):
            self.skipTest(f"{OUT}: measurement files not here")
        costs = SP.load_costs(m0, m5, S)
        cost = SP.piece_cost_ms(costs, S)
        seen = []
        bea = fake_bea(2, piece_ms=lambda pc: seen.append(pc) or cost(pc) * 0.0)
        bea.set_split(True)
        bea.admit(0, ids_of(4352))
        self.assertEqual([(p.kind, p.ci, p.lo, p.hi) for p in seen], EXP[4352])
        c1 = [cost(p) for p in seen if p.ci == 1]
        self.assertTrue(all(0 < c <= SP.TAU_MS["sparse"] for c in c1), c1)

    def test_10_device_reset_dry(self):
        import warmup_a as W  # noqa: PLC0415

        bea = fake_bea(2, device_reset_ms=0.0)
        self.assertTrue(bea.device_reset)
        self.assertIsNotNone(bea.begin(0, ids_of(1024)))  # first admission: reset in begin
        while bea.pending_chunks():
            bea.prefill_slice(0)
        bea.finish(0)
        self.assertIsNotNone(bea.pre_reset)
        self.assertEqual(bea.last_admit["post_reset"]["kind"], "reset")
        self.assertIsNone(bea.begin(1, ids_of(256, 2)))  # staging already reset on the device
        bea.abort()
        self.assertIsNotNone(bea.begin(1, ids_of(256, 2)))  # after an abort the staging is dirty: begin resets
        bea.abort()

        bea = fake_bea(4, device_reset_ms=0.0)
        sch = SS.S2Scheduler(bea, SS.Policy("S2", 1, True, True))
        t = time.perf_counter_ns()
        sch.submit(SS.Request("c", ids_of(256, 2), t, 40))
        sch.submit(SS.Request("b", ids_of(4096, 3), t, 3))
        done = {r.req_id: r for r in sch.run()}
        self.assertEqual({r.reason for r in done.values()}, {"length"})
        pieces = [s["piece"] for s in sch.steps if s["piece"] is not None]
        mig = [p for p in pieces if ["migrate", None] in p]
        self.assertTrue(mig and all(p[p.index(["migrate", None]) + 1] == ["reset", None] for p in mig))
        self.assertEqual(sum(p == [["reset", None]] for p in pieces), 0)  # no standalone reset piece between steps (the first one ran before any live row)
        self.assertEqual(done["b"].slices[0]["kind"], "reset")  # "b" began on the reset attached to "c"'s migration (pre_reset)

        off = W.warmup(fake_bea(4))
        on = W.warmup(fake_bea(4, device_reset_ms=0.0))
        self.assertNotIn("device_reset", off)
        self.assertEqual(off["calls"][-1]["op"], "reset")
        self.assertNotIn("skipped", off["calls"][-1])
        self.assertTrue(on["device_reset"])
        self.assertIn("skipped", on["calls"][-1])
        self.assertEqual(sorted(set(on["after"]["programs"]) - set(off["after"]["programs"])), ["U22D_ck", "U22D_gdn_hv", "U22D_kv"])
        self.assertEqual(W.warmup(fake_bea(4))["after"]["op_order_sha256"], off["after"]["op_order_sha256"])

        class Kz:
            def __init__(self, rec, name):
                self.rec, self.name = rec, name

            def __call__(self, *a):
                self.rec.append((self.name,) + a)

        st = NStub()
        att = [l for l in st.layers if S.is_attention(l)]
        st.st = {"kv": {l: (f"k{l}", f"v{l}") for l in att}, "ck": {l: f"ck{l}" for l in att}, "tail": {l: f"t{l}" for l in att}, "ssm": "ssm", "conv": "conv"}
        st.residents = [r for l in att for r in st.st["kv"][l]] + [st.st["tail"][l] for l in att] + [st.st["ck"][l] for l in att] + ["ssm", "conv"]
        b = bare_npu(st)
        b.device_reset, b.layers_attn, b.has_gdn = True, att, True
        calls = []
        b.kern = lambda unit, B, shape: Kz(calls, f"{unit}:{shape}")
        b.reset_staging()
        want = [c for l in att for c in (("U22D:kv", f"k{l}", f"v{l}"), ("U22D:ck", f"ck{l}", f"t{l}"))] + [("U22D:gdn_hv", "ssm", "conv")]
        self.assertEqual(calls, want)
        self.assertEqual(len(calls), 21)
        self.assertIsInstance(st.req, S.RequestState)
        self.assertEqual(st.req.pos, 0)
        self.assertEqual(st.rt.phases[-1].info["kernel_calls"], 21)
        st.residents.append("extra")
        with self.assertRaisesRegex(RuntimeError, "covers 42 residents"):
            b.reset_staging()

    def test_11_serve_bench_dry_t109(self):
        bench = os.path.join(os.path.dirname(HERE), "bench")
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "in")
            os.makedirs(inp)
            for L, n in (("A", 1024), ("B", 4096)):
                seqs = []
                for i in range(4):
                    ids = ids_of(n, i + 1)
                    seqs.append({"name": f"{L}{i}", "ids": ids, "length": n, "ids_sha256": hashlib.sha256(b"".join(x.to_bytes(8, "little") for x in ids)).hexdigest()})
                with open(os.path.join(inp, f"inputs_{L}.json"), "w", encoding="utf-8") as f:
                    json.dump({"sequences": seqs}, f)
            req = os.path.join(inp, "req_A.jsonl")
            with open(req, "w", encoding="utf-8") as f:
                f.write(json.dumps({"kind": "spec", "loop": "closed", "C": 2, "entry": "A"}) + "\n")
                f.writelines(json.dumps({"kind": "request", "max_tokens": m}) + "\n" for m in (3, 5, 4, 2))
            base = [sys.executable, os.path.join(bench, "serve_bench.py"), "--dry-schedule", "--engine", "batchA", "--slots", "4", "--schedule", "S2", "--k", "1",
                    "--eager-reset", "--cells", "A@4,B@4", "--out-len", "4", "--n-req", "4", "--dry-decode-ms", "0.2", "--dry-prefill-us-per-tok", "0.01",
                    "--idle-s", "0", "--post-load-s", "0", "--sampler", "off", "--input-set", inp, "--requests", req, "--out-root", os.path.join(td, "out")]
            runs = {}
            for tag, extra in (("base", []), ("t109", ["--split", "layers", "--lite-staging", "--device-reset"])):
                # lever env of the calling process must not leak in (test_warmup_a.py:21 sets T106_CS_SITES at import when run in the same process;
                # serve_bench.read_levers then refuses the partial lever set): the dry runs use no lever env, as TASK-108 run_measure.sh DRY
                env = {k: v for k, v in os.environ.items() if not k.startswith(("T105_", "T106_"))}
                p = subprocess.run(base + ["--process-tag", tag] + extra, capture_output=True, text=True, timeout=60, env=env)
                self.assertEqual(p.returncode, 0, (tag, p.stderr[-2000:]))
                with open(os.path.join(td, "out", tag, "bench.jsonl"), encoding="utf-8") as f:
                    runs[tag] = [json.loads(ln) for ln in f if ln.strip()]
        for tag, recs in runs.items():
            reqs = [r for r in recs if r["kind"] == "request"]
            self.assertEqual([r["run_status"] for r in recs if r["kind"] == "end"], ["OK"], tag)
            self.assertEqual(sum(r["kind"] == "cell_end" for r in recs), 3, tag)
            self.assertTrue(reqs and all(r["failure"] is None for r in reqs), tag)
            self.assertTrue(next(r for r in recs if r["kind"] == "warmup_end")["valid"], tag)
            pieces = [s["piece"] for r in recs if r["kind"] == "s2_steps" for s in r["steps"] if s["piece"]]
            mig = [p for p in pieces if any(x[0] == "migrate" for x in p)]
            hdr = recs[0]["schedule"]
            if tag == "t109":
                self.assertTrue(all(r["prefill_phases"].get("prefill_pieces") for r in reqs))
                self.assertTrue(mig and all(p[[x[0] for x in p].index("migrate") + 1][0] == "reset" for p in mig))
                self.assertEqual((hdr["policy"], hdr["t109"]["split_plan_sha256"]), ("S2_k1_eager_split_lite_devreset", SP.plan_sha()))
            else:
                self.assertFalse(any("prefill_pieces" in r["prefill_phases"] for r in reqs))
                self.assertFalse(any(any(x[0] == "reset" for x in p) for p in mig))
                self.assertEqual(hdr["policy"], "S2_k1_eager")
                self.assertNotIn("t109", hdr)

    def test_12_pred_v2_deterministic(self):
        need = [os.path.join(OUT, f) for f in ("m0_m0.json", "m0_m5.json", "itl_attrib_n4r.json")]
        if not all(os.path.isfile(p) for p in need):
            self.skipTest(f"{OUT}: PRED_v2 inputs not here")
        pred = os.path.join(os.path.dirname(HERE), "bench", "s2_predict.py")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "PRED_v2.json")
            got = []
            for _ in range(2):
                p = subprocess.run([sys.executable, pred, "--v2", "--out", out], capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                with open(out, "rb") as f:
                    got.append(f.read())
        self.assertEqual(hashlib.sha256(got[0]).hexdigest(), hashlib.sha256(got[1]).hexdigest())
        doc = json.loads(got[0])
        self.assertEqual(sorted(doc["predictions"]), ["S2", "S2-T109"])
        self.assertEqual(sorted(doc["device_reset_sensitivity"]), ["dr10ms", "dr2ms", "dr6ms"])

    def test_13_n3_dry_t109(self):
        with tempfile.TemporaryDirectory() as td:
            rc = BA.check_s2_main(["--s2", "--dry", "--B", "4", "--tag", "t", "--out-dir", td, "--split", "layers", "--device-reset"])
            with open(os.path.join(td, "b3s2_t.json"), encoding="utf-8") as f:
                doc = json.load(f)
        self.assertEqual(rc, 0, doc["fails"])
        res = doc["results"]
        self.assertTrue(all(res[k]["pass"] for k in ("R-B7", "R-B3", "R-B6b", "R-B3z", "R-BT", "R-B5b", "R-B4")), {k: v.get("pass") for k, v in res.items()})
        self.assertEqual(sorted({r["mode"] for r in res["R-B3"]["runs"]}), ["all", "chunk", "layers", "ngram"])
        self.assertTrue(res["R-B3z"]["dirty_seen_before"])
        self.assertIn("device_reset", {p["piece"] for p in res["R-B6b"]["staging_pieces"]})

    def test_14_fault_detection(self):
        ids = ids_of(1024, 21)
        _s, lg_s, _cb = self._sealed(ids)
        orig_groups = SP.layer_groups
        SP.layer_groups = lambda layers, cuts: [g[:-1] if 8 in g and g[-1] == 8 else g for g in orig_groups(layers, cuts)]  # layer 8 dropped
        try:
            _st, lg_d, _cb2, _drop, _bea = self._split(ids)
        finally:
            SP.layer_groups = orig_groups
        self.assertNotEqual(lg_d, lg_s)

        ids = ids_of(4352, 22)
        _s, _lg, cb_s = self._sealed(ids)  # the stub carries no state across chunks: compare every chunk-end logit (chunks 0 / 1 have n-gram pieces)
        orig_rows = SP.NgramProxy.rows

        def rotated(self_, ids_, state, n_valid=None, advance=True):
            out = orig_rows(self_, ids_, state, n_valid, advance)
            return DT(out.rows[1:] + out.rows[:1])
        SP.NgramProxy.rows = rotated
        try:
            _st, _lg2, cb_d, _drop, _bea = self._split(ids)
        finally:
            SP.NgramProxy.rows = orig_rows
        self.assertNotEqual(cb_d, cb_s)

        class Leaky(BA.FakeBackend):
            def reset_staging(self):
                kv = dict(self.st["kv"])
                super().reset_staging()
                if kv:  # one staging tensor not zeroed
                    k0 = next(iter(kv))
                    self._write(self.st, k0, kv[k0])

        for cls, want in ((BA.FakeBackend, True), (Leaky, False)):
            bea = BA.BatchEngineA(None, 4, backend=cls(BA.POOL_SPLIT[4], S, 0.0, 0.0, 0.0, stateful=True, device_reset_ms=0.0))
            r = BA.S2Check(bea, 2, None, lambda x: x).rb3z()
            self.assertEqual(r["pass"], want, (cls.__name__, r))
            self.assertTrue(r["dirty_seen_before"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
