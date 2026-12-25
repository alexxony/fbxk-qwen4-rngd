#!/usr/bin/env python3
"""CPU test of mtp_v2_host.py (TASK-172 slice 1, DEC-143): torch + the kernels/indexer.py import (furiosa.tcl) only, no device, seconds.

  python -m pytest -q serving/qwen4_port/engine/test_mtp_v2_host.py      (or: python serving/qwen4_port/engine/test_mtp_v2_host.py)

Every expected value below is written by hand from handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md (section 1 boundary rule and GDN 2-slot rollback, section 2
`host_indices_v2` table and `dense_gather_index_v2`, section 3 CS shape names); none is computed with mtp_v2_host or with indexer.host_indices.
1. section 2 table, r0 = 0..3 x n in {1, 2}, dense (p0 = 96..99, g0 = 24) and sparse (p0 = 2100..2103, g0 = 525) positions, p0 = 0.
2. p0 + 1 = 2051 boundary (p0 = 2049 dense n=2, 2050 dense n=1, 2051 sparse n=2) for the vectors, the dense gather and round_plan.
3. gcap clamp near the end (default 8192 and a small gcap).
4. round_plan around 2048..2052, remaining = 1, the position cap 32767.
5. GdnRoles accept / reject / accept sequences, reset, the 30 persistent / partner slots.
6. Invalid inputs raise (n = 2 dense with p0 + 2 > 2051, n outside {1, 2}, negative p0, gather width too small).
7. v2_shape under the on14 site selection, refusal of any other selection or lever set.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

os.environ.setdefault("FURIOSA_TORCH_PROFILE", "warn")  # before torch / furiosa (indexer.py imports furiosa.tcl on first use)
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as eng  # noqa: E402  (lever names of the fixtures only)
import mtp_v2_host as MH  # noqa: E402

KEYS = ("slot_idx", "group_idx", "tail_idx", "query_counts", "complete", "complete4", "kv_scatter")
T0123, T4567, T4566 = [0, 1, 2, 3], [4, 5, 6, 7], [4, 5, 6, 6]


def row(slot, group, tail, qc, comp, c4, kv) -> dict:
    return dict(zip(KEYS, (slot, group, tail, qc, comp, c4, kv)))


# (p0, n) -> hand-written vectors (v3 section 2 table). r0 = p0 % 4, g0 = p0 // 4.
TABLE = {
    # dense, g0 = 24
    (96, 2): row([0, 1], [24, 25], T0123, [97, 98], [24, 24], [96, 96], [97, 98]),
    (96, 1): row([0, 7], [24, 25], T0123, [97, 97], [24, 24], [96, 96], [97, 0]),
    (97, 2): row([1, 2], [24, 25], T0123, [98, 99], [24, 24], [96, 96], [98, 99]),
    (97, 1): row([1, 7], [24, 25], T0123, [98, 98], [24, 24], [96, 96], [98, 0]),
    (98, 2): row([2, 3], [24, 25], T0123, [99, 100], [24, 25], [96, 100], [99, 100]),  # tail stays on window group 0 (the sealed rule would give 4..7)
    (98, 1): row([2, 7], [24, 25], T0123, [99, 99], [24, 24], [96, 96], [99, 0]),
    (99, 2): row([3, 4], [24, 25], T4567, [100, 101], [25, 25], [100, 100], [100, 101]),
    (99, 1): row([3, 7], [24, 25], T4566, [100, 100], [25, 25], [100, 100], [100, 0]),  # padding key in window row 7 never enters the tail
    # sparse, g0 = 525
    (2100, 2): row([0, 1], [525, 526], T0123, [2101, 2102], [525, 525], [2100, 2100], [2101, 2102]),
    (2100, 1): row([0, 7], [525, 526], T0123, [2101, 2101], [525, 525], [2100, 2100], [2101, 0]),
    (2101, 2): row([1, 2], [525, 526], T0123, [2102, 2103], [525, 525], [2100, 2100], [2102, 2103]),
    (2101, 1): row([1, 7], [525, 526], T0123, [2102, 2102], [525, 525], [2100, 2100], [2102, 0]),
    (2102, 2): row([2, 3], [525, 526], T0123, [2103, 2104], [525, 526], [2100, 2104], [2103, 2104]),
    (2102, 1): row([2, 7], [525, 526], T0123, [2103, 2103], [525, 525], [2100, 2100], [2103, 0]),
    (2103, 2): row([3, 4], [525, 526], T4567, [2104, 2105], [526, 526], [2104, 2104], [2104, 2105]),
    (2103, 1): row([3, 7], [525, 526], T4566, [2104, 2104], [526, 526], [2104, 2104], [2104, 0]),
    # first position
    (0, 2): row([0, 1], [0, 1], T0123, [1, 2], [0, 0], [0, 0], [1, 2]),
    (0, 1): row([0, 7], [0, 1], T0123, [1, 1], [0, 0], [0, 0], [1, 0]),
    # p0 + 1 = 2051 boundary, g0 = 512 (2048 = 4 * 512)
    (2049, 2): row([1, 2], [512, 513], T0123, [2050, 2051], [512, 512], [2048, 2048], [2050, 2051]),
    (2050, 1): row([2, 7], [512, 513], T0123, [2051, 2051], [512, 512], [2048, 2048], [2051, 0]),
    (2051, 2): row([3, 4], [512, 513], T4567, [2052, 2053], [513, 513], [2052, 2052], [2052, 2053]),
    (2051, 1): row([3, 7], [512, 513], T4566, [2052, 2052], [513, 513], [2052, 2052], [2052, 0]),
    # last group of the default gcap 8192 (32764 = 4 * 8191): window group 1 falls on the trash row 8192
    (32763, 2): row([3, 4], [8190, 8191], T4567, [32764, 32765], [8191, 8191], [32764, 32764], [32764, 32765]),
    (32766, 2): row([2, 3], [8191, 8192], T0123, [32767, 32768], [8191, 8192], [32764, 32768], [32767, 32768]),
    (32767, 1): row([3, 7], [8191, 8192], T4566, [32768, 32768], [8192, 8192], [32768, 32768], [32768, 0]),
}


class HostIndicesV2(unittest.TestCase):
    def check(self, got: dict, want: dict, tag: str):
        self.assertEqual(set(got), set(KEYS), tag)
        for k in KEYS:
            self.assertEqual(got[k].dtype, torch.int32, f"{tag} {k}")
            self.assertEqual(got[k].dim(), 1, f"{tag} {k}")
            self.assertEqual(got[k].tolist(), want[k], f"{tag} {k}")

    def test_table(self):
        for (p0, n), want in TABLE.items():
            self.check(MH.host_indices_v2(p0, n), want, f"p0={p0} n={n}")

    def test_small_gcap_clamp(self):
        g = lambda p0, n: MH.host_indices_v2(p0, n, gcap=32)["group_idx"].tolist()  # noqa: E731
        self.assertEqual(g(40, 2), [10, 11])
        self.assertEqual(g(123, 2), [30, 31])
        self.assertEqual(g(126, 2), [31, 32])  # g0 + 1 = 32 = trash row
        self.assertEqual(g(127, 1), [31, 32])
        self.assertEqual(g(130, 1), [32, 32])  # past the capacity: both window groups on the trash row
        self.assertEqual(MH.host_indices_v2(126, 2, gcap=32)["complete"].tolist(), [31, 32])  # the clamp touches group_idx only

    def test_invalid(self):
        for p0, n in ((5, 0), (5, 3), (-1, 1), (-1, 2)):
            with self.assertRaises(ValueError, msg=f"p0={p0} n={n}"):
                MH.host_indices_v2(p0, n)

    def test_indexer_module_is_the_engine_copy(self):
        MH.host_indices_v2(0, 1)
        ix = sys.modules["t103_kernel_indexer"]  # the key engine.Runtime registers (engine.py:207): one module copy per process
        self.assertIs(MH.window_geometry, ix.window_geometry)
        self.assertEqual((MH.GROUP, MH.GCAP, MH.A_PAD, MH.DENSE_MAX_VISIBLE, MH.window_geometry(2)), (4, 8192, 2056, 2051, (8, 2)))


class DenseGatherV2(unittest.TestCase):
    def test_small_width_by_hand(self):
        idx, mask = MH.dense_gather_index_v2(5, 2, a=10)
        self.assertEqual((idx.dtype, tuple(idx.shape), mask.dtype, tuple(mask.shape)), (torch.int32, (2, 10), torch.bool, (2, 1, 10)))
        self.assertEqual(idx.tolist(), [[1, 2, 3, 4, 5, 6, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 0, 0, 0]])  # row 0 never holds d1's slot 7
        self.assertEqual(mask[:, 0].tolist(), [[True] * 6 + [False] * 4, [True] * 7 + [False] * 3])
        idx, mask = MH.dense_gather_index_v2(5, 1, a=10)
        self.assertEqual(idx.tolist(), [[1, 2, 3, 4, 5, 6, 0, 0, 0, 0]] * 2)  # padding row = copy of row 0
        self.assertEqual(mask[:, 0].tolist(), [[True] * 6 + [False] * 4] * 2)
        idx, mask = MH.dense_gather_index_v2(0, 2, a=4)
        self.assertEqual(idx.tolist(), [[1, 0, 0, 0], [1, 2, 0, 0]])
        self.assertEqual(mask[:, 0].tolist(), [[True, False, False, False], [True, True, False, False]])

    def test_boundary_2051(self):
        idx, mask = MH.dense_gather_index_v2(2049, 2)  # rows see 2050 / 2051 tokens
        self.assertEqual((tuple(idx.shape), tuple(mask.shape)), ((2, 2056), (2, 1, 2056)))
        self.assertEqual(mask[:, 0].sum(dim=1).tolist(), [2050, 2051])
        self.assertEqual(idx[:, [0, 2049, 2050, 2051]].tolist(), [[1, 2050, 0, 0], [1, 2050, 2051, 0]])
        self.assertTrue(bool((idx[mask[:, 0]] > 0).all()) and bool((idx[~mask[:, 0]] == 0).all()))
        idx, mask = MH.dense_gather_index_v2(2050, 1)  # p0 + 1 = 2051: dense n=1, both rows = slots 1..2051
        self.assertEqual(mask[:, 0].sum(dim=1).tolist(), [2051, 2051])
        self.assertEqual(idx[:, [0, 2050, 2051]].tolist(), [[1, 2051, 0], [1, 2051, 0]])

    def test_invalid(self):
        for p0, n, kw in ((2050, 2, {}), (2051, 1, {}), (2051, 2, {}), (2052, 2, {}), (4000, 1, {}),  # a real row would see > 2051 tokens
                          (5, 2, {"a": 6}),  # row 1 needs 7 slots
                          (5, 0, {}), (5, 3, {}), (-1, 1, {})):
            with self.assertRaises(ValueError, msg=f"p0={p0} n={n} {kw}"):
                MH.dense_gather_index_v2(p0, n, **kw)
        MH.dense_gather_index_v2(5, 1, a=6)  # exactly fits


class RoundPlan(unittest.TestCase):
    def test_boundary_rule(self):
        want = {(0, 2): (2, "dense"), (100, 2): (2, "dense"), (100, 7): (2, "dense"),
                (2048, 5): (2, "dense"),  # rows see 2049 / 2050
                (2049, 5): (2, "dense"),  # rows see 2050 / 2051
                (2050, 5): (1, "dense"),  # row 0 sees 2051 (dense), row 1 would see 2052 (sparse)
                (2051, 5): (2, "sparse"),  # rows see 2052 / 2053
                (2052, 5): (2, "sparse"), (4000, 2): (2, "sparse")}
        for (p0, rem), w in want.items():
            self.assertEqual(MH.round_plan(p0, rem), w, f"p0={p0} remaining={rem}")

    def test_one_token_remaining(self):
        for p0, regime in ((0, "dense"), (100, "dense"), (2049, "dense"), (2050, "dense"), (2051, "sparse"), (3000, "sparse")):
            self.assertEqual(MH.round_plan(p0, 1), (1, regime), f"p0={p0}")

    def test_position_cap(self):
        self.assertEqual(MH.round_plan(32766, 9), (2, "sparse"))  # d1 at 32767, the last position with a KV slot (slot 32768 of Nb 32769)
        self.assertEqual(MH.round_plan(32767, 9), (1, "sparse"))
        for p0, rem in ((32768, 9), (-1, 2), (10, 0), (10, -3)):
            with self.assertRaises(ValueError, msg=f"p0={p0} remaining={rem}"):
                MH.round_plan(p0, rem)

    def test_dense_plans_have_a_dense_index(self):
        for p0 in range(2040, 2051):  # every dense plan up to the boundary is accepted by the dense gather; the first sparse plan is refused by it
            n, regime = MH.round_plan(p0, 4)
            self.assertEqual(regime, "dense")
            MH.dense_gather_index_v2(p0, n)
        n, regime = MH.round_plan(2051, 4)
        self.assertEqual(regime, "sparse")
        with self.assertRaises(ValueError):
            MH.dense_gather_index_v2(2051, n)


class GdnRolesTest(unittest.TestCase):
    def draft_all(self, r):
        for l in r.layers:
            r.call1(l)

    def test_slots_of_the_model(self):
        r = MH.GdnRoles()
        self.assertEqual(len(r.layers), 30)
        self.assertEqual(r.layers[:5] + r.layers[-2:], (0, 1, 2, 4, 5, 37, 38))  # layers 3, 7, ..., 39 are attention layers
        self.assertEqual(sorted(r.slots(l)[0] for l in r.layers), list(range(1, 31)))
        self.assertEqual(sorted(r.slots(l)[1] for l in r.layers), list(range(31, 61)))
        self.assertEqual((r.slots(0), r.slots(1), r.slots(4), r.slots(38)), ((1, 31), (2, 32), (4, 34), (30, 60)))

    def test_accept_reject_accept(self):
        r = MH.GdnRoles()
        self.assertEqual((r.call0(0), r.call1(0), r.call0(38), r.call1(38)), ((1, 1), (1, 31), (30, 30), (30, 60)))
        self.draft_all(r)
        r.commit(True)  # accept: partner is current
        self.assertEqual((r.current(0), r.call0(0), r.call1(0), r.call0(38), r.call1(38)), (31, (31, 31), (31, 1), (60, 60), (60, 30)))
        self.draft_all(r)
        r.commit(False)  # reject: unchanged
        self.assertEqual((r.current(0), r.call0(0), r.call1(0), r.current(38)), (31, (31, 31), (31, 1), 60))
        self.draft_all(r)
        r.commit(True)  # accept: back on the persistent slots
        self.assertEqual((r.current(0), r.call0(0), r.call1(0), r.call0(38), r.call1(38)), (1, (1, 1), (1, 31), (30, 30), (30, 60)))

    def test_reject_first_and_reset(self):
        r = MH.GdnRoles(layers=(0, 1))
        self.assertEqual(r.layers, (0, 1))
        self.draft_all(r)
        r.commit(False)
        self.assertEqual((r.call0(1), r.call1(1)), ((2, 2), (2, 32)))
        self.draft_all(r)
        r.commit(True)
        self.draft_all(r)
        r.commit(False)
        self.assertEqual((r.current(0), r.current(1)), (31, 32))
        r.reset()  # request start: every layer back on its persistent slot
        self.assertEqual((r.call0(0), r.call1(0), r.call0(1), r.call1(1)), ((1, 1), (1, 31), (2, 2), (2, 32)))

    def test_accept_needs_the_draft_call_of_every_layer(self):
        r = MH.GdnRoles(layers=(0, 1))
        r.call0(0)  # n=1 round: no d1 call
        r.call0(1)
        with self.assertRaises(RuntimeError):
            r.commit(True)
        r.call1(0)  # d1 of one layer only
        with self.assertRaises(RuntimeError):
            r.commit(True)
        self.assertEqual((r.current(0), r.current(1)), (1, 2))
        r.call1(0)
        r.commit(False)  # the reject ends the round: the next accept needs its own d1 calls
        r.call1(1)
        with self.assertRaises(RuntimeError):
            r.commit(True)

    def test_attention_layer_refused(self):
        with self.assertRaises(ValueError):
            MH.GdnRoles(layers=(0, 3))


class V2Shape(unittest.TestCase):
    ON14 = "U12:decode,ATT:decode"

    def lev(self, **over):
        return {**dict.fromkeys(eng.LEVERS, True), **over}

    def test_on14_names(self):
        want = {"U2": "V2", "U3": "V2", "U4": "V2", "U7": "V2", "U8": "V2", "U9": "V2", "U10": "V2", "U13a": "V2", "U15": "V2", "U16": "V2", "R2": "V2", "R1s": "V2",
                "U11a": "V2~cs", "U12": "V2~cs", "M_ATT_A": "V2", "M_ATT_B": "V2~cs", "M_GDN_B2c_s": "V2", "M_GDN_B2c_r": "V2", "U7~cs": "V2r"}
        with mock.patch.dict(os.environ, {"T106_CS_SITES": self.ON14}):
            got = {u: MH.v2_shape(u, self.lev()) for u in want}
        self.assertEqual(got, want)
        sel = {"U12": frozenset({"decode"}), "U11a": frozenset({"decode"}), "U11c": frozenset({"decode"})}  # the on14 selection written out
        self.assertEqual({u: MH.v2_shape(u, self.lev(), sel) for u in want}, want)

    def test_refusals(self):
        for sites in ("", "U12:decode", "ATT:decode", "U7:decode,U12:decode,ATT:decode", "U12:P256,ATT:decode"):
            with mock.patch.dict(os.environ, {"T106_CS_SITES": sites}):
                with self.assertRaises(RuntimeError, msg=f"sites={sites!r}"):
                    MH.v2_shape("U12", self.lev())
        with mock.patch.dict(os.environ, {"T106_CS_SITES": self.ON14}):
            for off in ("T106_CONFORM_SKIP", "T105_MERGE_AB"):
                with self.assertRaises(RuntimeError, msg=off):
                    MH.v2_shape("U12", self.lev(**{off: False}))
            with self.assertRaises(RuntimeError):
                MH.v2_shape("U12", {})


if __name__ == "__main__":
    unittest.main()
