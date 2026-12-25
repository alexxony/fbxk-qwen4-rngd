#!/usr/bin/env python3
"""CPU test of sampling.py (DEC-092 Selected Approach 3); needs torch + numpy (local: ~/venvs/t039/bin/python), < 60 s.

  ~/venvs/t039/bin/python serving/qwen4_port/engine/test_sampling.py

1. 10,000 random logits rows (several sizes / scales / temperatures / top_p, quantised rows with ties, nuclei larger than 64): token == an independent
   numpy implementation (full stable argsort, explicit nucleus loop, inverse CDF with np.searchsorted). The uniform u per token comes from a separate
   torch.Generator(seed) (the generator is shared, the selection is not); exactly one draw per sampled token (generator state compared).
2. Same seed + same logits -> same token sequence whatever the row index in the [B, V] batch and whatever the companion rows.
3. temperature 0, top_p 0, top_p -> 0 = greedy (topk(lg, 64)[1][0]); no random number drawn by greedy params.
4. ids >= n_valid never picked although the padding rows hold the largest logits.
5. Fixed 8-token distribution, first token of 10,000 seeds: chi-square p > 0.001 (top_p 1 and a top_p 0.8 nucleus).
6. N3 sampling dump (batch_engine_a.py --s2, NPU logits or the dry stand-in): every dumped token == the numpy sampler on the dumped logits with the same seed.
   NPU dump: ~/venvs/t039/bin/python serving/qwen4_port/engine/test_sampling.py --judge <out>/sampling_<tag>.json  (exit 0 = all equal)
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sampling as SP  # noqa: E402


def sampler(V: int, temp: float, top_p: float, seed: int, n_valid: int | None = None) -> SP.RowSampler:
    return SP.RowSampler(SP.SamplingParams(temp, top_p, seed, n_valid if n_valid is not None else V), torch=torch, vocab_rows=V, min_valid=1)


def np_pick(lg: np.ndarray, temp: float, top_p: float, n_valid: int, u: float) -> int:
    """Independent statement of the rule in float64: softmax of lg[:n_valid] / T (numpy exp, numpy pairwise sum), nucleus over the full stable descending
    order (first prefix whose cumulative sum reaches top_p), inverse CDF with np.searchsorted."""
    x = lg[:n_valid].astype(np.float64) / temp
    e = np.exp(x - x.max())
    p = e / e.sum()
    if top_p >= 1.0:
        order = np.arange(n_valid)
    else:
        full = np.argsort(-p, kind="stable")
        cs = np.cumsum(p[full])
        m = min(int(np.searchsorted(cs, top_p, side="left")) + 1, len(full))
        order = full[:m]
    c = np.cumsum(p[order])
    j = int(np.searchsorted(c, u * c[-1], side="right"))
    return int(order[min(j, len(order) - 1)])


def draws(seed: int, n: int) -> list[float]:
    g = torch.Generator().manual_seed(seed)
    return [float(torch.rand((), generator=g, dtype=torch.float64)) for _ in range(n)]


class SamplingTest(unittest.TestCase):
    def test_1_numpy_reference_10k(self):
        rng = np.random.default_rng(108)
        n, mism, doubled = 10_000, [], 0
        cases_per_seed = 10
        for s in range(n // cases_per_seed):
            V = int(rng.choice([512, 2048, 6000]))
            nv = V - int(rng.integers(0, 64))
            temp = float(rng.choice([0.3, 0.7, 1.0, 1.6]))
            top_p = float(rng.choice([0.05, 0.5, 0.9, 0.99, 1.0]))
            sm = sampler(V, temp, top_p, seed=1000 + s, n_valid=nv)
            us = draws(1000 + s, cases_per_seed)
            for t in range(cases_per_seed):
                scale = float(rng.choice([0.3, 2.0, 8.0]))
                lg = (rng.standard_normal(V) * scale).astype(np.float32)
                if rng.random() < 0.2:
                    lg = np.round(lg * 2) / 2  # ties
                got = sm.pick(torch.from_numpy(lg))
                want = np_pick(lg, temp, top_p, nv, us[t])
                if got != want:
                    mism.append((s, t, V, temp, top_p, got, want))
                if top_p < 1:
                    p = np.exp(lg[:nv] / temp - (lg[:nv] / temp).max())
                    p /= p.sum()
                    doubled += int(np.searchsorted(np.cumsum(np.sort(p)[::-1]), top_p) + 1 > 64)
            self.assertEqual(sm.draws, cases_per_seed)
            ref = torch.Generator().manual_seed(1000 + s)
            torch.rand(cases_per_seed, generator=ref, dtype=torch.float64)
            self.assertTrue(torch.equal(sm.gen.get_state(), ref.get_state()), "one uniform per sampled token")
        self.assertEqual(mism, [], mism[:5])
        self.assertGreater(doubled, 100)  # the K = 64 -> 128 -> ... path ran

    def test_2_row_and_companion_independent(self):
        V, steps = 4096, 30
        rng = np.random.default_rng(7)
        mine = [torch.from_numpy((rng.standard_normal(V) * 3).astype(np.float32)) for _ in range(steps)]
        seqs = []
        for B, row, comp_seed in ((1, 0, 0), (4, 0, 1), (4, 3, 2), (8, 5, 3)):
            crng = np.random.default_rng(comp_seed)
            samplers = [sampler(V, 0.8, 0.9, seed=99 if b == row else 500 + b + comp_seed) if b != row - 1 else None for b in range(B)]
            toks = []
            for t in range(steps):
                lg = torch.from_numpy((crng.standard_normal((B, V)) * 3).astype(np.float32))
                lg[row] = mine[t]
                out, ns = SP.pick_rows(lg, samplers)
                self.assertTrue(all(x is None or x >= 0 for x in ns))
                self.assertTrue(all((o is None) == (s is None) for o, s in zip(out, samplers)))
                toks.append(out[row])
            seqs.append(toks)
        self.assertTrue(all(s == seqs[0] for s in seqs), seqs)
        self.assertGreater(len(set(seqs[0])), 1)

    def test_3_greedy_cases(self):
        V = 248320
        g = torch.Generator().manual_seed(3)
        for _ in range(20):
            lg = torch.randn(V, generator=g) * 4
            want = int(torch.topk(lg, 64)[1][0])
            for params in (SP.SamplingParams(0.0, 0.9, 1, None), SP.SamplingParams(0.7, 0.0, 1, None)):
                s = SP.RowSampler(params)
                self.assertIsNone(s.gen)
                self.assertEqual(s.pick(lg), want)
            s = SP.RowSampler(SP.SamplingParams(0.7, 1e-12, 5, V))  # top_p -> 0: the nucleus is the top token
            self.assertEqual(s.pick(lg), want)
            self.assertEqual(s.draws, 1)
        self.assertEqual(SP.greedy(12345), 12345)
        with self.assertRaises(ValueError):
            SP.RowSampler(SP.SamplingParams(0.7, 0.9, 1, None))
        with self.assertRaises(ValueError):
            SP.RowSampler(SP.SamplingParams(0.7, 0.9, 1, V + 1))

    def test_4_padding_rows_never_picked(self):
        V, nv = 248320, 248077
        g = torch.Generator().manual_seed(4)
        for top_p in (1.0, 0.9):
            s = SP.RowSampler(SP.SamplingParams(1.0, top_p, 11, nv))
            for _ in range(300):
                lg = torch.randn(V, generator=g)
                lg[nv:] = 1e4
                self.assertLess(s.pick(lg), nv)
        self.assertGreaterEqual(SP.greedy(lg), nv)  # greedy keeps the whole row (unchanged accuracy path)

    def test_5_chi_square(self):
        logits = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
        p = np.exp(logits.numpy().astype(np.float64))
        p /= p.sum()
        crit = {7: 24.3219, 3: 16.2662}  # chi2.ppf(0.999, df)
        for top_p, keep in ((1.0, 8), (0.8, None)):
            if keep is None:
                keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)  # p is already descending
            q = p[:keep] / p[:keep].sum()
            cnt = np.zeros(8)
            for seed in range(10_000):
                cnt[sampler(8, 1.0, top_p, seed).pick(logits)] += 1
            self.assertEqual(cnt[keep:].sum(), 0)
            exp = 10_000 * q
            chi = float(((cnt[:keep] - exp) ** 2 / exp).sum())
            df = keep - 1
            self.assertIn(df, crit)
            self.assertLess(chi, crit[df], (top_p, cnt, chi))
            self.assertFalse(math.isnan(chi))

    def test_7_flat_full_vocab(self):
        """N3 regression: sd-1 logits over 248320 rows, T 0.8, top_p 0.9 (nucleus ~10^5 tokens): 500 picks == numpy; threads 1 vs 4 give the same tokens."""
        V, n = SP.LM_HEAD_ROWS, 500
        g = torch.Generator().manual_seed(7)
        rows = torch.randn(n, V, generator=g)
        us = draws(77, n)
        s = SP.RowSampler(SP.SamplingParams(0.8, 0.9, 77))
        got = [s.pick(rows[i]) for i in range(n)]
        want = [np_pick(rows[i].numpy(), 0.8, 0.9, SP.N_VALID_QWEN4, us[i]) for i in range(n)]
        self.assertEqual(got, want)
        self.assertTrue(all(t < SP.N_VALID_QWEN4 for t in got))
        nt = torch.get_num_threads()
        try:
            per = {}
            for th in (1, 4):
                torch.set_num_threads(th)
                s = SP.RowSampler(SP.SamplingParams(0.8, 0.9, 78))
                per[th] = [s.pick(rows[i]) for i in range(100)]
        finally:
            torch.set_num_threads(nt)
        self.assertEqual(per[1], per[4])

    def test_6_judge_dry_dump(self):
        import tempfile

        import batch_engine_a as BA
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(BA.check_s2_main(["--s2", "--dry", "--B", "2", "--tag", "s", "--out-dir", d]), 0)
            res = judge_dump(os.path.join(d, "sampling_s.json"))
            self.assertTrue(res["pass"], res)
            self.assertEqual(res["n"], 8)  # 2 rows x (prefill + 3 steps)


def judge_dump(path: str) -> dict:
    """Tokens of a check_s2 sampling dump vs np_pick on the dumped f32 logits; uniforms from torch.Generator(seed) drawn in step order per row."""
    import json

    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    lg = np.fromfile(os.path.join(os.path.dirname(path), doc["logits_file"]), dtype="<f4").reshape(-1, doc["V"])
    bad, n = [], 0
    for row in sorted({e["row"] for e in doc["entries"]}):
        es = sorted((e for e in doc["entries"] if e["row"] == row), key=lambda e: e["step"])
        us = draws(es[0]["seed"], len(es))
        for e, u in zip(es, us):
            want = np_pick(lg[e["row_index"]], e["temperature"], e["top_p"], e["n_valid"], u)
            n += 1
            if want != e["token"]:
                bad.append({"row": row, "step": e["step"], "dumped": e["token"], "numpy": want})
    return {"pass": not bad and n > 0, "n": n, "mismatches": bad}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--judge":
        r = judge_dump(sys.argv[2])
        print(r)
        raise SystemExit(0 if r["pass"] else 1)
    unittest.main(verbosity=2)
