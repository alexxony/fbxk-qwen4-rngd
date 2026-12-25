"""TASK-108 DEC-092 Selected Approach 3: host token picking per request (design draft section 4). torch only (imported by the caller's process).

greedy(lg): first index of topk(lg, 64) over the whole logits row (run_model run_greedy, chat.py:139, serve_bench RealEngine.pick); the accuracy path R-B1 keeps
it unchanged. A plain int (FakeBackend logits) is the token itself.
RowSampler(params).pick(lg), params = SamplingParams(temperature, top_p, seed, n_valid):
  temperature <= 0 or top_p <= 0 -> greedy(lg), no random number drawn;
  else x = lg[:n_valid] converted to float64, / temperature (ids >= n_valid are lm_head padding rows, chat.py:140); p = exp(x - max x) / S in float64 with
       S = the last element of the sequential cumulative sum (torch.cumsum scans one dim in order: the same S for any thread count; a parallel
       torch.sum would not be). TASK-108 N3: in f32 a flat 248k-row distribution (nucleus of 10^5 tokens) moved the pick by 1-2 ranks between
       implementations and between machines (out/b3s2_b4 sampling judge 2 / 8 mismatches);
       top_p >= 1: the whole distribution in id order;
       top_p < 1: the nucleus = the shortest prefix of p sorted descending (equal values in ascending id order, a stable sort) whose cumulative sum (f64)
       reaches top_p (the first token always kept, the chat.py:142-144 rule). Found from topk(p, K) for K = 64, 4096, then the whole row (stable sort):
       every id with p >= the K-th value joins (so ties at the cut are whole and the set is a prefix of the full stable sort);
  then exactly ONE f64 uniform u in [0, 1) per token from the request's own torch.Generator().manual_seed(seed) and the inverse CDF: the first kept
  token whose f64 cumulative sum exceeds u * (sum of the kept probabilities). Every reduction is a sequential cumsum (thread-count independent).
pick_rows(lg, samplers): one [B, V] logits tensor (or a list of rows), row b picked by samplers[b] (None = padding row, skipped) -> (tokens, pick_ns per
row, perf_counter_ns around that row's pick).
n_valid = the tokenizer vocabulary size, len(tokenizer) as chat.py:293 passes it to its Sampler: default N_VALID_QWEN4 (overridable per request), bounded
by the lm_head rows LM_HEAD_ROWS.
"""
from __future__ import annotations

import time
from typing import NamedTuple

TOPK = 64  # chat.py:36, serve_bench.py TOPK, run_model run_greedy
LM_HEAD_ROWS = 248320  # kernels/bf16_variants.py:130 VOCAB: lm_head / logits rows, padding rows included (P0_HF_READ.md f5: Linear 2048 -> 248320)
MIN_VALID = 248047  # every chat stop id must be a valid token: <|im_end|> 248046 (chat.py:11)
# len(tokenizer) of Qwen4-35B-A3B-FP8: server snapshot .../snapshots/4d35041fcd017a5608bd83bb65388757919d029c/tokenizer-compat/tokenizer.json read by the
# conductor with jq (TASK-108, 2026-12-10): model.vocab 248,044 entries (ids 0..248043) + added_tokens 33 (ids 248044..248076, contiguous) -> 248,077.
N_VALID_QWEN4 = 248077


def greedy(lg) -> int:
    if isinstance(lg, int):
        return lg
    return int(lg.topk(TOPK)[1][0])


class SamplingParams(NamedTuple):
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    n_valid: int = N_VALID_QWEN4  # len(tokenizer) (chat.py:293); ids >= n_valid are lm_head padding rows

    @property
    def is_greedy(self) -> bool:
        return self.temperature <= 0 or self.top_p <= 0


class RowSampler:
    """Picker of one request: greedy, or temperature / top-p sampling from its own generator (one uniform per token)."""

    def __init__(self, params: SamplingParams, torch=None, vocab_rows: int = LM_HEAD_ROWS, min_valid: int = MIN_VALID):
        self.params, self.gen, self.draws = params, None, 0
        if params.is_greedy:
            return
        if torch is None:
            import torch  # noqa: PLC0415 - the engine process already holds it
        n = params.n_valid
        if n is None or not min_valid <= n <= vocab_rows:
            raise ValueError(f"n_valid {n}: the tokenizer vocabulary size (len(tokenizer), chat.py:293) in [{min_valid}, {vocab_rows}]")
        self.torch = torch
        self.gen = torch.Generator().manual_seed(int(params.seed))

    def pick(self, lg) -> int:
        p = self.params
        if self.gen is None:
            return greedy(lg)
        torch = self.torch
        x = lg[: p.n_valid].to(torch.float64) / p.temperature
        e = torch.exp(x - x.max())
        prob = e / torch.cumsum(e, 0)[-1]
        if p.top_p >= 1.0:
            kept, ids = prob, None
        else:
            kept, ids = self._nucleus(prob, p.top_p)
        c = torch.cumsum(kept, 0)
        u = float(torch.rand((), generator=self.gen, dtype=torch.float64))
        self.draws += 1
        j = min(int(torch.searchsorted(c, torch.tensor([u * float(c[-1])], dtype=torch.float64), right=True)[0]), c.numel() - 1)
        return j if ids is None else int(ids[j])

    def _nucleus(self, prob, top_p: float):
        torch, n = self.torch, prob.numel()
        k = TOPK
        while True:
            k = min(k, n)
            if k == n:  # the whole row: every id joins, no topk needed
                sel = torch.arange(n)
            else:
                thr = torch.topk(prob, k)[0][-1]
                sel = torch.nonzero(prob >= thr).reshape(-1)  # ascending ids
            sp, order = torch.sort(prob[sel], descending=True, stable=True)
            c = torch.cumsum(sp, 0)
            hit = torch.nonzero(c >= top_p).reshape(-1)
            if hit.numel():
                m = int(hit[0]) + 1
                return sp[:m], sel[order[:m]]
            if k == n:  # probabilities summing just below top_p (rounding): everything
                return sp, sel[order]
            k *= 64  # 64, 4096, whole row: a flat 248k-row distribution needs 3 rounds (the set is the same for any K schedule)


def pick_rows(lg, samplers) -> tuple[list, list]:
    """Row b of one [B, V] logits tensor (or list of rows) picked by samplers[b] (a RowSampler or any callable picker; None = not picked)."""
    toks, ns = [], []
    for b, s in enumerate(samplers):
        if s is None:
            toks.append(None)
            ns.append(None)
            continue
        f = s.pick if isinstance(s, RowSampler) else s
        t0 = time.perf_counter_ns()
        toks.append(f(lg[b]))
        ns.append(time.perf_counter_ns() - t0)
    return toks, ns
