"""CPU teacher-forced replay of a projected attention layer, not a logits/model runner.

Input KV and indexer tensors are post-projection/post-RoPE. No weight loading,
model sampling, or synthetic replacement for the other layers. A request picker
receives the attention output and supplies the next teacher token.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch

from batch import DynamicBatch, DynamicScheduler
from kv_pool import KVPool
from mixed_index import select_batch
import state


class LayerTrace(NamedTuple):
    kv: torch.Tensor       # [T,2,Hkv,D], K then V, no DUMMY
    ck: torch.Tensor       # [T//4,Dix], complete compressed groups
    query: torch.Tensor    # [N,Hq,D], last prompt query then N-1 decode queries
    index_q: torch.Tensor  # [N,Hix,Dix], same positions


class AttentionReplay:
    eos = state.EOS

    def __init__(self, pool, traces):
        self.pool, self.traces = pool, traces
        sample = next(iter(traces.values()))
        self.kv = sample.kv.new_zeros((pool.physical_size, *sample.kv.shape[1:]))
        self.stage = sample.kv.new_zeros((pool.max_context + 1, *sample.kv.shape[1:]))
        self.ck = sample.ck.new_empty((pool.slots, pool.max_context // 4, sample.ck.size(-1)))
        self.rows = [None] * pool.slots
        self.covered = 0

    def bind(self, req, lease):
        trace = self.traces[req.req_id]
        n = lease.tokens - 1  # final output token is not an input
        if (len(trace.kv) < n or len(trace.ck) < n // 4 or len(trace.query) < req.max_tokens
                or len(trace.index_q) < req.max_tokens or trace.kv.shape[1:] != self.kv.shape[1:]
                or trace.ck.shape[1:] != self.ck.shape[2:]):
            raise ValueError('insufficient or incompatible projected tensors')
        self.staged = trace
        self.rows[lease.row] = (trace, len(req.ids) - 1)

    def reset_staging(self):
        # The next prefill overwrites exactly [1, covered]; DUMMY is immutable.
        self.covered = 0

    @staticmethod
    def plan(ids):
        return state.plan_chunks(len(ids))

    def prefill_chunk(self, ids, ci, ch, row_cb=None):
        if ch.p0 != self.covered:
            raise ValueError('non-contiguous staging chunk')
        end = ch.p0 + ch.n
        self.stage[ch.p0 + 1:end + 1].copy_(self.staged.kv[ch.p0:end])
        self.covered = end
        if end != len(ids):
            return None
        output = self._attention(self.stage, [self.staged.ck], [self.staged.query[0]], [self.staged.index_q[0]], [end - 1], [0])[0]
        if not torch.isfinite(output).all():
            raise ValueError('non-finite prefill attention')
        if row_cb is not None:
            row_cb(end - 1, output)
        return output

    def prefill_end(self, ids):
        return {'pos': self.covered, 'ids': ids, 'ngram': None, 'ple_state': None}

    def migrate(self, lease, valid, check=False):
        self.pool.migrate(lease, self.kv, self.stage, valid)
        complete = valid // 4
        self.ck[lease.row, :complete].copy_(self.staged.ck[:complete])
        if check:
            if (not torch.equal(self.kv[lease.base:lease.base + valid + 1], self.stage[:valid + 1])
                    or not torch.equal(self.ck[lease.row, :complete], self.staged.ck[:complete])):
                raise ValueError('staging and migrated state differ')
            return True

    def release(self, lease):
        self.rows[lease.row] = None

    def decode(self, inputs, positions, bases, scatter, active, reqs):
        queries, index_queries = [], []
        for i, pos in enumerate(positions):
            if not active[i]:
                self.kv[scatter[i]].zero_()
                continue
            trace, first = self.rows[i]
            self.kv[scatter[i]].copy_(trace.kv[pos])
            if pos % 4 == 3:
                self.ck[i, pos // 4].copy_(trace.ck[pos // 4])
            queries.append(trace.query[pos - first])
            index_queries.append(trace.index_q[pos - first])
        live = [i for i, a in enumerate(active) if a]
        results = self._attention(self.kv, [self.ck[i] for i in live], queries, index_queries,
                                  [positions[i] for i in live], [bases[i] for i in live])
        outputs = [None] * len(active)
        for i, output in zip(live, results):
            outputs[i] = output
        return outputs, [None if o is None else int((~torch.isfinite(o)).sum()) for o in outputs]

    @staticmethod
    def _attention(kv, keys, queries, index_queries, positions, bases):
        # Independent CK per row. Never score stale groups beyond the visible prefix.
        scores = []
        for ck, iq, p in zip(keys, index_queries, positions):
            raw = iq.float() @ ck[:(p + 1) // 4].float().T
            scores.append((raw.relu_().sum(0) * (1 / math.sqrt(iq.size(-1)))).tolist())
        selected = select_batch(scores, positions, bases)
        gather = torch.tensor([s.gather for s in selected], dtype=torch.long)
        valid = torch.tensor([s.valid for s in selected], dtype=torch.bool)
        k, v = kv[gather].unbind(2)  # [B,A,Hkv,D]
        q = torch.stack(queries).float()
        grouped = q.unflatten(1, (k.size(2), -1))
        logits = (grouped @ k.float().permute(0, 2, 3, 1)) * (1 / math.sqrt(q.size(-1)))
        logits.masked_fill_(~valid[:, None, None, :], -math.inf)
        return (logits.softmax(-1) @ v.float().transpose(1, 2)).flatten(1, 2)


def replay_scheduler(traces, *, total_tokens=131072, **options):
    """One entry point for short and long projected requests, with S2 callbacks."""
    pool = KVPool(total_tokens)
    return DynamicScheduler(DynamicBatch(AttentionReplay(pool, traces), pool), **options)
