"""TASK-108 DEC-092 Selected Approach 1: S1 / S2 event loop over batch_engine_a.BatchEngineA (NPU backend or FakeBackend). No torch / furiosa import.

Policy S1 (DEC-090 section 5; serve_bench.py run_cell_batch + serve_cohort_a): when every row is free and the staging state is idle, up to `slots` arrived
requests take rows 0.. in arrival order; each is admitted atomically (begin + every chunk + finish = BatchEngineA.admit) and picks token 1; then batched
steps until every row ended.
Policy S2(k, eager_reset, fragments) (S2-B; k = 0 with fragments off = S2-A, its control arm): at every boundary at most one admission piece, then up to k
batched steps while some row is active; with no active row the pieces run back to back. A piece is: 'reset' (begin) | 'chunk i' | the last chunk + finish
(migration and activation in one piece, DEC-092 'last chunk + migration') | with fragments off the whole admission | with eager_reset, the reset_ahead of
a staging state used since its last reset when no request can be admitted (after a begin that follows reset_ahead, chunk 0 runs in the same piece).
split='layers' (TASK-109 DEC-094 L2 / L2b; S2 only, default 'off' = the TASK-108 pieces above): the scheduler puts the engine in split mode
(BatchEngineA.set_split) so 'chunk i' becomes the chunk's staging_split pieces, each a piece of its own: 'ngram' (n-gram row precompute of a row range)
and 'layers' (one layer group; the chunk's last group carries U20 + logits); the last group of the last chunk + finish stay one piece. The same k steps
follow every piece (DEC-094: k = 1 at every boundary).
Row choice (packing, DEC-092 / design draft section 2): among free rows, the pool with the most active rows first, then the lowest row (B4x2: one pool
fills, a pool without active rows is not stepped).
End at the step boundary, row released at once: token in the request's stop set ('stop'), max_tokens ('length'), next decode position > 32767
('position_cap'), timeout from t_arr ('timeout': checked when a queued request is taken, and for the staged / running requests before every piece and
step), exception ('error': in an admission -> that request; in a batched step -> every running request, as serve_cohort_a).
on_token(req_id, token, t_ns, finish_reason): token time = perf_counter_ns right after the picker returned the host int (DEC-089 section 1; serve_bench
serve_cohort_a: picks of one step in row order after the step's logits, then the rows that ended are released); finish_reason None while running;
timeout / error call it with token None. on_done(request) after the release (closed-loop clients submit their next request there).
Records: steps (active rows, the piece run right before this step or None, wall_ns of decode_batch, pools run), events (admit / first_token / end with
the step count), per request: row / pool / region, t_arr / t_start (admission start) / t_tok, parts (reset / prefill / migration ns of
BatchEngineA.last_admit), slices, interleaved_decode = batched steps counted between its admission start and its token 1.
"""
from __future__ import annotations

import bisect
import time
from typing import NamedTuple

from sampling import greedy  # engine/sampling.py (same directory): topk(lg, 64)[1][0], the serve_bench / run_model greedy pick

MAX_POS = 32767  # batch_engine_a.MAX_POS (DEC-090 section 5)
CHAT_STOP = frozenset((248046, 248044))  # generation_config eos ids <|im_end|>, <|endoftext|> (chat.py:11); the benchmark default is no stop token (DEC-089)


class Policy(NamedTuple):
    name: str = "S2"  # "S1" | "S2"
    k: int = 2  # batched steps after each admission piece (DEC-092: fixed in PREREG v1, provisional 2)
    eager_reset: bool = True
    fragments: bool = True
    split: str = "off"  # "off" | "layers" (DEC-094 L2 / L2b, S2 only)


S1 = Policy("S1", 0, False, False)


class Request:
    __slots__ = ("req_id", "ids", "t_arr", "max_tokens", "stop", "meta", "picker", "row", "pool", "region", "t_start", "t_tok", "pick_ns", "tokens", "reason",
                 "failure", "interleaved_decode", "parts", "slices", "s0")

    def __init__(self, req_id, ids, t_arr: int, max_tokens: int, stop=frozenset(), meta=None, picker=None):
        """picker: this request's token picker (sampling.RowSampler(params).pick); None = the scheduler's picker."""
        if not ids or max_tokens < 1:
            raise ValueError(f"request {req_id}: empty prompt or max_tokens < 1")
        self.req_id, self.ids, self.t_arr, self.max_tokens, self.stop, self.meta = req_id, list(ids), int(t_arr), int(max_tokens), frozenset(stop), meta
        self.picker = picker
        self.row = self.pool = self.region = self.t_start = self.reason = self.failure = self.interleaved_decode = self.parts = self.slices = self.s0 = None
        self.t_tok, self.pick_ns, self.tokens = [], [], []

    def record(self) -> dict:
        return {"req_id": self.req_id, "prompt_len": len(self.ids), "max_tokens": self.max_tokens, "row": self.row, "pool": self.pool, "region": self.region,
                "t_arr_ns": self.t_arr, "t_start_ns": self.t_start, "t_tok_ns": list(self.t_tok), "pick_ns": list(self.pick_ns), "tokens": list(self.tokens),
                "finish_reason": self.reason, "failure": self.failure, "interleaved_decode": self.interleaved_decode, "parts": self.parts, "slices": self.slices,
                "meta": self.meta}


def _err(ex: BaseException) -> dict:
    return {"type": "exception", "text": f"{type(ex).__name__}: {str(ex)[:2000]}"}


class S2Scheduler:
    def __init__(self, engine, policy: Policy, picker=greedy, on_token=None, on_done=None, timeout_s: float = 600.0, clock=time.perf_counter_ns,
                 sleep=time.sleep):
        if policy.name not in ("S1", "S2") or policy.k < 0 or policy.split not in ("off", "layers"):
            raise ValueError(f"policy {policy}: name S1 / S2, k >= 0, split off / layers")
        if policy.name == "S1" and policy != S1:
            raise ValueError("S1 takes no k / eager reset / fragments / split")
        if policy.split == "layers":
            if not hasattr(engine, "set_split"):
                raise ValueError("split='layers' needs a BatchEngineA (set_split)")
            engine.set_split(True)
        elif getattr(engine, "split", False):
            engine.set_split(False)
        self.e, self.policy, self.picker, self.on_token, self.on_done = engine, policy, picker, on_token, on_done
        self.lim, self.clock, self.sleep = int(timeout_s * 1e9), clock, sleep
        self.queue: list = []  # (t_arr, seq, Request), arrival order
        self.live: dict = {}  # row -> running Request
        self.adm: Request | None = None  # the staged request (S2)
        self.steps: list = []
        self.events: list = []
        self.done: list = []
        self.n_steps, self._seq, self._piece, self._dirty = 0, 0, None, True  # _dirty: staging used (or never reset) since its last reset

    # ------------------------------------------------------------------ queue
    def submit(self, req: Request) -> None:
        bisect.insort(self.queue, (req.t_arr, self._seq, req))
        self._seq += 1

    def _arrived(self, now: int) -> bool:
        return bool(self.queue) and self.queue[0][0] <= now

    def _take(self) -> Request | None:
        """First arrived request whose wait is within the timeout; expired ones end here ('timeout', no device work, serve_cohort_a's check)."""
        while True:
            now = self.clock()
            if not self._arrived(now):
                return None
            req = self.queue.pop(0)[2]
            if now - req.t_arr <= self.lim:
                return req
            self._end(req, "timeout", {"type": "timeout", "text": f"wait {(now - req.t_arr) / 1e9:.1f} s > {self.lim / 1e9} s before the request's prefill started"})

    def _free_row(self) -> int | None:
        rows = self.e.rows
        free = [r for r in rows if r.req is None and (self.adm is None or self.adm.row != r.index)]
        if not free:
            return None
        act = [0] * len(self.e.sizes)
        for r in rows:
            act[r.pool] += r.req is not None
        return min(free, key=lambda r: (-act[r.pool], r.index)).index

    # ------------------------------------------------------------------ main loop
    def run(self) -> list:
        """Until the queue, the staging state and every row are empty (on_done may submit more). Returns the finished requests in end order."""
        while self.queue or self.live or self.adm is not None:
            self._expire()
            piece = self._s1_cohort() if self.policy.name == "S1" else self._next_piece()
            if piece is not None:
                self._piece = piece
                for _ in range(self.policy.k):
                    if not self._step():
                        break
                continue
            if self._step():
                continue
            if self.adm is None and self.queue:  # nothing runnable before the next arrival
                wait = self.queue[0][0] - self.clock()
                if wait > 0:
                    self.sleep(wait / 1e9)
        return self.done

    def _expire(self) -> None:
        now = self.clock()
        if self.adm is not None and now - self.adm.t_arr > self.lim:
            req, self.adm = self.adm, None
            self.e.abort()
            self._end(req, "timeout", {"type": "timeout", "text": f"{(now - req.t_arr) / 1e9:.1f} s since t_arr > {self.lim / 1e9} s during its admission"})
        for row in sorted(self.live):
            req = self.live[row]
            if now - req.t_arr > self.lim:
                self._end(req, "timeout", {"type": "timeout", "text": f"{(now - req.t_arr) / 1e9:.1f} s since t_arr > {self.lim / 1e9} s after {len(req.tokens)} tokens"})

    # ------------------------------------------------------------------ admission pieces
    def _start(self, req: Request, row: int) -> None:
        req.row, req.t_start, req.s0 = row, self.clock(), self.n_steps
        self._dirty = True
        self.events.append(("admit", req.req_id, row, self.n_steps))

    def _s1_cohort(self) -> list | None:
        if self.live or not self._arrived(self.clock()):
            return None
        cohort = []
        while len(cohort) < self.e.slots and self._arrived(self.clock()):
            cohort.append(self.queue.pop(0)[2])
        piece: list = []
        for j, req in enumerate(cohort):
            now = self.clock()
            if now - req.t_arr > self.lim:
                self._end(req, "timeout", {"type": "timeout", "text": f"wait {(now - req.t_arr) / 1e9:.1f} s > {self.lim / 1e9} s before the request's prefill started"})
                continue
            self._start(req, j)
            try:
                lg = self.e.admit(j, req.ids)
            except Exception as ex:  # noqa: BLE001 - per-request failure; the row stays free
                self._end(req, "error", _err(ex))
                continue
            piece += [tuple(d.values()) for d in self.e.last_admit["slices"]]  # Slice._asdict order: kind, chunk, P, wall_ns, p0, n
            if self.e.last_admit.get("post_reset") is not None:  # DEC-094 L1: the device reset attached to the migration
                piece.append(tuple(self.e.last_admit["post_reset"].values()))
            self._activate(req, lg)
        return piece

    def _next_piece(self) -> list | None:
        e = self.e
        if self.adm is not None:
            return self._advance(not self.policy.fragments)
        row = self._free_row()
        req = self._take() if row is not None else None
        if req is not None:
            self._start(req, row)
            try:
                s = e.begin(row, req.ids)
            except Exception as ex:  # noqa: BLE001
                self._end(req, "error", _err(ex))
                return []
            self.adm = req
            piece = [tuple(s)] if s is not None else []
            if s is None or not self.policy.fragments:
                piece += self._advance(not self.policy.fragments)
            return piece
        if self.policy.eager_reset and self._dirty and e.staging is None and e.pre_reset is None:
            self._dirty = False
            return [tuple(e.reset_ahead())]
        return None

    def _advance(self, whole: bool) -> list:
        """The staged request's next chunk (+ finish when it was the last one); whole = every chunk + finish."""
        e, req, piece = self.e, self.adm, []
        try:
            while True:
                if e.pending_chunks():
                    piece.append(tuple(e.prefill_slice(req.row)))
                if e.pending_chunks() == 0:
                    lg, s = e.finish(req.row)
                    piece.append(tuple(s))
                    if e.last_admit.get("post_reset") is not None:  # DEC-094 L1: device reset in the same piece as the migration
                        piece.append(tuple(e.last_admit["post_reset"].values()))
                    self.adm = None
                    self._activate(req, lg)
                    return piece
                if not whole:
                    return piece
        except Exception as ex:  # noqa: BLE001 - the admission is dropped by BatchEngineA; the row stays free
            self.adm = None
            self._end(req, "error", _err(ex))
            return piece

    def _activate(self, req: Request, lg) -> None:
        la = self.e.last_admit
        req.pool, req.region = la["pool"], la["region"]
        req.parts = {k: la[k] for k in ("reset_U22_ns", "prefill_ns", "migration_ns")} | ({"post_reset_error": la["post_reset_error"]} if "post_reset_error" in la else {})
        req.slices = la["slices"]
        req.interleaved_decode = self.n_steps - req.s0
        self.live[req.row] = req
        reason = self._pick(req, lg)
        self.events.append(("first_token", req.req_id, req.row, self.n_steps))
        if reason is not None:
            self._end(req, reason)

    # ------------------------------------------------------------------ tokens / steps
    def _pick(self, req: Request, lg) -> str | None:
        t0 = self.clock()
        tok = (req.picker or self.picker)(lg)
        t = self.clock()
        req.tokens.append(tok)
        req.t_tok.append(t)
        req.pick_ns.append(t - t0)
        if tok in req.stop:
            reason = "stop"
        elif len(req.tokens) >= req.max_tokens:
            reason = "length"
        elif self.e.rows[req.row].req.pos > MAX_POS:
            reason = "position_cap"
        else:
            reason = None
        if self.on_token is not None:
            self.on_token(req.req_id, tok, t, reason)
        return reason

    def _step(self) -> bool:
        """One batched step over the running rows (False: none running). Timeouts are checked first."""
        self._expire()
        if not self.live:
            return False
        e = self.e
        toks, act = [None] * e.slots, [False] * e.slots
        for row, req in self.live.items():
            toks[row], act[row] = req.tokens[-1], True
        piece, self._piece = self._piece, None
        t0 = self.clock()
        try:
            out = e.decode_batch(toks, act)
        except Exception as ex:  # noqa: BLE001 - one device step for every running row: all of them fail
            fr = _err(ex)
            for row in sorted(self.live):
                self._end(self.live[row], "error", fr)
            return True
        wall = self.clock() - t0
        self.n_steps += 1
        ls = e.last_step
        self.steps.append({"step": self.n_steps, "active": sum(act), "piece": None if piece is None else [[s[0], s[2]] + list(s[6:8]) for s in piece], "wall_ns": wall,
                           "positions": ls["positions"], "pools": [p["pool"] for p in ls["pools"] if p["ran"]]})
        ends = []
        for row in sorted(self.live):
            req = self.live[row]
            reason = self._pick(req, out[row])
            if reason is not None:
                ends.append((req, reason))
        for req, reason in ends:
            self._end(req, reason)
        return True

    def _end(self, req: Request, reason: str, failure: dict | None = None) -> None:
        if req.row is not None and self.live.get(req.row) is req:
            del self.live[req.row]
            self.e.release(req.row)
        req.reason, req.failure = reason, failure
        if failure is not None and self.on_token is not None:
            self.on_token(req.req_id, None, self.clock(), reason)
        self.events.append(("end", req.req_id, req.row, reason, self.n_steps))
        self.done.append(req)
        if self.on_done is not None:
            self.on_done(req)
