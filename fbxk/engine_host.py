"""fbxk engine host (TASK-112): the engine and the scheduler run on ONE thread, the one that calls setup() and run() (cli.serve: the main thread, DEC-099
Selected Approach 2); HTTP threads only put jobs into a thread-safe inbox.

    host = EngineHost(build, record=f, exit_after=N, max_consec_fail=5)
    host.setup()                                                    # engine thread: build (load + warm-up) + scheduler; raises on failure
    job = host.submit(ids, max_tokens, stop_ids, picker, t_arr)     # any thread -> Job; job.events = this request's queue of Event
    host.cancel(job)                                                # any thread (client disconnect, stop string)
    rc = host.run()                                                 # engine thread until stop: 0 clean, 1 engine death / consecutive failures
    host.request_stop()                                             # any thread or a signal handler (one inbox put, no lock)

Engine thread: block on the inbox while idle; run() of the scheduler while something is queued, staged or running. While run() is active the inbox is
drained in BOTH on_token and on_done, where the drain calls nothing but Scheduler.submit and Scheduler.cancel (cancel only adds an id to a set; the next
_expire / _take ends the request, fbxk/scheduler.py). Every engine call, pick and callback stays on this one thread.
Callbacks never raise: every piece of callback work is wrapped (an exception in on_token / on_done would otherwise end a request or a whole step inside
the scheduler's try blocks, s2_scheduler.py:222,226-229, or escape run(), :289). If run() itself raises (engine thread death), every open request gets a
done event with finish_reason 'error', the state becomes 'failed' (/health 503) and run() returns 1.
Events of one request: Event("token", id) per token in order (the stop token included, as the scheduler records it), then one Event("done") with the
engine finish_reason (stop | length | position_cap | timeout | error | cancelled), usage counts and the failure text if any. A cancelled job gets no more
token events; its done event still comes.
Limits (submit, the one place for every entry point): prompt + max_tokens <= the certified length backend.limit (backends.cert_limit: 32,768 / 16,384
from a matching --cert-verdict; profile b1-98k backends.cert_limit_b1: 98,304 / 65,536; else state.CERTIFIED_MAX_TOKENS) else OverLimit; default
max_tokens = min(512, limit - prompt); at most slots + max_queue requests open (inbox + scheduler queue + staged + running) else QueueFull.
Long run: after every finished request the scheduler's record lists (steps / events / done) are emptied and backend.tick() takes the Runtime phase
records (serve_bench.py:436-442). --record: one JSONL line per finished request, written and flushed in on_done; 'startup' and 'end' lines.
--exit-after N: stop after N finished requests (rc 0). --max-consec-fail N: N requests in a row ending error / timeout -> stop admitting, rc 1.
Stop: state 'closed' (new requests refused), every open request cancelled, run() returns once the scheduler is empty.
"""
from __future__ import annotations

import itertools
import json
import queue
import sys
import threading
import time
from typing import NamedTuple

DEFAULT_MAX_TOKENS = 512
IDLE_POLL_S = 0.5  # idle inbox wait; a stop put by a signal handler is seen within this
FAILED = ("error", "timeout")  # finish reasons counted by --max-consec-fail (cancelled: client gone, not counted, not a success either)
OK = ("stop", "length", "position_cap")


class HostError(Exception):
    """Refused before anything was submitted."""


class NotReady(HostError):
    pass


class QueueFull(HostError):
    pass


class OverLimit(HostError):
    pass


class Event(NamedTuple):
    kind: str  # "token" | "done"
    token: int | None = None
    finish_reason: str | None = None  # done: the engine's reason
    usage: dict | None = None  # done: {"prompt_tokens", "completion_tokens"}
    error: str | None = None  # done: failure text (timeout / error / cancelled)


class Job:
    __slots__ = ("req_id", "request", "events", "muted", "prompt_sha")

    def __init__(self, req_id: int, request, prompt_sha: str | None):
        self.req_id, self.request, self.events, self.muted, self.prompt_sha = req_id, request, queue.SimpleQueue(), False, prompt_sha


def _stderr(msg: str) -> None:
    print(f"[fbxk] {msg}", file=sys.stderr, flush=True)


class EngineHost:
    def __init__(self, build, max_queue: int = 16, log=_stderr, record=None, exit_after: int = 0, max_consec_fail: int = 5):
        """build: () -> backend (fbxk.backends.Backend), called by setup() on the engine thread. record: an open text file for the JSONL records or None."""
        if max_queue < 0 or exit_after < 0 or max_consec_fail < 0:
            raise ValueError("max_queue, exit_after and max_consec_fail must be >= 0")
        self._build, self.max_queue, self.log = build, max_queue, log
        self._rec, self.exit_after, self.max_consec_fail = record, exit_after, max_consec_fail
        self.backend = None
        self.state, self.error = "loading", None  # loading -> ready -> closed | failed
        self.stop_reason = None
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()  # state, _open, counters (HTTP threads and the engine thread)
        self._open = 0  # submitted and not yet done
        self._ids = itertools.count(1)
        self._jobs: dict = {}  # engine thread only: req_id -> Job
        self._sch = None
        self._stopping, self._rc, self._streak = False, 0, 0  # engine thread only
        self.counters = {"submitted": 0, "finished": 0, "cancelled": 0, "rejected_full": 0, "callback_errors": 0}

    # ------------------------------------------------------------------ any thread
    @property
    def capacity(self) -> int:
        return self.backend.bea.slots + self.max_queue

    def submit(self, ids, max_tokens: int | None = None, stop=(), picker=None, t_arr: int | None = None) -> Job:
        """Queue one request (prompt token ids). t_arr = perf_counter_ns at HTTP receipt (default: now). max_tokens None = min(512, limit - prompt).
        Raises NotReady / OverLimit / QueueFull with nothing submitted."""
        t_arr = time.perf_counter_ns() if t_arr is None else int(t_arr)
        b = self.backend
        if self.state != "ready":
            raise NotReady(f"engine {self.state}")
        ids = list(ids)
        n = len(ids)
        if not ids:
            raise OverLimit("empty prompt")
        if max_tokens is None:
            max_tokens = min(DEFAULT_MAX_TOKENS, b.limit - n)
            if max_tokens < 1:
                raise OverLimit(f"prompt {n} tokens leaves no room for a token under the certified length {b.limit} (nothing is truncated)")
        elif max_tokens < 1:
            raise OverLimit("max_tokens < 1")
        if n + max_tokens > b.limit:  # backend.limit = backends.cert_limit of the startup (TASK-113 PREREG_v1 section 3)
            raise OverLimit(f"prompt {n} tokens + max_tokens {max_tokens} = {n + max_tokens} > {b.limit} (certified length; nothing is truncated)")
        sha = b.ids_sha(ids)
        with self._lock:
            if self.state != "ready":
                raise NotReady(f"engine {self.state}")
            if self._open >= self.capacity:
                self.counters["rejected_full"] += 1
                raise QueueFull(f"{self._open} requests open (rows {b.bea.slots} + queue {self.max_queue})")
            rid = next(self._ids)
            job = Job(rid, b.S2.Request(rid, ids, t_arr, max_tokens, stop, picker=picker), sha)  # Request's ValueError here, in the HTTP thread
            self._open += 1
            self.counters["submitted"] += 1
            self._inbox.put(("submit", job))  # inside the lock: a stop applied later sees every accepted job
        return job

    def cancel(self, job: Job) -> None:
        """Stop a request (idempotent; a no-op when it already ended)."""
        self._inbox.put(("cancel", job))

    def request_stop(self, reason: str = "signal") -> None:
        """Safe in a signal handler: one SimpleQueue.put (reentrant), no lock."""
        self._inbox.put(("stop", reason))

    def stats(self) -> dict:
        with self._lock:
            return {"state": self.state, "open": self._open, "capacity": self.capacity if self.backend is not None else None, **self.counters}

    # ------------------------------------------------------------------ engine thread
    def setup(self) -> None:
        """Build the engine (load + warm-up) and the scheduler on this thread. On failure: state 'failed', error set, the exception re-raised."""
        try:
            self.backend = b = self._build()
            self._sch = b.Scheduler(b.bea, b.policy, on_token=self._on_token, on_done=self._on_done, timeout_s=b.timeout_s)
            self._write({"kind": "startup", "t_ns": time.perf_counter_ns(), "time": time.time(), **b.startup})
        except BaseException as ex:
            self._fail(f"engine setup failed: {type(ex).__name__}: {ex}")
            if self.backend is not None:
                self.close_engine()
            raise
        with self._lock:
            if self.state == "loading":
                self.state = "ready"

    def close_engine(self) -> None:
        """Only when run() never runs (setup done, the port could not be opened)."""
        with self._lock:
            if self.state in ("ready", "loading"):
                self.state = "closed"
        try:
            self.backend.close()
        except Exception as ex:  # noqa: BLE001
            self.log(f"engine close: {type(ex).__name__}: {ex}")

    def run(self) -> int:
        """Serve until a stop (request_stop, --exit-after, --max-consec-fail) or engine death. Returns the exit code (0 clean, 1 failure)."""
        try:
            while not self._stopping:
                try:
                    item = self._inbox.get(timeout=IDLE_POLL_S)  # idle: blocks here
                except queue.Empty:
                    continue
                self._apply_safe(item)
                self._drain()
                self._sch.run()  # returns when the queue, the staging state and every row are empty
        except BaseException as ex:  # noqa: BLE001 - the scheduler state is unknown after this: no more requests
            self._rc = 1
            self.stop_reason = self.stop_reason or "engine_death"
            self._fail(f"engine thread stopped: {type(ex).__name__}: {ex}")
        finally:
            with self._lock:  # state is closed / failed: submit() accepts nothing after this block
                if self.state == "ready":
                    self.state = "closed"
                while True:
                    try:
                        kind, job = self._inbox.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "submit":
                        self._jobs[job.req_id] = job
            failed = self.state == "failed"
            for job in list(self._jobs.values()):  # after a failure (or submits that came with the stop): every open request gets its done event
                try:
                    self._finish(job, "error" if failed else "cancelled", (self.error or "engine stopped") if failed else "server shutting down")
                except Exception as ex:  # noqa: BLE001
                    self._cb_error("final done event", ex)
            self._write_end()
            try:
                self.backend.close()
            except Exception as ex:  # noqa: BLE001
                self.log(f"engine close: {type(ex).__name__}: {ex}")
        return self._rc

    def _fail(self, text: str) -> None:
        with self._lock:
            self.state, self.error = "failed", text
        self.log(text)

    def _cb_error(self, where: str, ex: BaseException) -> None:
        self.counters["callback_errors"] += 1  # engine thread only writes it
        try:
            self.log(f"{where}: {type(ex).__name__}: {ex}")
        except Exception:  # noqa: BLE001, S110 - logging must not raise either
            pass

    def _drain(self) -> None:
        """Take everything the HTTP threads put. Called in on_token / on_done: calls only Scheduler.submit / cancel. Never raises."""
        while True:
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                return
            self._apply_safe(item)

    def _apply_safe(self, item) -> None:
        try:
            self._apply(item)
        except Exception as ex:  # noqa: BLE001
            self._cb_error(f"inbox {item[0]}", ex)

    def _apply(self, item) -> None:
        kind, job = item
        if kind == "submit":
            self._jobs[job.req_id] = job
            try:
                self._sch.submit(job.request)
            except Exception as ex:  # noqa: BLE001 - not in the scheduler: the request ends here
                self._finish(job, "error", f"submit: {type(ex).__name__}: {ex}")
                return
            if self._stopping:
                self._cancel(job)
        elif kind == "cancel":
            if job.req_id in self._jobs:
                self._cancel(job)
        else:
            self._stop(job)

    def _stop(self, reason: str, failed: str | None = None) -> None:
        if self._stopping:
            return
        self._stopping = True
        self.stop_reason = reason
        if failed is not None:
            self._rc = 1
            self._fail(failed)
        else:
            with self._lock:
                if self.state == "ready":
                    self.state = "closed"
            self.log(f"stopping ({reason}): {len(self._jobs)} open requests cancelled")
        for j in list(self._jobs.values()):
            self._cancel(j)

    def _cancel(self, job: Job) -> None:
        if not job.muted:
            job.muted = True  # no more token events
            self.counters["cancelled"] += 1
            self._sch.cancel(job.req_id)  # a mark; the next piece / step boundary ends the request and frees its row

    def _on_token(self, rid, tok, t_ns, reason) -> None:
        try:
            job = self._jobs.get(rid)
            if job is not None and tok is not None and not job.muted:
                job.events.put(Event("token", tok))
        except Exception as ex:  # noqa: BLE001
            self._cb_error("on_token", ex)
        self._drain()

    def _on_done(self, req) -> None:
        job = self._jobs.get(req.req_id)
        if job is not None:
            try:
                self._finish(job, req.reason, None if req.failure is None else req.failure["text"])
            except Exception as ex:  # noqa: BLE001
                self._cb_error("on_done event", ex)
            try:
                self._write({"kind": "request", "req_id": req.req_id, "n_prompt": len(req.ids), "prompt_sha256": job.prompt_sha, "max_tokens": req.max_tokens,
                             "t_arr_ns": req.t_arr, "t_start_ns": req.t_start, "t_tok_ns": list(req.t_tok), "finish_reason": req.reason,
                             "failure": req.failure, "n_out": len(req.tokens), "tokens": list(req.tokens), "tokens_sha256": self.backend.ids_sha(req.tokens),
                             "row": req.row, "pool": req.pool, "interleaved_decode": req.interleaved_decode, "parts": req.parts})
            except Exception as ex:  # noqa: BLE001
                self._cb_error("record", ex)
        try:
            sch = self._sch
            del sch.steps[:], sch.events[:], sch.done[:]  # measurement records; the record line above holds what is kept
            ph = self.backend.tick()
            if ph and (ph.get("phase_errors") or ph.get("collective_mismatch")):
                self.log(f"engine phase check: {ph.get('collective_mismatch')} collective mismatches, errors {ph.get('phase_errors')}")
        except Exception as ex:  # noqa: BLE001
            self._cb_error("tick", ex)
        try:
            if req.reason in FAILED:
                self._streak += 1
            elif req.reason in OK:
                self._streak = 0
            if self.max_consec_fail and self._streak >= self.max_consec_fail:
                self._stop("consecutive_failures", f"{self._streak} requests in a row ended error / timeout (--max-consec-fail {self.max_consec_fail}); "
                                                   f"last: {req.reason} {(req.failure or {}).get('text', '')[:300]}")
            elif self.exit_after and self.counters["finished"] >= self.exit_after:
                self._stop("exit_after")
        except Exception as ex:  # noqa: BLE001
            self._cb_error("on_done stop check", ex)
        self._drain()

    def _finish(self, job: Job, reason: str, error: str | None) -> None:
        self._jobs.pop(job.req_id, None)
        with self._lock:
            self._open -= 1
            self.counters["finished"] += 1
        r = job.request
        job.events.put(Event("done", None, reason, {"prompt_tokens": len(r.ids), "completion_tokens": len(r.tokens)}, error))

    def _write(self, obj: dict) -> None:
        """One JSONL record line, flushed at once (engine thread only)."""
        if self._rec is not None:
            self._rec.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
            self._rec.flush()

    def _write_end(self) -> None:
        try:
            info = self.backend.end_info()
        except Exception as ex:  # noqa: BLE001 - after an engine death the snapshot may fail too
            info = {"end_info_error": f"{type(ex).__name__}: {ex}"}
        try:
            self._write({"kind": "end", "t_ns": time.perf_counter_ns(), "time": time.time(), "reason": self.stop_reason, "rc": self._rc, "state": self.state,
                         "error": self.error, **self.stats(), **info})
        except Exception as ex:  # noqa: BLE001
            self._cb_error("end record", ex)
