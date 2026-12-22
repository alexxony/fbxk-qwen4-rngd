"""fbxk cancel on top of the unchanged engine scheduler (TASK-112, DEC-099 Selected Approach 1, REQ2b A).

s2_scheduler.py is not modified: cancellable(S2mod) returns a subclass of S2mod.S2Scheduler that adds cancel(req_id). The logic is the cancel hunk of
handoff/serving/task112/DUET_RES2_fbxk_server.diff moved into a subclass:
- cancel(req_id) only adds the id to a set (called on the scheduler's own thread, from on_token / on_done drains; no engine call, no _end).
- _expire (before every piece and every step, s2_scheduler.py:127,272) first ends every marked request: queued -> removed from the queue, no device work;
  staged (self.adm) -> adm = None + engine abort, the same three steps as the timeout branch (:147-150); running -> _end releases its row. Then the
  scheduler's own _expire runs.
- _take (:107-116) skips a marked queued request (ends it 'cancelled') so it never runs reset / chunk 0, also when the mark came during _take's own
  timeout callbacks.
- _end clears the mark after the request ended (a mark put by the request's own end callbacks does not stay behind).
With no cancel call the mark set stays empty: _expire / _take / _end call the parent methods unchanged (tests/test_server_cpu.py test 2 compares the
records of both classes).
check_sha(path): the s2_scheduler.py actually imported must be the file serve_bench records in its header (serve_bench.py:233-234) for the DEC-098 engine
arm; another file -> SetupError.
"""
from __future__ import annotations

import hashlib

S2_SHA256 = "20ea8c6de9415b4060e4d2926f1bbed985e735d45c9678e26e47c9f8be36b02e"  # serving/qwen4_port/engine/s2_scheduler.py (= server frozen copy)
CANCELLED = "cancelled"


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_sha(path: str, error=RuntimeError) -> str:
    """sha256 of the imported s2_scheduler.py; raises error(...) unless it is S2_SHA256."""
    sha = file_sha256(path)
    if sha != S2_SHA256:
        raise error(f"{path}: sha256 {sha} != {S2_SHA256} (the s2_scheduler.py of the DEC-098 engine arm; fbxk subclasses it unchanged)")
    return sha


_CLASSES: dict = {}


def cancellable(S2mod):
    """The cancel subclass of S2mod.S2Scheduler (one class per scheduler module)."""
    base = S2mod.S2Scheduler
    if base in _CLASSES:
        return _CLASSES[base]

    class CancelScheduler(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self._cancel: set = set()  # req ids marked by cancel(), cleared when the request ends

        def cancel(self, req_id) -> None:
            """Mark a request (same thread as run(); like submit() no lock and no engine call). Ends at the next _expire / _take."""
            self._cancel.add(req_id)

        def _take(self):
            while True:
                req = super()._take()
                if req is None or req.req_id not in self._cancel:
                    return req
                self._end(req, CANCELLED, {"type": CANCELLED, "text": "cancelled before its prefill started"})

        def _expire(self) -> None:
            if self._cancel:
                self._drop_cancelled()
            super()._expire()

        def _drop_cancelled(self) -> None:
            marks = self._cancel
            for item in [q for q in self.queue if q[2].req_id in marks]:
                self.queue.remove(item)  # callbacks of an earlier _end only add to the queue (submit)
                self._end(item[2], CANCELLED, {"type": CANCELLED, "text": "cancelled before its prefill started"})
            if self.adm is not None and self.adm.req_id in marks:
                req, self.adm = self.adm, None
                self.e.abort()
                self._end(req, CANCELLED, {"type": CANCELLED, "text": "cancelled during its admission"})
            for row in sorted(self.live):
                req = self.live.get(row)
                if req is not None and req.req_id in marks:
                    self._end(req, CANCELLED, {"type": CANCELLED, "text": f"cancelled after {len(req.tokens)} tokens"})

        def _end(self, req, reason: str, failure: dict | None = None) -> None:
            try:
                super()._end(req, reason, failure)
            finally:
                if self._cancel:
                    self._cancel.discard(req.req_id)

    CancelScheduler.__qualname__ = CancelScheduler.__name__ = f"Cancel{base.__name__}"
    _CLASSES[base] = CancelScheduler
    return CancelScheduler
