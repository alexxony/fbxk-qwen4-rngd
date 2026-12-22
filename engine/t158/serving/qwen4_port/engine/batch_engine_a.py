#!/usr/bin/env python3
# NPU B3 check (server, submitted by the conductor; NOT run by the author). D=/root/ksh/handoff/serving/task107, S=/root/ksh/handoff/serving/task106/code_v5,
# P=/root/ksh/env/conda_torch2606b0/bin/python, ENV='set -a; . $D/on14.env; set +a; export FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
#   OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4', CA=$D/code_a (code_v5 copy + batch kernels + this file), CC=/root/ksh/cache/t107/fc_bA (fc_cs copy).
# 0 code root + cache copy (no NPU):
#   /root/ksh/tools/job run -n t107_codeA --npu none --rss-cap 4G --timeout 30m --task TASK-107 -- bash -c 'set -e; D=...; S=...; test ! -e $D/code_a;
#     cp -a $S $D/code_a; cp $D/kernels/{indexer_batch,batch_units,batch_groups,migrate_batch}.py $D/code_a/kernels/; cp $D/engine/batch_engine_a.py $D/code_a/engine/;
#     for f in spec hc bf16_variants indexer ple attention sdk_units relayout; do cmp -s $D/kernels/$f.py $S/kernels/$f.py || echo BASE_DIFF $f; done;
#     test ! -e /root/ksh/cache/t107/fc_bA; mkdir -p /root/ksh/cache/t107; cp -a /root/ksh/cache/t105/fc_cs /root/ksh/cache/t107/fc_bA'
# 1 sealed B=1 teacher-forced refs (R-B3): job run -n t107_bA_ref --npu npu4,npu5 --rss-cap 24G --timeout 40m --task TASK-107 -- bash -c '<ENV>; O=$D/out/batchA_ref;
#     $P $S/engine/run_model.py --mode tf --input S0,S1,S2,S3,S4,S5,S6,S7,M0,L1,L2 --tf-tail 4 --runs 2 --code-root $S --cache-dir /root/ksh/cache/t105/fc_cs --ensure --out-dir $O/tail4;
#     $P $S/engine/run_model.py --mode tf --input L0 --prefill-len 4096 --runs 2 --code-root $S --cache-dir /root/ksh/cache/t105/fc_cs --ensure --out-dir $O/L0p4096'
# 2 B3 per B (cold compile into CC, then hot with --ensure; B in 2, 4; then 8 = B4x2 with --ensure only):
#   job run -n t107_bA_B2c --npu npu4,npu5 --rss-cap 24G --timeout 90m --task TASK-107 -- bash -c '<ENV>; $P $CA/engine/batch_engine_a.py --B 2 --code-root $CA
#     --sealed-root $S --cache-dir $CC --ref-dir $D/out/batchA_ref/tail4 --ref-dir $D/out/batchA_ref/L0p4096 --out-dir $D/out/batchA_check/B2_cold'
#   job run -n t107_bA_B2h ... same + --ensure --out-dir $D/out/batchA_check/B2_hot. rss_cap kill -> do not raise the cap: rerun with --no-merge (FAIL-045).
"""TASK-107 DEC-090 alternative A: request-state pool + staging prefill + migration over ONE loaded sealed Engine (engine.py, run_model.py, state.py untouched).

Layout (DEC-090 sections 1-3):
  staging  = the Engine's own B=1 residents (engine.py:1070-1083). Prefill runs the sealed programs on it unchanged (Engine.start_request, then the loop body
             of Engine.prefill engine.py:1383-1399 called chunk by chunk from here, staging_chunk; engine.py sha256 checked at start): no new prefill shape,
             one prefill at a time.
  pools    = per pool of B rows (B in {2, 4}; slots 8 = two B=4 pools 'B4x2', DEC-090 section 3, U13a T <= 4 bf16_variants.py:969-972), created once:
             KV k/v [B*32769,1,2,256] per attention layer (placed by the batch U8 kernel, args 6 / 7), ck [B*8193,128] / tail [B*4,128] (batch U9b args 10 / 9),
             GDN ssm [1+30B,32,128,128] f32 / conv [1+30B,3,8192] (batch U5 args 4 / 5). Row r -> pool r // 4 (B4x2) or 0, region r % B.
  admission = begin (staging U22 reset) -> prefill_slice per chunk of state.plan_chunks (DEC-092 S2-B: batched decode steps may run between slices) ->
             finish: MIG_KV + MIG_CK per attention layer, MIG_GDN once (kernels/migrate_batch.py, region b written entirely, DEC-090 section 2) and a fresh
             per-row RowState holding the request's host state (pos, ids, n-gram history, PLE conv state; DEC-090 section 5). admit = the three in a row (S1).
  decode_batch = one batched step per pool with active rows, the on14 merged decode of Engine._merged_decode (engine.py:1146-1210) at T = B:
             GDN   U2 -> U4 -> R1 -> U5 (pool slots 1 + 30b + ordinal) -> U7 conform -> [M_GDN_B = U7 U3 U2 U13a U3]
             attn  [M_ATT_A = U2 U8 U9b] -> U10b (every row, no host U21 path) -> R2 -> U11a~cs -> U12~cs conform -> [M_ATT_B~cs = U12~cs U3 U2 U13a U3]
             PLE layer 1: U14 'decode' (T=1, sealed shape) once per ACTIVE row with that row's n-gram / PLE state, host bf16 add (engine.py:1220-1230)
             logits: U15 / U16 at T = B, one D2H [B, V] f32; the caller picks per row (host argmax). Non-finite count of every row's logits per step.
Gaps of kernels/batch_units.py STILL_MISSING (:523-533) closed here (all in this file, engine.py not edited):
  - group member shapes: BGroupKern builds its members as BKern(unit, 'B{B}[~cs]') (engine GroupKern builds 'decode' members only, engine.py:807, 824);
    every resident group operand is checked once against the layout of the member argument that consumes it (batch_groups.GROUPS[...]['src']).
  - CS site keying: batch_shape() maps the on14 site of shape 'decode' (T106_CS_SITES, engine.py:71-94) to 'B{B}~cs'; the batch arm refuses anything but the
    DEC-088 on14 lever set (DEC-090 section 4), so a missing site mapping cannot silently pick the non-cs kernel.
  - _hdev memo: per pool, keyed by (positions of every row, active mask) for step operands and by (pool, layer) / (pool, region) for constants
    (engine.py:1232-1247 keys a single Call).
  - U14 per row (T=1) and per-row logits (U15 / U16 at T=B, host pick per row).
  - _check_collectives for batch phases (batch_collectives_expected) and enumerate_batch_shapes (KN-025).
Padding rows (DEC-090 section 5): an inactive row (empty or finished) gets the EOS token at its FROZEN position (0 if it never held a request; never advanced),
so query_counts = p + 1 >= 1; it writes only inside its own (dead) region; no PLE call. Positions > 32767 raise. A pool with no active row is not stepped;
decode_batch with no active row raises. Single-threaded (async H2D premise, engine.py:303-312).
Phases: the batched step and the migration run in phases named 'decode' (info batch / pool / op) so T105_PHASE_LITE skips the cache-dir walk as for B=1 decode
(engine.py:244). FakeBackend (no torch / furiosa) is the --dry-schedule device of bench/serve_bench.py --engine batchA: it records which request owns each
region and refuses a decode of a row whose region holds another request, a migration into a live row's region and a second use of the staging state.
[미확인] (no NPU run): every batch program's compile / RSS (FAIL-045: first batch compile 26.3 GB), resident weight layouts placed by the 'decode' kernels being the
layouts the B{B} kernels ask for (checked at run time: LayoutMismatch), Resident .cpu() of pool tensors for the R-B6 check.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from collections import deque
from typing import NamedTuple

MAX_POS = 32767  # DEC-090 section 5 / indexer_batch.MAX_POS: highest decode position of a region
POOL_SPLIT = {2: (2,), 4: (4,), 8: (4, 4)}  # slots -> pool sizes (8 = 'B4x2', DEC-090 section 3)
BATCH_KERNEL_FILES = ("indexer_batch", "batch_units", "batch_groups", "migrate_batch")  # must sit in <code root>/kernels next to the sealed kernels
GROUP_TAIL = {"M_GDN_B": "U7", "M_ATT_B": "U12"}  # the group's CS unit (engine.py:67 CS_GROUP_UNIT)


def ns() -> int:
    return time.perf_counter_ns()


def _sp():
    """engine/staging_split.py next to this file (DEC-094 L0 / L2 / L2b), imported only when a split or lite option is on (TASK-108 paths never load it)."""
    d = os.path.dirname(os.path.abspath(__file__))
    if d not in sys.path:
        sys.path.insert(0, d)
    import staging_split  # noqa: PLC0415

    return staging_split


class RowState:
    """Per-row host request state (DEC-090 section 5): made fresh at each admission from the staging RequestState after the prefill (engine.py:1092, 1400-1401):
    next position, token ids, n-gram history, PLE conv state (device tensor or None). `stage` = FakeBackend staging id (None on the NPU)."""

    __slots__ = ("rid", "pos", "ids", "ngram", "ple_state", "stage")

    def __init__(self, rid: int, pos: int, ids: list, ngram, ple_state, stage=None):
        self.rid, self.pos, self.ids, self.ngram, self.ple_state, self.stage = rid, pos, list(ids), ngram, ple_state, stage


class Row:
    __slots__ = ("index", "pool", "region", "req", "frozen_pos")

    def __init__(self, index: int, pool: int, region: int):
        self.index, self.pool, self.region, self.req, self.frozen_pos = index, pool, region, None, 0


class Slice(NamedTuple):
    """One admission piece (DEC-092 Selected Approach 1 / 5): kind 'reset' (begin), 'chunk' (prefill_slice, chunk = index in state.plan_chunks, P = bucket,
    p0 / n = first position / real tokens) or 'migrate' (finish). wall_ns = host perf_counter_ns around the backend calls."""
    kind: str
    chunk: int | None
    P: int | None
    wall_ns: int
    p0: int | None = None
    n: int | None = None


class SplitSlice(NamedTuple):
    """DEC-094 piece of a split admission (BatchEngineA.split): kind 'layers' (lo..hi = first / last layer id of the group, staging_split.Piece) or
    'ngram' (lo..hi = rows of the chunk's n-gram precompute); the first six fields mean what they mean in Slice."""
    kind: str
    chunk: int | None
    P: int | None
    wall_ns: int
    p0: int | None
    n: int | None
    lo: int
    hi: int


class Admission:
    """The one request on the staging state between begin and finish (or abort)."""

    __slots__ = ("row", "ids", "row_cb", "plan", "next", "lg", "st", "slices", "pieces")

    def __init__(self, row: int, ids: list, row_cb, plan: list):
        self.row, self.ids, self.row_cb, self.plan, self.next = row, ids, row_cb, plan, 0
        self.lg, self.st, self.slices = None, None, []
        self.pieces = None  # staging_split.Piece list when BatchEngineA.split is on (then `next` indexes the pieces)


# ======================================================================================================== TASK-110 stall probe (default off)
_perf_ns = time.perf_counter_ns


class _StallRegion:
    """One StallProbe region (StallProbe.region): opened by __enter__, closed by __exit__ on the thread that runs the backend call."""

    __slots__ = ("probe", "kind", "cls", "info", "t0", "deadline", "median", "due", "ident", "seq", "marks", "samples")

    def __init__(self, probe, kind: str, cls: tuple, info: dict):
        self.probe, self.kind, self.cls, self.info = probe, kind, cls, info

    def __enter__(self):
        self.probe._open(self)
        return self

    def __exit__(self, et, ev, tb):
        self.probe._close(self, et)
        return False


class _TimerFd:
    """One-shot Linux timerfd on CLOCK_MONOTONIC (the clock of perf_counter_ns), set through libc with ctypes.PyDLL: the setting thread keeps the GIL for
    the ~1 us syscall, and a thread blocked in os.read(fd) waits in the kernel without the GIL until the timer expires. Setting the timer (arm or disarm)
    drops an expiration that was not read yet. open() -> None where this is not available."""

    __slots__ = ("fd", "_set", "_val", "_ref", "_zero")

    @classmethod
    def open(cls):
        if not sys.platform.startswith("linux") or "CLOCK_MONOTONIC" not in time.get_clock_info("perf_counter").implementation:
            return None
        try:
            import ctypes  # noqa: PLC0415 - only with the probe on
            libc = ctypes.PyDLL(None, use_errno=True)
            create, settime = libc.timerfd_create, libc.timerfd_settime
        except (ImportError, OSError, AttributeError):
            return None

        class Ts(ctypes.Structure):
            _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]

        class Its(ctypes.Structure):
            _fields_ = [("it_interval", Ts), ("it_value", Ts)]

        fd = create(1, os.O_CLOEXEC)  # CLOCK_MONOTONIC, TFD_CLOEXEC (== O_CLOEXEC)
        if fd < 0:
            return None
        t = cls()
        its, zero = Its(), Its()
        t.fd, t._set, t._val, t._ref, t._zero = fd, settime, its.it_value, ctypes.byref(its), ctypes.byref(zero)  # byref keeps its / zero alive
        if t.disarm() != 0:
            os.close(fd)
            return None
        return t

    def arm(self, at_ns: int) -> int:
        """Expire once at perf_counter_ns() == at_ns (absolute, > 0; a past time expires at once)."""
        v = self._val
        v.tv_sec, v.tv_nsec = divmod(at_ns, 1_000_000_000)
        return self._set(self.fd, 1, self._ref, None)  # TFD_TIMER_ABSTIME

    def disarm(self) -> int:
        return self._set(self.fd, 0, self._zero, None)


class StallProbe:
    """In-process stall probe (TASK-110): host walls of the backend calls that define Slice / step walls, sub-step marks inside them and, while a call is
    past its deadline, samples of the calling thread's Python stack taken by one watchdog thread. Engine independent (no torch, no device call).

    JSON lines to `path` (append, line-buffered, each line flushed when written): one 'header' line at open, one 'region' line per SLOW region (at most
    max_records; later slow regions are only counted), one 'summary' line at close() (also registered with atexit; idempotent).
      region(kind, cls, **info): kind in KINDS, cls = hashable class key (chunk (ci, P), piece (kind, ci, P, lo, hi), reset / migrate (), decode (pool, B)).
        Deadline at its start t0: t0 + median(last WINDOW walls of (kind, cls)) + threshold (slow_step_ms for decode, stall_ms otherwise); while (kind, cls)
        has fewer than warm_n completed regions, t0 + first_deadline_ms[0] (non-decode) / [1] (decode). Slow = wall > deadline - t0. Regions do not nest.
      mark(label): (label, ns since t0) appended to the open region; no lock, no-op outside a region.
      Watchdog: one daemon thread, started at the first region. wake (header config "wake"):
        'timerfd' (default on Linux): a region start arms a one-shot timerfd at its deadline and a region end disarms it (two ~1 us syscalls on the region's
          thread, no notify). Until a deadline passes the watchdog blocks in os.read on the timerfd, in the kernel without the GIL, so while no region is past
          its deadline no probe thread runs Python code. On expiry it reads the open region; past the deadline it samples it (below), waiting between
          samples on a Condition with a timeout; after the region ends (or has its max_samples) it blocks on the timerfd again.
        'condition' (wake="condition", or where no timerfd: not Linux / perf_counter not CLOCK_MONOTONIC / no ctypes): the round-1 scheme. It waits on a
          Condition until the open region's deadline (no timeout when no region is open or the open region has its max_samples); a region start notifies it
          only when it waits without a timeout or until a later time than the new deadline; a region end only clears the open region (the watchdog then
          wakes at most once at the stale time and retargets: about one wakeup per region deadline).
        Past the deadline it takes one sample every sample_ms: due_ns (scheduled), at_ns (actual wake, perf_counter_ns), late_ns = at_ns - due_ns (large = the
        watchdog could not get the GIL / the host was starved), stack = innermost STACK_FRAMES frames of the region's thread, "file:line func", outermost
        first. Summary watchdog_wakeups = every return of the watchdog from a wait (timerfd read or Condition wait), close() included.
        Summary timer_errors = non-zero returns of the timerfd arm / disarm calls (a failed arm leaves that region without its deadline wakeup); counted,
        never raised into the serving call; always 0 with wake 'condition'.
      Normal regions write nothing; they update per (kind, cls) the count, the wall window and per mark label count / sum / max of the time since the
      previous mark (label '_end' = last mark to region end), the baseline the slow records are compared with.
    Host marks show when the host RETURNED from each call: device work is asynchronous, so a long gap before a mark is where the host waited (or worked),
    not necessarily where the device worked. Times are perf_counter_ns (the clock of serve_bench bench.jsonl); seq = region counter of this probe.
    Format t110_stall_probe_v2 (TASK-110 round 2) = v1 + header config "wake"; region and summary fields unchanged."""

    FORMAT = "t110_stall_probe_v2"
    KINDS = ("chunk", "piece", "reset", "migrate", "decode")
    WINDOW = 64
    STACK_FRAMES = 30
    ENV = {"T110_STALL_MS": "stall_ms", "T110_SLOW_STEP_MS": "slow_step_ms", "T110_STALL_SAMPLE_MS": "sample_ms", "T110_STALL_MAX_RECORDS": "max_records"}

    def __init__(self, path: str, stall_ms: float = 300.0, slow_step_ms: float = 50.0, sample_ms: float = 100.0, max_records: int = 500,
                 max_samples: int = 50, warm_n: int = 8, first_deadline_ms=(2000.0, 200.0), wake: str = "auto"):
        if sample_ms <= 0:
            raise ValueError(f"sample_ms {sample_ms}: must be > 0")
        if wake not in ("auto", "condition"):
            raise ValueError(f"wake {wake!r}: 'auto' (timerfd where available) or 'condition'")
        self._tfd = _TimerFd.open() if wake == "auto" else None
        self.path = path
        self.config = {"stall_ms": float(stall_ms), "slow_step_ms": float(slow_step_ms), "sample_ms": float(sample_ms), "max_records": int(max_records),
                       "max_samples": int(max_samples), "warm_n": int(warm_n), "first_deadline_ms": [float(x) for x in first_deadline_ms],
                       "window": self.WINDOW, "stack_frames": self.STACK_FRAMES, "stack_order": "outermost_first",
                       "wake": "condition" if self._tfd is None else "timerfd"}
        ms = lambda x: int(round(float(x) * 1e6))  # noqa: E731
        self._stall, self._slow_step, self._sample = ms(stall_ms), ms(slow_step_ms), ms(sample_ms)
        self._first = (ms(first_deadline_ms[0]), ms(first_deadline_ms[1]))
        self.max_records, self.max_samples, self.warm_n = int(max_records), int(max_samples), int(warm_n)
        self._cond = threading.Condition(threading.Lock())
        self._cur = None  # open region (set / cleared by the region's thread under _cond; read by the watchdog under _cond)
        self._marks, self._t0 = None, 0  # open region's mark list and t0 for mark() (region thread only, no lock)
        self._wake_at = None  # watchdog: perf ns it waits until, None = waits without a timeout
        self._thread = None
        self._closed = False
        self.seq = 0
        self.stats: dict = {}  # (kind, cls) -> [completed, slow, deque of walls, {label: [count, sum_ns, max_ns]} of normal regions]
        self.records = self.dropped = self.samples = self.wakeups = self.write_errors = self.timer_errors = 0
        self._f = open(path, "a", buffering=1, encoding="utf-8")
        self._write({"kind": "header", "format": self.FORMAT, "pid": os.getpid(), "time_ns": time.time_ns(), "perf_ns": _perf_ns(), "config": self.config})
        atexit.register(self.close)

    @classmethod
    def from_env(cls, env=None):
        """T110_STALL_PROBE = output path (unset / empty -> None: no probe); T110_STALL_MS, T110_SLOW_STEP_MS, T110_STALL_SAMPLE_MS, T110_STALL_MAX_RECORDS
        override the defaults."""
        env = os.environ if env is None else env
        path = env.get("T110_STALL_PROBE")
        if not path:
            return None
        kw = {arg: (int(env[k]) if arg == "max_records" else float(env[k])) for k, arg in cls.ENV.items() if env.get(k)}
        return cls(path, **kw)

    def region(self, kind: str, cls: tuple, **info):
        if kind not in self.KINDS:
            raise ValueError(f"stall probe region kind {kind!r}: one of {self.KINDS}")
        return contextlib.nullcontext() if self._closed else _StallRegion(self, kind, tuple(cls), info)

    def mark(self, label: str) -> None:
        m = self._marks
        if m is not None:
            m.append((label, _perf_ns() - self._t0))

    def _open(self, r: _StallRegion) -> None:
        if self._cur is not None:
            raise RuntimeError(f"stall probe: region {r.kind} {r.cls} opened inside region {self._cur.kind} {self._cur.cls} (regions do not nest)")
        st = self.stats.get((r.kind, r.cls))
        if st is None:
            st = self.stats[(r.kind, r.cls)] = [0, 0, deque(maxlen=self.WINDOW), {}]
        dec = r.kind == "decode"
        if st[0] < self.warm_n:
            r.median, span = None, self._first[dec]
        else:
            w = sorted(st[2])
            n = len(w)
            r.median = w[n // 2] if n % 2 else (w[n // 2 - 1] + w[n // 2]) // 2
            span = r.median + (self._slow_step if dec else self._stall)
        self.seq += 1
        r.seq, r.ident, r.marks, r.samples = self.seq, threading.get_ident(), [], []
        t0 = _perf_ns()
        r.t0 = t0
        r.deadline = r.due = t0 + span
        self._marks, self._t0 = r.marks, t0
        with self._cond:
            self._cur = r
            if self._thread is None:
                self._thread = threading.Thread(target=self._watch, name="t110-stall-watchdog", daemon=True)
                self._thread.start()
            elif self._tfd is None and (self._wake_at is None or r.deadline < self._wake_at):
                self._cond.notify()
            if self._tfd is not None and not self._closed and self._tfd.arm(r.deadline) != 0:
                self.timer_errors += 1

    def _close(self, r: _StallRegion, et) -> None:
        t1 = _perf_ns()
        self._marks = None
        with self._cond:
            if self._tfd is not None and not self._closed and self._tfd.disarm() != 0:
                self.timer_errors += 1
            self._cur = None
        wall = t1 - r.t0
        st = self.stats[(r.kind, r.cls)]
        st[0] += 1
        st[2].append(wall)
        if wall > r.deadline - r.t0:
            st[1] += 1
            if self.records >= self.max_records:
                self.dropped += 1
                return
            rec = {"kind": "region", "region": r.kind, "cls": list(r.cls), "info": r.info, "t0_ns": r.t0, "wall_ns": wall, "deadline_ns": r.deadline,
                   "median_ns": r.median, "marks": [list(m) for m in r.marks], "samples": r.samples, "seq": r.seq}
            if et is not None:
                rec["error"] = et.__name__
            self.records += 1
            self._write(rec)
            return
        ms, prev = st[3], 0
        for label, t in r.marks + [("_end", wall)]:
            d, prev = t - prev, t
            s = ms.get(label)
            if s is None:
                ms[label] = [1, d, d]
            else:
                s[0] += 1
                s[1] += d
                if d > s[2]:
                    s[2] = d

    def _watch(self) -> None:
        cond, tfd = self._cond, self._tfd
        with cond:
            while not self._closed:
                r, now = self._cur, _perf_ns()
                if tfd is not None and (r is None or r.due is None or now < r.deadline):  # nothing past its deadline: wait in the kernel for the timer
                    cond.release()
                    try:
                        os.read(tfd.fd, 8)
                    finally:
                        cond.acquire()
                    self.wakeups += 1
                    continue
                if r is None or r.due is None:
                    self._wake_at = None
                    cond.wait()
                    self.wakeups += 1
                    continue
                if now < r.due:
                    self._wake_at = r.due
                    cond.wait((r.due - now) / 1e9)
                    self.wakeups += 1
                    continue
                due, ident = r.due, r.ident
                nxt = due + self._sample
                if nxt <= now:  # missed sample slots are skipped (the grid stays due + k * sample_ms)
                    nxt += ((now - nxt) // self._sample + 1) * self._sample
                r.due = nxt
                self._wake_at = now  # busy: a region start needs no notify (the loop re-reads the open region)
                cond.release()
                try:
                    stack = self._stack(ident)
                finally:
                    cond.acquire()
                if self._cur is r and len(r.samples) < self.max_samples:
                    r.samples.append({"due_ns": due, "at_ns": now, "late_ns": now - due, "stack": stack})
                    self.samples += 1
                    if len(r.samples) >= self.max_samples:
                        r.due = None

    def _stack(self, ident: int) -> list:
        f = sys._current_frames().get(ident)
        if f is None:
            return []
        fs = traceback.StackSummary.extract(traceback.walk_stack(f), limit=self.STACK_FRAMES, lookup_lines=False)
        del f
        return [f"{x.filename}:{x.lineno} {x.name}" for x in reversed(fs)]

    def _write(self, obj: dict) -> None:
        try:
            self._f.write(json.dumps(obj, default=str) + "\n")
            self._f.flush()
        except (OSError, ValueError):  # a full disk / closed file must not break the serving call the probe wraps
            self.write_errors += 1

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            if self._tfd is not None and self._tfd.arm(1) != 0:  # expires at once: wakes a watchdog blocked on the timer
                self.timer_errors += 1
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._tfd is not None and (self._thread is None or not self._thread.is_alive()):
            os.close(self._tfd.fd)
        classes = []
        for (kind, cls), (n, slow, walls, ms) in self.stats.items():
            w = sorted(walls)
            classes.append({"region": kind, "cls": list(cls), "n": n, "slow": slow, "window_median_ns": w[len(w) // 2] if w else None,
                            "marks": {k: {"n": v[0], "sum_ns": v[1], "max_ns": v[2]} for k, v in ms.items()}})
        self._write({"kind": "summary", "pid": os.getpid(), "perf_ns": _perf_ns(), "regions": self.seq, "completed": sum(c["n"] for c in classes),
                     "slow": sum(c["slow"] for c in classes), "records_written": self.records, "records_dropped": self.dropped, "samples": self.samples,
                     "watchdog_wakeups": self.wakeups, "write_errors": self.write_errors, "timer_errors": self.timer_errors,
                     "classes": classes})
        self._f.close()


# ======================================================================================================== engine-independent scheduler surface
class BatchEngineA:
    """slots in {2, 4, 8}. Admission: begin(row, ids) -> prefill_slice(row) until pending_chunks() == 0 -> finish(row) -> (prefill logits, Slice); one staging
    request at a time (a second begin raises; abort() drops it). reset_ahead() = eager U22 reset of the free staging state (the next begin skips its reset).
    admit(row, ids) = the three in a row. decode_batch(tokens[slots], active[slots]) -> [logits | None per row]; release(row). last_admit / last_step hold
    the measured parts (ns, slices) and per-row non-finite counts."""

    def __init__(self, engine, slots: int, backend=None, merge: bool = True, lite_staging: bool = False, device_reset: bool = False, stall_probe=None):
        """lite_staging (DEC-094 L0, NPU backend): staging pieces record their phases without the cache-dir walk (staging_split.staging_phases).
        device_reset (DEC-094 L1, NPU backend; FakeBackend: its device_reset_ms): the staging reset runs the kernels/zero_staging.py programs instead of the
        host U22, and finish() resets the staging state right after the migration (same piece), so the next begin starts at chunk 0.
        stall_probe (TASK-110): a StallProbe around every backend call that defines a Slice / step wall, handed to the backend as backend.probe; None ->
        StallProbe.from_env() (T110_STALL_PROBE unset: no probe, no thread, no file)."""
        if slots not in POOL_SPLIT:
            raise ValueError(f"slots {slots}: batch arm supports {sorted(POOL_SPLIT)} (C=1 = sealed B=1 engine, DEC-090 section 4)")
        self.slots, self.sizes = slots, POOL_SPLIT[slots]
        self.backend = backend if backend is not None else NpuBackend(engine, self.sizes, merge, lite_staging, device_reset)
        self.rows = [Row(i, pi, b) for i, (pi, b) in enumerate((pi, b) for pi, B in enumerate(self.sizes) for b in range(B))]
        self.eos = self.backend.eos
        self.last_admit: dict | None = None
        self.last_step: dict | None = None
        self.steps = 0
        self.staging: Admission | None = None
        self.pre_reset: Slice | None = None  # reset_ahead() done and not used by a begin yet
        self._rid = 0
        self.split = False  # DEC-094 L2 / L2b: admissions in staging_split pieces (set_split); off = the TASK-108 chunk slices
        self.device_reset = bool(getattr(self.backend, "device_reset", False))
        self.probe = stall_probe if stall_probe is not None else StallProbe.from_env()
        if self.probe is not None:
            self.backend.probe = self.probe

    def _region(self, kind: str, cls: tuple, **info):
        """TASK-110: StallProbe region around a backend call (a null context with the probe off)."""
        return contextlib.nullcontext() if self.probe is None else self.probe.region(kind, cls, **info)

    def set_split(self, on: bool) -> None:
        """Split the next admissions into layer-group / n-gram pieces (staging_split.SPLIT_PLAN) instead of whole chunks; not while a request is staged."""
        if self.staging is not None:
            raise RuntimeError(f"staging busy with row {self.staging.row}: split mode changes between admissions only")
        self.split = bool(on)

    def reset_ahead(self) -> Slice:
        """Eager reset (DEC-092 Selected Approach 1): U22 on the free staging state now (engine.py:1086-1092), before any request is bound; the next begin
        starts at chunk 0. Batched steps may run in between (they touch the pools only; R-B6b checks the staging state stays unchanged on the NPU)."""
        if self.staging is not None:
            raise RuntimeError(f"staging busy with row {self.staging.row}: no reset ahead")
        if self.pre_reset is not None:
            raise RuntimeError("staging already reset ahead")
        t0 = ns()
        with self._region("reset", ()):
            self.backend.reset_staging()
        self.pre_reset = Slice("reset", None, None, ns() - t0)
        return self.pre_reset

    def begin(self, row: int, ids: list[int], row_cb=None) -> Slice | None:
        """U22 reset of the staging state for a request bound to `row` (engine.py:1086-1092) -> Slice 'reset'; after reset_ahead() no second reset -> None (no
        device work; the eager reset Slice stands first in the admission's slices). row_cb(position, logits) as Engine.prefill (last row per chunk)."""
        r = self.rows[row]
        if self.staging is not None:
            raise RuntimeError(f"staging busy with row {self.staging.row}: one admission at a time (finish() or abort() first)")
        if r.req is not None:
            raise RuntimeError(f"row {row} busy: release() first")
        if not ids:
            raise ValueError("empty prompt")
        if self.pre_reset is not None:
            s, out, self.pre_reset = self.pre_reset, None, None
        else:
            t0 = ns()
            with self._region("reset", ()):
                self.backend.reset_staging()
            s = out = Slice("reset", None, None, ns() - t0)
        self.staging = Admission(row, list(ids), row_cb, self.backend.plan(ids))
        if self.split:
            self.staging.pieces = self.backend.pieces(ids)
        self.staging.slices.append(s)
        return out

    def _staged(self, row: int) -> Admission:
        a = self.staging
        if a is None or a.row != row:
            raise RuntimeError(f"row {row}: no admission of this row on the staging state (staging row {None if a is None else a.row})")
        return a

    def pending_chunks(self) -> int | None:
        """Prefill slices left of the staged request (chunks, or pieces with split on; 0 = ready for finish), None = staging free."""
        a = self.staging
        return None if a is None else (len(a.plan) if a.pieces is None else len(a.pieces)) - a.next

    def prefill_slice(self, row: int) -> Slice:
        """The next prefill chunk of the staged request (engine.py:1385-1399 via the backend), or with split on its next piece (SplitSlice); after the last
        one the staging request state is complete (engine.py:1400-1401). A failure drops the admission (the row stays empty; the next begin resets the
        staging state)."""
        a = self._staged(row)
        if a.pieces is not None:
            return self._prefill_piece(a)
        if a.next >= len(a.plan):
            raise RuntimeError(f"row {row}: every prefill chunk done, finish() next")
        ci, ch = a.next, a.plan[a.next]
        t0 = ns()
        try:
            with self._region("chunk", (ci, ch.P), p0=ch.p0, n=ch.n):
                a.lg = self.backend.prefill_chunk(a.ids, ci, ch, a.row_cb)
                if ci == len(a.plan) - 1:
                    a.st = self.backend.prefill_end(a.ids)
        except BaseException:
            self.staging = None
            raise
        s = Slice("chunk", ci, ch.P, ns() - t0, ch.p0, ch.n)
        a.next += 1
        a.slices.append(s)
        return s

    def _prefill_piece(self, a: Admission) -> SplitSlice:
        if a.next >= len(a.pieces):
            raise RuntimeError(f"row {a.row}: every prefill piece done, finish() next")
        pc = a.pieces[a.next]
        t0 = ns()
        try:
            with self._region("piece", (pc.kind, pc.ci, pc.ch.P, pc.lo, pc.hi), p0=pc.ch.p0, n=pc.ch.n):
                lg = self.backend.prefill_piece(a.ids, pc, a.row_cb)
                if lg is not None:
                    a.lg = lg
                if a.next == len(a.pieces) - 1:
                    a.st = self.backend.prefill_end(a.ids)
        except BaseException:
            self.staging = None
            raise
        s = SplitSlice(pc.kind, pc.ci, pc.ch.P, ns() - t0, pc.ch.p0, pc.ch.n, pc.lo, pc.hi)
        a.next += 1
        a.slices.append(s)
        return s

    def finish(self, row: int, check_migration: bool = False):
        """Migration of the staged request into the row's region + activation of the row, as one call (no step can see the region migrated but the row
        inactive). Returns (logits of the last prompt position, Slice 'migrate'); last_admit gets reset / prefill / migration ns and every slice."""
        a = self._staged(row)
        left = (len(a.plan) if a.pieces is None else len(a.pieces)) - a.next
        if left > 0:
            raise RuntimeError(f"row {row}: {left} prefill {'chunks' if a.pieces is None else 'pieces'} left")
        r, st = self.rows[row], a.st
        self.staging = None
        if st["pos"] > MAX_POS:
            raise ValueError(f"prompt of {st['pos']} tokens: decode position > {MAX_POS}")
        t0 = ns()
        with self._region("migrate", ()):
            mig = self.backend.migrate(r.pool, r.region, check=check_migration)
        s = Slice("migrate", None, None, ns() - t0)
        self._rid += 1
        r.req = RowState(self._rid, st["pos"], st["ids"], st["ngram"], st["ple_state"], st.get("stage"))
        a.slices.append(s)
        self.last_admit = {"row": row, "pool": r.pool, "region": r.region, "reset_U22_ns": a.slices[0].wall_ns,
                           "prefill_ns": sum(x.wall_ns for x in a.slices if x.kind in ("chunk", "layers", "ngram")), "migration_ns": s.wall_ns, "migration_check": mig,
                           "slices": [x._asdict() for x in a.slices]}
        if self.device_reset:  # DEC-094 L1: reset attached to the migration piece; a failure leaves the staging dirty (pre_reset None: the next begin resets)
            t1 = ns()
            try:
                with self._region("reset", ()):
                    self.backend.reset_staging()
            except Exception as ex:  # noqa: BLE001 - the migrated request is complete; recorded, the next begin resets again
                self.last_admit["post_reset_error"] = f"{type(ex).__name__}: {str(ex)[:500]}"
            else:
                self.pre_reset = Slice("reset", None, None, ns() - t1)
                self.last_admit["post_reset"] = self.pre_reset._asdict()
        return a.lg, s

    def abort(self) -> None:
        """Drop the staged request (e.g. its timeout); the staging state stays dirty until the next begin resets it."""
        self.staging = None

    def admit(self, row: int, ids: list[int], row_cb=None, check_migration: bool = False):
        """S1 atomic admission: begin -> every prefill_slice -> finish (the backend call order of the pre-split admit: reset, prefill chunks, migration)."""
        self.begin(row, ids, row_cb)
        while self.pending_chunks():
            self.prefill_slice(row)
        return self.finish(row, check_migration)[0]

    def release(self, row: int) -> None:
        r = self.rows[row]
        if r.req is not None:
            r.frozen_pos = min(r.req.pos, MAX_POS)  # padding position from now on (DEC-090 section 5: fixed, never advanced); a row that decoded position MAX_POS ends at MAX_POS + 1
            self.backend.release(r.pool, r.region)
        r.req = None

    def busy(self) -> list[int]:
        return [r.index for r in self.rows if r.req is not None]

    def decode_batch(self, tokens, active) -> list:
        tokens, active = list(tokens), [bool(x) for x in active]
        if len(tokens) != self.slots or len(active) != self.slots:
            raise ValueError(f"tokens / active need {self.slots} entries, got {len(tokens)} / {len(active)}")
        if not any(active):
            raise ValueError("decode_batch: no active row (DEC-090 section 5: the batched step is not run)")
        for r, a in zip(self.rows, active):
            if a and r.req is None:
                raise RuntimeError(f"row {r.index} active without an admitted request")
        pos = [r.req.pos if a else r.frozen_pos for r, a in zip(self.rows, active)]
        bad = [(i, p) for i, p in enumerate(pos) if not 0 <= p <= MAX_POS]
        if bad:
            raise ValueError(f"decode positions outside [0, {MAX_POS}] (row, p): {bad}")
        toks = [int(t) if a else self.eos for t, a in zip(tokens, active)]
        out, nf, pools = [None] * self.slots, [None] * self.slots, []
        t0 = ns()
        for pi, B in enumerate(self.sizes):
            idx = [r.index for r in self.rows if r.pool == pi]
            act = [active[i] for i in idx]
            if not any(act):
                pools.append({"pool": pi, "B": B, "active": 0, "ran": False, "wall_ns": 0})
                continue
            p0 = ns()
            with self._region("decode", (pi, B), active=sum(act)):
                lgs, nfs = self.backend.step(pi, [toks[i] for i in idx], [pos[i] for i in idx], act, [self.rows[i].req for i in idx])
            pools.append({"pool": pi, "B": B, "active": sum(act), "ran": True, "wall_ns": ns() - p0})
            for i, lg, n in zip(idx, lgs, nfs):
                nf[i] = n
                if active[i]:
                    out[i] = lg
        for r, a, t in zip(self.rows, active, toks):
            if a:
                r.req.pos += 1
                r.req.ids.append(t)
        self.steps += 1
        self.last_step = {"step": self.steps, "positions": pos, "tokens": toks, "active": active, "nonfinite": nf, "pools": pools, "wall_ns": ns() - t0}
        return out

    def pool_bytes(self) -> dict:
        return self.backend.pool_bytes()


# ======================================================================================================== shape plan / collectives (no torch)
def batch_shape(eng, lev: dict, cs_sel: dict, unit: str, B: int) -> str:
    """Shape name of a batch unit: 'B{B}', + CS_TAG when the on14 T106_CONFORM_SKIP site of shape 'decode' covers the unit (engine.py:71-94, 329-332)."""
    s = f"B{B}"
    if lev.get("T106_CONFORM_SKIP") and unit in eng.CS_UNITS and eng.cs_hit(cs_sel, unit, "decode"):
        s += eng.CS_TAG
    return s


def group_shape(eng, lev: dict, cs_sel: dict, name: str, B: int) -> str:
    tail = GROUP_TAIL.get(name)
    return f"B{B}" + (eng.CS_TAG if tail and batch_shape(eng, lev, cs_sel, tail, B).endswith(eng.CS_TAG) else "")


GROUP_UNITS = {"M_GDN_B": ("U7", "U3", "U2", "U13a"), "M_ATT_A": ("U2", "U8", "U9b"), "M_ATT_B": ("U12", "U3", "U2", "U13a")}  # batch_groups.GROUPS calls


def enumerate_batch_shapes(eng, layers, sizes, lev: dict, merge: bool = True, device_reset: bool = False) -> list[dict]:
    """Every (unit, shape) decode_batch / admit call for these layers and pool sizes (KN-025), from the same rules as NpuBackend._layer / migrate / _logits.
    Members of a merged group are built but not called (Kern.ok stays 0), as Engine.GroupKern (engine.py:817-830)."""
    S = eng.S
    sel = eng.cs_select() if lev.get("T106_CONFORM_SKIP") else {}
    out: set = set()
    gdn = any(not S.is_attention(l) for l in layers)
    att = any(S.is_attention(l) for l in layers)
    for B in sorted(set(sizes)):
        sh = lambda u: batch_shape(eng, lev, sel, u, B)  # noqa: E731

        def grp(name):
            if merge:
                out.add((name, group_shape(eng, lev, sel, name, B)))
            else:
                out.update((u, sh(u)) for u in GROUP_UNITS[name])

        if gdn:
            out.update({("U2", sh("U2")), ("U4", sh("U4")), ("R1", sh("R1")), ("U5", sh("U5")), ("MIG_GDN", f"B{B}_r0")})
            grp("M_GDN_B")
        if att:
            grp("M_ATT_A")
            out.update({("U10b", sh("U10b")), ("R2", sh("R2")), ("U11a", sh("U11a")), ("MIG_KV", f"B{B}_r0"), ("MIG_CK", f"B{B}_r0")})
            grp("M_ATT_B")
        if S.PLE_LAYER in layers:
            out.add(("U14", "decode"))
        out.update({("U15", sh("U15")), ("U16", sh("U16"))})
    if device_reset:  # DEC-094 L1: kernels/zero_staging.py U22D, one program per shape (NpuBackend._device_reset)
        out.update({("U22D", "kv"), ("U22D", "ck"), ("U22D", "gdn_hv")})
    return [{"unit": u, "shape": s} for u, s in sorted(out)]


def batch_collectives_expected(eng, layers, lev: dict) -> int:
    """Static explicit collectives of one batched decode step (design value per call x calls, as Engine._check_collectives, engine.py:1421-1432): each batch
    kernel keeps the B=1 decode value (batch_units.COLLECTIVES): GDN layer U5 1 + U7 1 + U13a 1 (+ R1 3 with T105_RELAYOUT), attention layer U12 1 + U13a 1;
    U14 'decode' 0 per row call, U9b U10b R2 U11a U8 U15 U16 0. Migration 0. U11a B>1 implicit chip reduce is not an explicit collective (DEC-090 Rationale)."""
    S = eng.S
    exp = sum(2 if S.is_attention(l) else 3 for l in layers)
    if lev.get("T105_RELAYOUT"):
        exp += 3 * sum(not S.is_attention(l) for l in layers)
    return exp


# ======================================================================================================== staging chunk driver (DEC-092 Selected Approach 1)
# sha256 of the sealed engine.py whose Engine.prefill loop body staging_chunk follows. Source: ~/omp-records/records/decisions/DEC-088.md:23 ("engine.py
# sha256 a01e4c8d…", code commit f8cbbbc, server task106/code_v5; same prefix in records/tasks/TASK-106/verification.md:226 and TASK-107/verification.md:34).
# The records keep the 8-hex prefix only; the full value is the sha256 of serving/qwen4_port/engine/engine.py at commit f8cbbbc (file unchanged since).
SEALED_ENGINE_SHA256 = "a01e4c8d8831ea15aece5a27993c6aad51f75851579edc1ccebaa1b8a90cb6bb"


def check_sealed_engine(eng) -> str:
    """The chunk driver re-runs Engine.prefill's loop body from outside: refuse an engine module whose file is not the sealed engine.py."""
    got = _sha(eng.__file__)
    if got != SEALED_ENGINE_SHA256:
        raise RuntimeError(f"{eng.__file__}: sha256 {got} != sealed {SEALED_ENGINE_SHA256} (DEC-088): staging_chunk follows that file's Engine.prefill")
    return got


def staging_start(e) -> None:
    """engine.py:1377-1381: the prefill needs a fresh staging request (Engine.start_request) at position 0."""
    if e.req is None:
        raise RuntimeError("start_request() first")
    if e.req.pos != 0:
        raise RuntimeError("prefill continues from position 0 only (one prefill per request)")


def staging_chunk(e, eng, ids, ci: int, ch, row_cb=None, mark=None):
    """Chunk ci (ch = state.plan_chunks(len(ids))[ci], engine.py:1383) of the sealed Engine.prefill on the staging state: the loop body engine.py:1385-1399,
    same calls in the same order, all_rows=False (the only form admission uses: rows = [n - 1]). Returns the f32 logits of the chunk's last real row.
    mark (TASK-110, StallProbe.mark): called after U1 (embed + repeat), each layer_forward ('L<l>'), the U20 host copy, logits_row, row_cb and
    _check_collectives; host-side only, no engine call / argument / order changes."""
    rt, torch, fit, S = e.rt, e.torch, eng.fit, eng.S
    with rt.phase("prefill_chunk", chunk=ci, p0=ch.p0, n=ch.n, P=ch.P):  # :1385
        ids_pad = torch.tensor(list(ids[ch.p0:ch.p0 + ch.n]) + [S.EOS] * (ch.P - ch.n), dtype=torch.long)  # :1386
        emb = e.embed.rows(ids_pad)  # :1387 U1
        h = emb.repeat(1, 4).contiguous()  # :1388
        if mark is not None:
            mark("U1")
        call = eng.Call(f"P{ch.P}", ch.P, ch.p0, ch.n, True, ids_pad)  # :1389
        for l in e.layers:  # :1390-1391
            h = e.layer_forward(l, h, call)
            if mark is not None:
                mark(f"L{l}")
        hh = fit(rt.to_host(h), (ch.P, 8192))  # :1392 U20
        if mark is not None:
            mark("U20")
        r = ch.n - 1  # :1393
        lg = e.logits_row(hh[r:r + 1].contiguous())  # :1395
        if mark is not None:
            mark("logits")
        if row_cb is not None:  # :1396-1397
            row_cb(ch.p0 + r, lg)
        if mark is not None:
            mark("row_cb")
        e._check_collectives(rt.cur, True)  # :1399
        if mark is not None:
            mark("collectives")
    return lg


def staging_end(e, ids) -> dict:
    """engine.py:1400-1401, then the staging RequestState goes to the row (e.req = None: no second user)."""
    q = e.req
    q.pos = len(ids)
    q.ids = list(ids)
    e.req = None
    return {"pos": q.pos, "ids": q.ids, "ngram": q.ngram, "ple_state": q.ple_state}


# ======================================================================================================== NPU backend (sealed Engine + batch kernels)
_CLASSES: dict = {}


def _kern_classes(eng):
    """BKern / BGroupKern subclasses of the sealed engine's Kern / GroupKern (built per engine module; engine.py is not imported here)."""
    if id(eng) in _CLASSES:
        return _CLASSES[id(eng)]

    class BKern(eng.Kern):
        """Kern of a TASK-107 batch unit: same build / place / call / lever paths (engine.py:392-786), spec from the batch module, shape looked up by full name."""

        def __init__(self, rt, unit: str, shape: str, spec):
            self.rt, self.unit, self.shape = rt, unit, shape
            self.mod = self.compiled = self.layouts = None
            self.mut_idx = set()
            self.dsl_sites = None
            self.res_ok = set()
            self.fast = None
            self.fast_calls = self.direct_calls = 0
            self.direct_reason = None
            shp = {s.name: s for s in spec.shapes}
            if shape not in shp:
                raise KeyError(f"batch unit {unit} has no shape {shape!r}; shapes {sorted(shp)}")
            self.spec, self.shape_obj, self.kind = spec, shp[shape], spec.kind
            self.static_per_call, self.static_source = spec.collectives_for(shape)
            self._builder = lambda: spec.build(self.shape_obj)
            self.params = dict(self.shape_obj.params)
            self.calls = self.ok = 0
            self.first_s = None
            self.sum_s = 0.0
            self.sigs = {}
            self.build_s = None

    class BGroupKern(eng.GroupKern):
        """One single_program of batch members (engine.py:789-840 with B{B} member shapes). Resident operands are checked once against the layout of the member
        argument that consumes them (batch_groups.GROUPS[name]['src']); the engine group passes residents unchecked (engine.py:832-837)."""

        def __init__(self, rt, name: str, shape: str, members: dict, calls: tuple, fn, arg_src: tuple):
            self.rt, self.unit, self.shape, self.units, self.fn = rt, name, shape, tuple(calls), fn
            self.cs = shape.endswith(eng.CS_TAG)
            self.mod = self.compiled = self.layouts = None
            self.mut_idx = set()
            self.dsl_sites = None
            self.res_ok = set()
            self.fast = None
            self.fast_calls = self.direct_calls = 0
            self.direct_reason = None
            self.kind = "group"
            self.members, self.arg_src = members, tuple(arg_src)
            self.static_per_call = sum(members[u].static_per_call for u in self.units)
            self.static_source = "sum of " + "+".join(f"{u}:{members[u].shape}" for u in self.units)
            self.params = {}
            self.calls = self.ok = 0
            self.first_s = None
            self.sum_s = 0.0
            self.sigs = {}
            self.build_s = None

        def ensure(self) -> None:
            if self.compiled is not None:
                return
            rt = self.rt
            t0 = time.perf_counter()
            mods = {}
            for u, k in self.members.items():
                k.ensure()
                mods[u] = k.mod
            fn = self.fn
            self.mod = lambda *t: fn(mods, *t)
            self.compiled = self.mod if rt.simulate else rt.ft.compile(self.mod, single_program=True).to(rt.device)
            self.build_s = round(time.perf_counter() - t0, 3)

        def _arg(self, i: int, x):
            if isinstance(x, eng.Resident) and not self.rt.simulate and (i, x.sid) not in self.res_ok:
                u, j = self.arg_src[i]
                k = self.members[u]
                k.ensure()
                ds = k.layouts[j]
                cur = self.rt.ft.get_dram_shape(x.t, ensure=False, default_broadcast=True)
                if ds is not None and not k._same(cur, k._target(x.t, ds)):
                    raise eng.LayoutMismatch(f"group {self.unit}:{self.shape} arg {i} ({u} arg {j}) wants layout {ds}, resident {x.name!r} has {cur}")
                self.res_ok.add((i, x.sid))
            return super()._arg(i, x)

    _CLASSES[id(eng)] = (BKern, BGroupKern)
    return BKern, BGroupKern


class Pool:
    __slots__ = ("index", "B", "kv", "ck", "tail", "ssm", "conv", "residents", "memo_key", "memo")

    def __init__(self, index: int, B: int):
        self.index, self.B = index, B
        self.kv, self.ck, self.tail = {}, {}, {}
        self.ssm = self.conv = None
        self.residents: list = []
        self.memo_key, self.memo = None, {}


class NpuBackend:
    probe = None  # TASK-110 StallProbe (BatchEngineA stall_probe / T110_STALL_PROBE): marks inside prefill_chunk / step; None = no marks
    lite = False  # DEC-094 L0 (lite_staging): staging pieces under staging_split.staging_phases
    _drv = None  # staging_split.SplitDriver of the split admission in progress
    device_reset = False  # DEC-094 L1: staging reset by the kernels/zero_staging.py programs (_device_reset)

    def __init__(self, engine, sizes, merge: bool = True, lite_staging: bool = False, device_reset: bool = False):
        e = engine
        if e is None or not e.residents:
            raise RuntimeError("Engine.load() first: the staging state is the one Engine._init_state made")
        if e.inject:
            raise RuntimeError("Engine.inject is set (P4 hooks): not a serving engine")
        eng = sys.modules[type(e).__module__]
        check_sealed_engine(eng)
        rt = e.rt
        self.eng, self.e, self.rt, self.torch, self.S = eng, e, rt, rt.torch, eng.S
        self.eos, self.merge, self.sizes, self.lite = eng.S.EOS, merge, tuple(sizes), bool(lite_staging)
        off = [k for k in eng.LEVERS if not rt.lev[k]]
        if off:
            raise RuntimeError(f"batch arm runs on the DEC-088 on14 lever set only (DEC-090 section 4); off: {off}")
        if not (eng.cs_hit(rt.cs_sel, "U12", "decode") and eng.cs_hit(rt.cs_sel, "U11a", "decode")) or eng.cs_hit(rt.cs_sel, "U7", "decode"):
            raise RuntimeError(f"T106_CS_SITES must be the on14 value U12:decode,ATT:decode (batch shapes exist for U12~cs / U11a~cs / plain U7), got {rt.cs_sel}")
        kdir = os.path.join(rt.code_root, "kernels")
        missing = [f for f in BATCH_KERNEL_FILES if not os.path.isfile(os.path.join(kdir, f + ".py"))]
        if missing:
            raise RuntimeError(f"{kdir} lacks {missing}: the batch kernels must sit next to the sealed kernels of the code root (one module copy per kernel)")
        lk = sys.modules["spec"].load_kernel_module  # kernels/spec.py registered by Runtime (engine.py:206)
        self.IB, self.BU, self.BG = lk("indexer_batch", kdir), lk("batch_units", kdir), lk("batch_groups", kdir)
        self.device_reset = bool(device_reset)
        if self.device_reset:  # loaded only with the option: the TASK-108 process meets no new module / program
            if not os.path.isfile(os.path.join(kdir, "zero_staging.py")):
                raise RuntimeError(f"{kdir} lacks zero_staging.py (device_reset)")
            self.ZS = lk("zero_staging", kdir)
        dup = [n for n, m in rt.mods.items() if sys.modules.get(f"t103_kernel_{n}") is not m]
        if dup:
            raise ImportError(f"a second copy of the sealed kernel modules {dup} was loaded (batch modules from another directory)")
        self.BKern, self.BGroupKern = _kern_classes(eng)
        self._const: dict = {}
        n_att = sum(eng.S.is_attention(l) for l in e.layers)
        self.layers_attn = [l for l in e.layers if eng.S.is_attention(l)]
        self.has_gdn = n_att < len(e.layers)
        self.pools = [self._make_pool(i, B) for i, B in enumerate(self.sizes)]

    # ------------------------------------------------------------------ kernels
    def shape(self, unit: str, B: int) -> str:
        return batch_shape(self.eng, self.rt.lev, self.rt.cs_sel, unit, B)

    def _spec(self, unit: str):
        if unit in ("U9b", "U10b"):
            return self.IB.UNITS[unit]
        if unit.startswith("MIG_"):
            return self.BG.UNITS[unit]
        if unit == "U22D":
            return self.ZS.UNITS[unit]
        return self.BU.UNITS[unit]

    def kern(self, unit: str, B: int, shape: str | None = None):
        shape = shape or self.shape(unit, B)
        k = self.rt.kerns.get((unit, shape))
        if k is None:
            k = self.rt.kerns[(unit, shape)] = self.BKern(self.rt, unit, shape, self._spec(unit))
        return k

    def group(self, name: str, B: int):
        """The merged group program (T105_MERGE_* on in on14), or with merge=False the same body over separate member Kerns (FAIL-045 fallback)."""
        g = self.BG.GROUPS[name]
        members = {u: self.kern(u, B) for u in dict.fromkeys(g["calls"])}
        want = {u: self.BG._member_shape_name(u, B) for u in members}
        if any(members[u].shape != want[u] for u in members):
            raise RuntimeError(f"{name}: member shapes {[(u, k.shape) for u, k in members.items()]} differ from the G2-checked group {want}")
        fn = g["body"](B)
        if not self.merge:
            return lambda *a: fn(members, *a)
        shape = group_shape(self.eng, self.rt.lev, self.rt.cs_sel, name, B)
        k = self.rt.kerns.get((name, shape))
        if k is None:
            k = self.rt.kerns[(name, shape)] = self.BGroupKern(self.rt, name, shape, members, g["calls"], fn, g["src"])
        return k

    # ------------------------------------------------------------------ pools
    def _make_pool(self, i: int, B: int) -> Pool:
        rt, torch, S, ix = self.rt, self.torch, self.S, self.e.ix
        P = Pool(i, B)
        nb, gc = B * self.BU.REGION_SLOTS, B * (S.GCAP + 1)
        mc = self.BU.gdn_pool_size(B)
        with rt.phase("load_pool", pool=i, B=B):
            for l in self.layers_attn:
                k8, k9 = self.kern("U8", B), self.kern("U9b", B)
                P.kv[l] = (k8.resident(6, torch.zeros(nb, 1, 2, 256, dtype=torch.bfloat16), f"pool{i}.L{l}.k"),
                           k8.resident(7, torch.zeros(nb, 1, 2, 256, dtype=torch.bfloat16), f"pool{i}.L{l}.v"))
                P.tail[l] = k9.resident(9, torch.zeros(B * ix.GROUP, ix.DIX, dtype=torch.bfloat16), f"pool{i}.L{l}.tail")
                P.ck[l] = k9.resident(10, torch.zeros(gc, ix.DIX, dtype=torch.bfloat16), f"pool{i}.L{l}.ck")
            if self.has_gdn:
                k5 = self.kern("U5", B)
                P.ssm = k5.resident(4, torch.zeros(mc, 32, 128, 128, dtype=torch.float32), f"pool{i}.ssm")
                P.conv = k5.resident(5, torch.zeros(mc, 3, 8192, dtype=torch.bfloat16), f"pool{i}.conv")
        P.residents = [r for p in P.kv.values() for r in p] + list(P.tail.values()) + list(P.ck.values()) + [r for r in (P.ssm, P.conv) if r is not None]
        return P

    def pool_bytes(self) -> dict:
        g = {"kv": 0, "ck": 0, "tail": 0, "ssm": 0, "conv": 0}
        for P in self.pools:
            g["kv"] += sum(r.nbytes for p in P.kv.values() for r in p)
            g["ck"] += sum(r.nbytes for r in P.ck.values())
            g["tail"] += sum(r.nbytes for r in P.tail.values())
            g["ssm"] += P.ssm.nbytes if P.ssm is not None else 0
            g["conv"] += P.conv.nbytes if P.conv is not None else 0
        return g

    # ------------------------------------------------------------------ host operands (T105_HOSTCACHE, keyed by pool / row positions / layer / region)
    def _const_dev(self, key: tuple, k, i: int, make):
        v = self._const.get(key + (k.unit, k.shape, i))
        if v is None:
            v = self._const[key + (k.unit, k.shape, i)] = k.place_host(i, make())
        return v

    def _step_dev(self, P: Pool, k, i: int, make):
        key = (k.unit, k.shape, i)
        v = P.memo.get(key)
        if v is None:
            v = P.memo[key] = k.place_host(i, make())
        return v

    # ------------------------------------------------------------------ staging (sealed B=1 programs, chunk driver)
    _stage_req = None  # the staging RequestState of the admission in progress (identity checked between chunks)

    def _phases(self):
        return _sp().staging_phases(self.rt, True, self.S) if self.lite else contextlib.nullcontext()

    def reset_staging(self) -> None:
        with self._phases():
            if self.device_reset:
                self._device_reset()
            else:
                self.e.start_request()  # U22 on the staging residents, new staging RequestState (engine.py:1086-1092)
        self._stage_req = None
        self._drv = None

    def _device_reset(self) -> None:
        """DEC-094 L1: Engine.start_request (engine.py:1086-1092) with the 42 rt.zero H2D copies replaced by 21 calls of the zero_staging programs (kv and
        ck + tail per attention layer, one GDN pool), then the same fresh RequestState (:1092). Every resident must be covered exactly once."""
        e, rt, S = self.e, self.rt, self.S
        st = e.st
        with rt.phase("reset_state_U22", residents=len(e.residents), device=True) as ph:
            kz, kc, kg = (self.kern("U22D", 0, s) for s in ("kv", "ck", "gdn_hv"))
            done = []
            for l in self.layers_attn:
                kz(st["kv"][l][0], st["kv"][l][1])
                kc(st["ck"][l], st["tail"][l])
                done += [st["kv"][l][0], st["kv"][l][1], st["ck"][l], st["tail"][l]]
            if self.has_gdn:
                kg(st["ssm"], st["conv"])
                done += [st["ssm"], st["conv"]]
            if len(done) != len(e.residents) or {id(r) for r in done} != {id(r) for r in e.residents}:
                raise RuntimeError(f"device reset covers {len(done)} residents, the staging state has {len(e.residents)} (engine.py:1082-1083)")
            ph.info["kernel_calls"] = 2 * len(self.layers_attn) + int(self.has_gdn)
            e.req = S.RequestState(e.ngram.new_state() if e.ngram is not None else None)  # engine.py:1092

    def plan(self, ids) -> list:
        return self.S.plan_chunks(len(ids))  # engine.py:1383

    def pieces(self, ids) -> list:
        return _sp().pieces_for(len(ids), self.e.layers, self.S)

    def prefill_chunk(self, ids, ci: int, ch, row_cb=None):
        e = self.e
        if ci == 0:
            staging_start(e)
            self._stage_req = e.req
        elif self._stage_req is None or e.req is not self._stage_req:
            raise RuntimeError(f"chunk {ci}: the staging request changed since chunk 0 (another reset / prefill used the staging state)")
        with self._phases():
            return staging_chunk(e, self.eng, ids, ci, ch, row_cb, mark=self.probe.mark if self.probe is not None else None)

    def prefill_piece(self, ids, pc, row_cb=None):
        """DEC-094 split admission: piece pc (staging_split.Piece) on the staging state; logits after the last layer group of a chunk, else None."""
        e = self.e
        if pc.seq == 0:
            staging_start(e)
            self._stage_req = e.req
            self._drv = _sp().SplitDriver(e, self.eng)
        elif self._stage_req is None or e.req is not self._stage_req or self._drv is None:
            raise RuntimeError(f"piece {pc.seq}: the staging request changed since the first piece (another reset / prefill used the staging state)")
        with self._phases():
            if pc.kind == "ngram":
                self._drv.ngram(ids, pc)
                return None
            return self._drv.group(ids, pc, row_cb)

    def prefill_end(self, ids) -> dict:
        if self._stage_req is None or self.e.req is not self._stage_req:
            raise RuntimeError("prefill_end: the staging request changed since chunk 0")
        self._stage_req = self._drv = None
        return staging_end(self.e, ids)

    def release(self, pi: int, b: int) -> None:
        """Nothing on the device: the region keeps the released request's state and serves as its padding row (DEC-090 section 5)."""

    # ------------------------------------------------------------------ migration (DEC-090 section 2)
    def migrate(self, pi: int, b: int, check: bool = False):
        rt, torch, e, BG = self.rt, self.torch, self.e, self.BG
        P = self.pools[pi]
        B = P.B
        st = e.st
        with rt.phase("decode", op="migrate", batch=B, pool=pi, region=b) as ph:
            before = self._rb6_snapshot(P, b) if check else None
            kkv, kck, kg = (self.kern(u, B, f"B{B}_r0") for u in ("MIG_KV", "MIG_CK", "MIG_GDN"))
            mi = {u: BG.mig_indices(u, B, b) for u in ("MIG_KV", "MIG_CK", "MIG_GDN")}
            I32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
            firsts = []
            for l in self.layers_attn:
                dst = self._const_dev((pi, "mig", b), kkv, 4, lambda: I32(mi["MIG_KV"]["dst_index"]))
                firsts.append(kkv(st["kv"][l][0], st["kv"][l][1], P.kv[l][0], P.kv[l][1], dst))
                ckd = self._const_dev((pi, "mig", b), kck, 4, lambda: I32(mi["MIG_CK"]["ck_dst"]))
                tld = self._const_dev((pi, "mig", b), kck, 5, lambda: I32(mi["MIG_CK"]["tail_dst"]))
                firsts.append(kck(st["ck"][l], st["tail"][l], P.ck[l], P.tail[l], ckd, tld))
            if self.has_gdn:
                fr = self.fault if self.fault and self.fault["kind"] == "f" and b == self.fault["row"] else None
                if fr:  # R-B4 (f): the last GDN slot of this region is not migrated (last index entries := the previous ones)
                    s_, d_ = list(mi["MIG_GDN"]["src_index"]), list(mi["MIG_GDN"]["dst_index"])
                    s_[-1], d_[-1] = s_[-2], d_[-2]
                    src, dst = kg.place_host(4, I32(s_)), kg.place_host(5, I32(d_))
                else:
                    src = self._const_dev((pi, "mig", b), kg, 4, lambda: I32(mi["MIG_GDN"]["src_index"]))
                    dst = self._const_dev((pi, "mig", b), kg, 5, lambda: I32(mi["MIG_GDN"]["dst_index"]))
                firsts.append(kg(st["ssm"], st["conv"], P.ssm, P.conv, src, dst))
            ph.info["expected_static_collectives"] = 0
            ph.info["static_collectives_match"] = ph.explicit_collectives == 0
            if not check:
                return None
            fv = [int(rt.to_host(f).reshape(-1)[0]) for f in firsts]
            return self._rb6_verdict(P, b, before, fv)

    def _rb6_pairs(self, P: Pool, b: int, layers) -> list:
        """(name, staging Resident, pool Resident, staging rows, region rows of every region, extra pool rows outside every region) for R-B6."""
        st, BG, B = self.e.st, self.BG, P.B
        out = []
        kvr, ckr = BG.mig_regions("MIG_KV", B), BG.mig_regions("MIG_CK", B)
        for l in layers:
            out.append((f"L{l}.k", st["kv"][l][0], P.kv[l][0], kvr["mut__k_pool"][2], kvr["mut__k_pool"][3], []))
            out.append((f"L{l}.v", st["kv"][l][1], P.kv[l][1], kvr["mut__v_pool"][2], kvr["mut__v_pool"][3], []))
            out.append((f"L{l}.ck", st["ck"][l], P.ck[l], ckr["mut__ck_pool"][2], ckr["mut__ck_pool"][3], []))
            out.append((f"L{l}.tail", st["tail"][l], P.tail[l], ckr["mut__tail_pool"][2], ckr["mut__tail_pool"][3], []))
        if self.has_gdn:
            gr = BG.mig_regions("MIG_GDN", B)
            out.append(("gdn.ssm", st["ssm"], P.ssm, gr["mut__ssm_pool"][2], gr["mut__ssm_pool"][3], [(0, 1)]))
            out.append(("gdn.conv", st["conv"], P.conv, gr["mut__conv_pool"][2], gr["mut__conv_pool"][3], [(0, 1)]))
        return out

    def _rb6_snapshot(self, P: Pool, b: int) -> dict:
        snap = {}
        for name, _s, pr, _sr, regs, extra in self._rb6_pairs(P, b, self.rb6_layers):
            t = self.rt.to_host(pr.t)
            snap[name] = [self.BG.region_sha(t, lo, hi) for j, (lo, hi) in enumerate(regs) if j != b] + [self.BG.region_sha(t, lo, hi) for lo, hi in extra]
            del t
        return snap

    def _rb6_verdict(self, P: Pool, b: int, before: dict, firsts: list) -> dict:
        """R-B6 (DEC-090 section 7): region b of every tracked pool tensor byte-identical to the staging rows, every other region (and GDN slot 0) sha unchanged;
        each migration kernel's out0 = its first destination row."""
        res, ok = {}, True
        for name, sr, pr, (slo, shi), regs, extra in self._rb6_pairs(P, b, self.rb6_layers):
            t, s = self.rt.to_host(pr.t), self.rt.to_host(sr.t)
            lo, hi = regs[b]
            same = self.BG.region_sha(t, lo, hi) == self.BG.region_sha(s, slo, shi)
            after = [self.BG.region_sha(t, l2, h2) for j, (l2, h2) in enumerate(regs) if j != b] + [self.BG.region_sha(t, l2, h2) for l2, h2 in extra]
            keep = after == before[name]
            res[name] = {"region_equal_staging": same, "others_unchanged": keep}
            ok = ok and same and keep
            del t, s
        B, R, GC = P.B, self.BU.REGION_SLOTS, self.S.GCAP + 1
        want = [v for _l in self.layers_attn for v in (b * R, b * GC)] + ([1 + self.BU.GDN_LAYERS * b] if self.has_gdn else [])
        res["out0_first_dst"] = {"got": firsts, "want": want, "pass": firsts == want}
        ok = ok and firsts == want
        return {"pass": ok, "pool": P.index, "region": b, "layers": list(self.rb6_layers), "tensors": res}

    # ------------------------------------------------------------------ N3 state digests (check_s2: R-B3 staging, R-B6b, R-B4 (i)); rb6_layers subset + GDN
    def staging_sha(self) -> str:
        """sha256 over the staging rows R-B6 compares (rb6_layers k / v / ck / tail, GDN ssm / conv persistent slots), read back to the host."""
        h = hashlib.sha256()
        for name, sr, _pr, (slo, shi), _regs, _extra in self._rb6_pairs(self.pools[0], 0, self.rb6_layers):
            h.update(name.encode() + self.BG.region_sha(self.rt.to_host(sr.t), slo, shi).encode())
        return h.hexdigest()

    def staging_zero_check(self) -> dict:
        """R-B3z (DEC-094 section 5): every staging resident (engine.py:1070-1083, all 42) read back and compared BYTE-wise with an independent host
        torch.zeros of its shape / dtype (+0.0 only: a -0.0 differs in the sign bit)."""
        torch, res = self.torch, {}
        for r in self.e.residents:
            t = self.rt.to_host(r.t).contiguous()
            b = t.view(torch.uint8)
            res[r.name] = {"equal_host_zeros": bool(torch.equal(b, torch.zeros(t.shape, dtype=t.dtype).contiguous().view(torch.uint8))),
                           "nonzero_bytes": int((b != 0).sum())}
            del t, b
        bad = sorted(k for k, v in res.items() if not v["equal_host_zeros"])
        return {"pass": not bad and len(res) == len(self.e.residents), "residents": len(res), "not_zero": bad,
                "nonzero_bytes": sum(v["nonzero_bytes"] for v in res.values())}

    def pool_shas(self) -> dict:
        """Per pool and tracked tensor: sha256 of every region, then of the rows outside every region (GDN slot 0)."""
        out = {}
        for P in self.pools:
            for name, _s, pr, _sr, regs, extra in self._rb6_pairs(P, 0, self.rb6_layers):
                t = self.rt.to_host(pr.t)
                out[f"pool{P.index}.{name}"] = [self.BG.region_sha(t, lo, hi) for lo, hi in regs] + [self.BG.region_sha(t, lo, hi) for lo, hi in extra]
                del t
        return out

    def region_kv_sha_except(self, pi: int, b: int, slot: int) -> str:
        """sha256 of region b's KV rows (rb6_layers k / v) without the row of KV slot `slot` (a padding row rewrites its frozen slot pos + 1 only)."""
        h = hashlib.sha256()
        for name, _s, pr, _sr, regs, _extra in self._rb6_pairs(self.pools[pi], b, self.rb6_layers):
            if name.endswith((".k", ".v")):
                t = self.rt.to_host(pr.t)
                lo, hi = regs[b]
                h.update(self.BG.region_sha(t, lo, lo + slot).encode() + self.BG.region_sha(t, lo + slot + 1, hi).encode())
                del t
        return h.hexdigest()

    rb6_layers: tuple = (3, 39)
    fault: dict | None = None  # R-B4 injection {"kind": a..g, "row": >= 1, "layer": GDN layer for (a)}; None in every normal run

    def set_fault(self, f: dict | None) -> None:
        """R-B4: switch an injection on / off; step memos are dropped both ways so no faulted operand outlives its scenario (constants are never faulted)."""
        self.fault = f
        for P in self.pools:
            P.memo_key, P.memo = None, {}

    def _fault_hi(self, hi: dict, B: int) -> dict:
        """R-B4 (c) kv_scatter_index of one row shifted by one region (mod pool); (d) U9b group_idx / tail_idx of one row without its region base."""
        f = self.fault
        if not f or f["kind"] not in ("c", "d"):
            return hi
        hi, r = {k: v.clone() for k, v in hi.items()}, f["row"]
        if f["kind"] == "c":
            hi["kv_scatter_index"][r] = (hi["kv_scatter_index"][r] + self.BU.REGION_SLOTS) % (B * self.BU.REGION_SLOTS)
        else:
            hi["group_idx"][r] -= r * (self.S.GCAP + 1)
            g = self.IB.GROUP
            for j in range(g):
                if int(hi["tail_idx"][r * g + j]) == r * g + j:  # own tail rows (a completing group reads the shared zero group: unchanged)
                    hi["tail_idx"][r * g + j] = j
        return hi

    # ------------------------------------------------------------------ batched decode step of one pool
    def step(self, pi: int, toks, poss, active, reqs):
        rt, torch, e = self.rt, self.torch, self.e
        P = self.pools[pi]
        B = P.B
        key = (tuple(poss), tuple(active))
        if P.memo_key != key:
            P.memo_key, P.memo = key, {}
        mark = self.probe.mark if self.probe is not None else None  # TASK-110 host marks (no call changes)
        with rt.phase("decode", batch=B, pool=pi, active=sum(active), pos=list(poss)) as ph:
            h = e.embed.rows(torch.tensor(toks, dtype=torch.long)).repeat(1, 4).contiguous()  # U1, HF M:1662
            if mark is not None:
                mark("U1")
            for l in e.layers:
                if l == self.S.PLE_LAYER:
                    h = self._ple(h, B, toks, active, reqs)
                    if mark is not None:
                        mark("ple")
                h = self._layer(P, l, h, poss)
                if mark is not None:
                    mark(f"L{l}")
            lg = self._logits(B, h)
            if mark is not None:
                mark("logits")
            fg = self.fault if self.fault and self.fault["kind"] == "g" else None
            if fg:  # R-B4 (g): output logits rows row-1 <-> row
                perm = list(range(B))
                perm[fg["row"]], perm[fg["row"] - 1] = perm[fg["row"] - 1], perm[fg["row"]]
                lg = lg[perm]
            exp = batch_collectives_expected(self.eng, e.layers, rt.lev)
            ph.info["expected_static_collectives"] = exp
            ph.info["static_collectives_match"] = ph.explicit_collectives == exp
            ph.info["ple_row_calls"] = sum(bool(a) for a in active) if self.S.PLE_LAYER in e.layers else 0
        nf = [int((~torch.isfinite(lg[b])).sum()) for b in range(B)]
        if mark is not None:
            mark("nonfinite")
        return [lg[b] for b in range(B)], nf

    def _ple(self, h, B: int, toks, active, reqs):
        """engine.py:1220-1230 once per ACTIVE row at T=1 (sealed U14 'decode'); padding rows keep h (their output is discarded)."""
        rt, torch, e = self.rt, self.torch, self.e
        pl, w = e.plm, e.w[self.S.PLE_LAYER]["ple"]
        hh = self.eng.fit(rt.to_host(h), (B, 8192)).clone()
        sidx = (1 + torch.arange(pl.CONV_STATE)).to(torch.int32)
        k14 = rt.kern("U14", "decode")
        for b in range(B):
            if not active[b]:
                continue
            q = reqs[b]
            emb = e.ngram.rows(torch.tensor([int(toks[b])], dtype=torch.long), q.ngram, n_valid=1)
            state = q.ple_state if q.ple_state is not None else torch.zeros(pl.CONV_STATE, pl.HS_WIDTH, dtype=torch.bfloat16)
            out, new_state = k14(hh[b:b + 1].contiguous(), emb, state, sidx, *w)
            q.ple_state = new_state
            hh[b:b + 1] = hh[b:b + 1] + self.eng.fit(rt.to_host(out), (1, 8192))
        return hh

    def _layer(self, P: Pool, l: int, h, poss):
        eng, rt, torch, e, S, IB = self.eng, self.rt, self.torch, self.e, self.S, self.IB
        B, fit, w = P.B, eng.fit, e.w[l]
        K = lambda u: self.kern(u, B)  # noqa: E731
        if isinstance(h, torch.Tensor) and h.device.type == "cpu" and not rt.simulate:  # embed / PLE host rows, placed as engine.py:1153-1156
            k2 = K("U2")
            k2.ensure()
            h = k2._arg(0, h)
        if not S.is_attention(l):
            x, inj = K("U2")(h, *w["hc_attn"])
            mixed, z, beta, g = K("U4")(fit(x, (B, 2048)), *w["lin_in"])
            mixed, g, beta = (fit(t, s) for t, s in zip(K("R1")(fit(mixed, (B, 8192)), fit(g, (B, 32)), fit(beta, (B, 32))), ((B, 8192), (B, 32), (B, 32))))
            inj, z = fit(inj, (B, 4)), fit(z, (B, 32, 128))
            k5 = K("U5")
            rows = list(range(B))
            fa = self.fault if self.fault and self.fault["kind"] == "a" and l == self.fault["layer"] else None
            if fa:  # R-B4 (a): GDN slots of rows row-1 / row exchanged in this layer
                rows[fa["row"]], rows[fa["row"] - 1] = rows[fa["row"] - 1], rows[fa["row"]]
            slots = lambda: torch.tensor([self.BU.gdn_pool_slot(b, l, B) for b in rows], dtype=torch.int32)  # noqa: E731
            if fa:
                gi, si = k5.place_host(6, slots()), k5.place_host(7, slots())
            else:
                gi = self._const_dev((P.index, l), k5, 6, slots)
                si = self._const_dev((P.index, l), k5, 7, slots)
            core = k5(mixed, w["conv"], g, beta, P.ssm, P.conv, gi, si)
            k7 = K("U7")
            k7.ensure()
            core = k7._arg(0, fit(core, (B, 32, 128)))
            return self.group("M_GDN_B", B)(core, z, *w["lin_out"], h, inj, *w["hc_mlp"], *w["moe"])
        if "hi" not in P.memo:
            P.memo["hi"] = self._fault_hi(IB.host_indices_batch(poss), B)  # U9b / U10b / U8 index vectors with every region offset (indexer_batch.py:94-124)
        hi = P.memo["hi"]
        kc, vc = P.kv[l]
        k8, k9, k10 = K("U8"), K("U9b"), K("U10b")
        H = lambda k, i, make: self._step_dev(P, k, i, make)  # noqa: E731
        pt = lambda: torch.tensor(list(poss), dtype=torch.long)  # noqa: E731
        pos3 = H(k8, 5, lambda: pt().clamp(max=S.RE - 1).to(torch.int32).reshape(1, B).expand(3, B).contiguous())
        slots = H(k8, 8, lambda: hi["kv_scatter_index"].reshape(1, B).contiguous())
        rope_q = H(k9, 4, lambda: e._rv_at(pt()))
        rope_g = H(k9, 5, lambda: e._rv_at(torch.tensor([(p // 4) * 4 for p in poss] + [0], dtype=torch.long)))  # row B = shared zero group (any row)
        idx = [H(k9, 6, lambda: hi["slot_idx"]), H(k9, 7, lambda: hi["group_idx"]), H(k9, 8, lambda: hi["tail_idx"])]
        inj, q, gate, qi = self.group("M_ATT_A", B)(h, *w["hc_attn"], *w["full_in"], e.rope, pos3, kc, vc, slots, *w["idx"], rope_q, rope_g, *idx,
                                                    P.tail[l], P.ck[l])
        sel = k10(fit(qi, (B, 4, 128)), P.ck[l], H(k10, 2, lambda: hi["complete"]), H(k10, 3, lambda: hi["complete4"]), H(k10, 4, lambda: hi["query_counts"]),
                  H(k10, 5, lambda: hi["slot_base"]))
        mask = K("R2")(fit(sel[1], (B, S.A_PAD)))
        gidx = sel[0]
        if self.fault and self.fault["kind"] == "b":  # R-B4 (b): kv_gather_index of one row shifted by one region (mod pool size)
            r = self.fault["row"]
            gidx = fit(rt.to_host(sel[0]), (B, S.A_PAD)).clone()
            gidx[r] = (gidx[r] + self.BU.REGION_SLOTS) % (B * self.BU.REGION_SLOTS)
        ctx = K("U11a")(q, gidx, kc.t, vc.t, mask)
        k12 = K("U12")
        k12.ensure()
        gate = k12._arg(1, gate)
        return self.group("M_ATT_B", B)(fit(ctx, (B, 4096)), gate, *w["full_out"], h, inj, *w["hc_mlp"], *w["moe"])

    def _logits(self, B: int, h):
        """engine.py:1366-1371 at T = B: U15 + U16, one D2H, f32 [B, V]."""
        mixed = self.kern("U15", B)(h, *self.e.shared["mixer"])
        out = self.kern("U16", B)(self.eng.fit(mixed, (B, 2048)), self.e.shared["lm_head"])
        return self.eng.fit(self.rt.to_host(out), (B, self.e.bv.VOCAB)).float()


# ======================================================================================================== fake device (serve_bench --dry-schedule --engine batchA)
class FakeBackend:
    """Sleeps instead of kernels; tokens = the FakeEngine rule of serve_bench (prefill: f(last ids, len), decode: f(token, position)). Region owner tracking:
    migrate() writes the staging request id into region b and marks it live until release(); step() raises when an active row's region holds another
    request. Staging use: idle -> reset_staging -> clean -> chunk 0, 1, ... in plan order (filling) -> prefill_end (filled) -> migrate (spent); any other
    order (a chunk on a staging state not reset since its last request, chunks out of order, a second migration of one prefill) and a migration into a live
    region raise. Program registry (warmup_a.snapshot): the first call of each (program, shape) key appends a 'fake::<key>_<n>' op name and counts one
    trace, standing for furiosa.torch's process-order op names (_module/kernel.py:42, 318) and trace tokens (_module/_region/__init__.py:58, 485).
    stateful=True (check_s2 --dry): a content model stands in for the device state: staging = recurrent value + KV slot dict written by the chunks (slot of
    position p is p + 1); migrate copies it into region b; every batched step updates each row's recurrent value and writes its KV slot pos + 1 (active and
    padding rows); logits = f(recurrent value, KV digest) so a wrong migration / padding write / region mix-up changes the bytes. staging_sha / pool_shas /
    region_kv_sha_except mirror the NpuBackend methods. owner_checks=False lets those faults reach the logits instead of raising.
    Split admissions (DEC-094, BatchEngineA.split): pieces() = staging_split.pieces_for over layers 0..NUM_LAYERS-1; prefill_piece runs an n-gram piece
    (staging must be clean (chunk 0) / filling at that chunk's start, no content change) or a layer group (the first group of a chunk makes the chunk-0 /
    order checks of prefill_chunk, the last one its content update, trace and logits). piece_ms(piece) -> ms is the time model (s2_predict: a cost table,
    staging_split.piece_cost_ms); None = the chunk sleep spread over the layers (P * prefill_us_per_tok * layers / NUM_LAYERS), n-gram pieces 0."""

    M = (1 << 61) - 1
    probe = None  # TASK-110: set by BatchEngineA with a StallProbe (the fake device makes no marks; the regions sit in BatchEngineA)

    def __init__(self, sizes, S, decode_ms: float = 2.0, prefill_us_per_tok: float = 5.0, row_us: float = 50.0, stateful: bool = False,
                 owner_checks: bool = True, piece_ms=None, device_reset_ms: float | None = None):
        self.S, self.eos = S, S.EOS
        self.pools = [{"B": B, "owner": [None] * B, "live": [False] * B, "reg": [self._blank() for _ in range(B)], "slot0": 0} for B in sizes]
        self.decode_ms, self.prefill_us, self.row_us = decode_ms, prefill_us_per_tok, row_us
        self.stateful, self.owner_checks, self.piece_ms = stateful, owner_checks, piece_ms
        self.device_reset_ms, self.device_reset = device_reset_ms, device_reset_ms is not None  # DEC-094 L1 model: reset = device_reset_ms, programs U22D_*
        self.staging, self.fail_next, self._n = None, False, 0
        self.stage_state, self._covered = "idle", 0
        self.st = self._blank()
        self.ph: list = []
        self.ops: list = []  # op names in first-call order
        self.traces = 0
        self._seen: set = set()

    @staticmethod
    def _blank() -> dict:
        return {"rec": 0, "kv": {}, "kvh": 0}

    @classmethod
    def _mix(cls, *xs) -> int:
        h = 1469598103
        for x in xs:
            h = (h * 1099511628211 + int(x) + 7) % cls.M
        return h

    def _write(self, st: dict, slot: int, val: int) -> None:
        old = st["kv"].get(slot)
        if old is not None:
            st["kvh"] = (st["kvh"] - self._mix(slot, old)) % self.M
        st["kv"][slot] = val
        st["kvh"] = (st["kvh"] + self._mix(slot, val)) % self.M

    def _lg(self, st: dict) -> int:
        return self._mix(st["rec"], st["kvh"]) % 248000

    def staging_sha(self) -> str:
        return str(self._mix(self.st["rec"], self.st["kvh"]))

    def staging_zero_check(self) -> dict:
        """R-B3z model: the staging content (recurrent value, KV slots) is all zero iff nothing was written since the last reset."""
        dirty = bool(self.st["rec"]) or bool(self.st["kv"])
        return {"pass": not dirty, "residents": 1, "not_zero": ["staging"] if dirty else [], "nonzero_bytes": len(self.st["kv"])}

    def pool_shas(self) -> dict:
        return {f"pool{pi}": [str(self._mix(r["rec"], r["kvh"])) for r in p["reg"]] + [str(p["slot0"])] for pi, p in enumerate(self.pools)}

    def region_kv_sha_except(self, pi: int, b: int, slot: int) -> str:
        r = self.pools[pi]["reg"][b]
        h = r["kvh"]
        if slot in r["kv"]:
            h = (h - self._mix(slot, r["kv"][slot])) % self.M
        return str(h)

    def _trace(self, *key) -> None:
        if key not in self._seen:
            self._seen.add(key)
            self.ops.append(f"fake::{'_'.join(map(str, key))}_{len(self.ops)}")
            self.traces += 1

    def snapshot(self) -> dict:
        return {"op_order": list(self.ops), "op_counter": len(self.ops), "trace_tokens": self.traces, "programs": sorted("_".join(map(str, k)) for k in self._seen)}

    def reset_staging(self):
        s = self.device_reset_ms * 1e-3 if self.device_reset else 0.002  # device_reset may be switched per scenario (S2Check._mode)
        time.sleep(s)
        self.ph.append(("reset", s))
        if self.device_reset:
            for shape in ("kv", "ck", "gdn_hv"):
                self._trace("U22D", shape)
        self.staging, self.stage_state, self._covered = None, "clean", 0
        self.st = self._blank()

    def plan(self, ids) -> list:
        return self.S.plan_chunks(len(ids))

    def prefill_chunk(self, ids, ci: int, ch, row_cb=None):
        self._chunk_open(ci, ch)
        s = ch.P * self.prefill_us * 1e-6
        time.sleep(s)
        self.ph.append(("chunk", {"chunk": ci, "P": ch.P, "n": ch.n, "seconds": round(s, 4)}))
        return self._chunk_close(ids, ch, row_cb)

    def _chunk_open(self, ci: int, ch) -> None:
        if ci == 0:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("dry injected failure: failed to allocate device memory (fake)")
            if self.stage_state != "clean":
                raise RuntimeError(f"fake staging double use: chunk 0 on a staging state that is {self.stage_state} (reset_staging first)")
            self._n += 1
            self.stage_state = "filling"
        elif self.stage_state != "filling":
            raise RuntimeError(f"fake staging: chunk {ci} on a staging state that is {self.stage_state}")
        if ch.p0 != self._covered:
            raise RuntimeError(f"fake staging: chunk {ci} starts at {ch.p0}, the staged prefill covers 0..{self._covered - 1}")

    def _chunk_close(self, ids, ch, row_cb):
        self._trace(f"P{ch.P}", "c0" if ch.p0 == 0 else "cN")
        self._covered = ch.p0 + ch.n
        pre = ids[:self._covered]
        lg = (sum(pre[-8:]) * 31 + len(pre)) % 248000
        if self.stateful:
            st = self.st
            for p in range(ch.p0, ch.p0 + ch.n):
                st["rec"] = self._mix(st["rec"], ids[p], p)
                self._write(st, p + 1, self._mix(st["rec"], ids[p]))
            lg = self._lg(st)
        if row_cb is not None:
            row_cb(self._covered - 1, lg)
        return lg

    def pieces(self, ids) -> list:
        return _sp().pieces_for(len(ids), range(self.S.NUM_LAYERS), self.S)

    def prefill_piece(self, ids, pc, row_cb=None):
        ch = pc.ch
        if pc.kind == "ngram":
            want = "clean" if pc.ci == 0 else "filling"
            if self.stage_state != want or ch.p0 != self._covered:
                raise RuntimeError(f"fake staging: n-gram piece of chunk {pc.ci} on a staging state that is {self.stage_state} covering 0..{self._covered - 1}")
        elif pc.first:
            self._chunk_open(pc.ci, ch)
        elif self.stage_state != "filling":
            raise RuntimeError(f"fake staging: layer group {pc.g} of chunk {pc.ci} on a staging state that is {self.stage_state}")
        if self.piece_ms is not None:
            s = self.piece_ms(pc) * 1e-3
        else:
            s = 0.0 if pc.kind == "ngram" else ch.P * self.prefill_us * 1e-6 * (pc.hi - pc.lo + 1) / self.S.NUM_LAYERS
        time.sleep(s)
        self.ph.append(("piece", {"kind": pc.kind, "chunk": pc.ci, "P": ch.P, "lo": pc.lo, "hi": pc.hi, "seconds": round(s, 4)}))
        return self._chunk_close(ids, ch, row_cb) if pc.kind == "layers" and pc.last else None

    def prefill_end(self, ids) -> dict:
        if self.stage_state != "filling" or self._covered != len(ids):
            raise RuntimeError(f"fake prefill_end: staging {self.stage_state}, covers {self._covered} of {len(ids)} ids")
        self.stage_state, self.staging = "filled", self._n
        return {"pos": len(ids), "ids": list(ids), "ngram": None, "ple_state": None, "stage": self._n}

    def migrate(self, pi: int, b: int, check: bool = False):
        if self.stage_state != "filled":
            raise RuntimeError(f"fake migrate: staging holds no prefilled request (staging {self.stage_state})")
        p = self.pools[pi]
        if self.owner_checks and p["live"][b]:
            raise RuntimeError(f"fake migrate: pool {pi} region {b} holds live request {p['owner'][b]} (migration into a live row's region)")
        time.sleep(0.001)
        p["owner"][b], p["live"][b] = self.staging, True
        p["reg"][b] = {"rec": self.st["rec"], "kv": dict(self.st["kv"]), "kvh": self.st["kvh"]}
        self._trace("MIG", f"B{p['B']}")
        self.stage_state = "spent"
        return None

    def release(self, pi: int, b: int) -> None:
        self.pools[pi]["live"][b] = False

    def step(self, pi: int, toks, poss, active, reqs):
        own = self.pools[pi]["owner"]
        bad = [b for b, a in enumerate(active) if a and own[b] != reqs[b].stage]
        if bad and self.owner_checks:
            raise RuntimeError(f"fake pool {pi}: regions {bad} hold another request's state")
        time.sleep(self.decode_ms * 1e-3 + self.row_us * 1e-6 * sum(bool(a) for a in active))
        self._trace("STEP", f"B{self.pools[pi]['B']}")
        if not self.stateful:
            return [(t * 1103515245 + p) % 248000 for t, p in zip(toks, poss)], [0] * len(toks)
        out = []
        for b, (t, p) in enumerate(zip(toks, poss)):  # every row of the pool (padding rows write their own region too)
            r = self.pools[pi]["reg"][b]
            r["rec"] = self._mix(r["rec"], t, p)
            self._write(r, p + 1, self._mix(r["rec"], t))
            out.append(self._lg(r))
        return out, [0] * len(toks)

    def pool_bytes(self) -> dict:
        S = self.S
        n_att = sum(S.is_attention(l) for l in range(S.NUM_LAYERS))
        g = {"kv": 0, "ck": 0, "tail": 0, "ssm": 0, "conv": 0}
        for p in self.pools:
            B = p["B"]
            g["kv"] += n_att * 2 * B * S.NB * 2 * 256 * 2
            g["ck"] += n_att * B * (S.GCAP + 1) * 128 * 2
            g["tail"] += n_att * B * 4 * 128 * 2
            g["ssm"] += (1 + 30 * B) * 32 * 128 * 128 * 4
            g["conv"] += (1 + 30 * B) * 3 * 8192 * 2
        return g


# ======================================================================================================== NPU B3 check (DEC-090 section 8)
DEFAULT_SCENARIOS = {  # ';' scenarios, ',' rows; NAME[:PRE][@K]: prompt = first PRE ids (default len - steps), row released after K steps; '-' = empty row
    2: "mix=S0,L0:4096;perm=L0:4096,S0;c5a_r1=S1,L0:4096;c5a_r0=L0:4096,S0@2;pad_r0=L0:4096,-",
    4: "mix=M0,L0:4096,L1,L2;perm=L2,L1,L0:4096,M0;c5a=S0,L0:4096,L1,L2;pad=M0@2,L0:4096,L1,-",
    8: "mix=S0,S1,S2,S3,S4,S5,S6,S7;perm=S7,S6,S5,S4,S3,S2,S1,S0;c5a=M0,S1,S2,S3,S4,S5,S6,S7",
}
PRED_KEYS = ("positions", "argmax", "top_val", "top_idx", "lse", "nll")


def parse_scenarios(txt: str) -> list[tuple[str, list]]:
    out = []
    for sc in [s for s in txt.split(";") if s]:
        name, sep, rows = sc.partition("=")
        if not sep:
            raise ValueError(f"scenario {sc!r}: NAME=ROW,ROW,...")
        spec = []
        for it in rows.split(","):
            if it == "-":
                spec.append(None)
                continue
            body, _, k = it.partition("@")
            nm, _, pre = body.partition(":")
            spec.append({"name": nm, "pre": int(pre) if pre else None, "stop": int(k) if k else None, "text": it})
        out.append((name, spec))
    return out


def _sha(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _subset(torch, out: dict, keep) -> dict:
    """Rows of a Scorer.tensors() dict (run_model.py Scorer) at the positions `keep` (predicate on the position int), in position order."""
    pos = out["positions"].tolist()
    idx = torch.tensor([i for i, p in enumerate(pos) if keep(p)], dtype=torch.long)
    return {k: out[k].index_select(0, idx).contiguous() for k in PRED_KEYS}


def run_scenario(bea, torch, rm, spec: list, labels: dict, steps: int, check_rows=(), after_admit=None) -> tuple[dict, list]:
    """Admit every non-empty row (serial staging prefill + migration, DEC-090 S1), then `steps` teacher-forced batched steps: row r feeds ids[pre + t] at position
    pre + t and its logits are scored as run_model tf does (Scorer, positions = last row of each prefill chunk + decode positions). A row with stop K is released
    after K steps and runs as a padding row (EOS, frozen position) from then on."""
    for r in bea.busy():
        bea.release(r)
    sc, admits, step_log = {}, [], []
    try:
        for r, sp in enumerate(spec):
            if sp is None:
                continue
            ids, pre = labels[sp["label"]]["ids"], labels[sp["label"]]["pre"]
            s = rm.Scorer(torch, ids)
            bea.admit(r, ids[:pre], row_cb=s.add, check_migration=r in check_rows)
            admits.append({k: v for k, v in bea.last_admit.items()})
            sc[r] = (s, sp, ids, pre)
        if after_admit is not None:
            after_admit(bea)
        for t in range(steps):
            active = [r in sc and (sc[r][1]["stop"] is None or t < sc[r][1]["stop"]) for r in range(bea.slots)]
            if not any(active):
                break
            toks = [sc[r][2][sc[r][3] + t] if active[r] else None for r in range(bea.slots)]
            out = bea.decode_batch(toks, active)
            for r in range(bea.slots):
                if active[r]:
                    sc[r][0].add(sc[r][3] + t, out[r])
                    if sc[r][1]["stop"] == t + 1:
                        bea.release(r)
            ls = bea.last_step
            step_log.append({"step": t, "active": ls["active"], "positions": ls["positions"], "nonfinite": ls["nonfinite"], "pools": ls["pools"]})
    finally:
        for r in bea.busy():
            bea.release(r)
    return {r: v[0].tensors()[0] for r, v in sc.items()}, {"admits": admits, "steps": step_log}


RB4_SCENARIO = "rb4=S0,L0:4096"  # DEC-090 R-B4 on B=2: dense S row 0, sparse 2-chunk L row 1 (faults on row 1 >= 1)
RB4_ROW, RB4_GDN_LAYER = 1, 0
RB4_FAULTS = {
    "a": "GDN slots of rows 0 / 1 exchanged in GDN layer 0 (U5 gather + scatter)",
    "b": "kv_gather_index of row 1 shifted by one region (mod pool) before U11a",
    "c": "kv_scatter_index of row 1 shifted by one region (mod pool) in U8",
    "d": "U9b group_idx / tail_idx of row 1 without its region base",
    "e": "ple_state and n-gram history of rows 0 / 1 exchanged after admission",
    "f": "migration of row 1 skips the last GDN slot (last src / dst index := previous)",
    "g": "output logits rows 0 / 1 exchanged after U16",
}


def _swap_host_state(bea) -> None:
    a, b = bea.rows[RB4_ROW - 1].req, bea.rows[RB4_ROW].req
    a.ngram, b.ngram = b.ngram, a.ngram
    a.ple_state, b.ple_state = b.ple_state, a.ple_state


def run_rb4(doc, flush, bea, torch, rm, spec, labels, steps, b1, judge_row, mix, fails) -> None:
    """DEC-090 R-B4: the RB4_SCENARIO bundle clean, then once per fault (a)-(g). Per fault: which rule flags it — R-B1 (golden margin rule, accuracy-set rows),
    R-B3 (prefill positions vs the in-process B=1 run), R-B5a (byte rule: same row, same program, same request -> bytes of the clean run), R-B6 (migration
    region check, rows 0 / 1). A fault no rule flags -> 'R-B4 FAIL: rule reset needed'. An exception is recorded as such (not a rule detection)."""
    rb4 = doc["R-B4"] = {"scenario": RB4_SCENARIO.split("=", 1)[1], "row": RB4_ROW, "faults": {}, "status": "running"}

    def verdict(res, logs, clean) -> dict:
        rows = {}
        for r, out in res.items():
            label = spec[r]["label"]
            pre = labels[label]["pre"]
            keep = lambda p, _pre=pre: p < _pre  # noqa: E731
            rows[r] = {"R-B1": judge_row(label, out), "R-B3": rm.bytes_equal(_subset(torch, out, keep), _subset(torch, b1[label], keep)),
                       "R-B5a": None if clean is None else rm.bytes_equal(out, clean[r])}
        rb6 = [ad["migration_check"]["pass"] for ad in logs["admits"] if ad.get("migration_check") is not None]
        caught = []
        if any(v["R-B1"].get("judged") and not v["R-B1"].get("pass") for v in rows.values()):
            caught.append("R-B1")
        if not all(v["R-B3"] for v in rows.values()):
            caught.append("R-B3")
        if clean is not None and not all(v["R-B5a"] for v in rows.values()):
            caught.append("R-B5a")
        if not rb6 or not all(rb6):
            caught.append("R-B6")
        return {"rows": rows, "R-B6": rb6, "caught_by": caught}

    t0 = time.perf_counter()
    res, logs = run_scenario(bea, torch, rm, spec, labels, steps, (0, RB4_ROW))
    clean = {r: o for r, o in res.items()}
    rb4["clean"] = verdict(res, logs, None) | {"seconds": round(time.perf_counter() - t0, 3),
                                                "eq_first_scenario": None if mix is None else all(r in mix and rm.bytes_equal(o, mix[r][1]) for r, o in res.items())}
    flush()
    clean_ok = not rb4["clean"]["caught_by"]
    missed = []
    for kind, desc in RB4_FAULTS.items():
        t0 = time.perf_counter()
        rec = {"fault": desc}
        bea.backend.set_fault(None if kind == "e" else {"kind": kind, "row": RB4_ROW, "layer": RB4_GDN_LAYER})
        try:
            res, logs = run_scenario(bea, torch, rm, spec, labels, steps, (0, RB4_ROW), after_admit=_swap_host_state if kind == "e" else None)
            rec |= verdict(res, logs, clean)
        except Exception as ex:  # noqa: BLE001 - recorded; an exception is not a rule detection
            rec |= {"exception": f"{type(ex).__name__}: {str(ex)[:300]}", "caught_by": []}
        finally:
            bea.backend.set_fault(None)
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        if not rec["caught_by"]:
            missed.append(kind)
        rb4["faults"][kind] = rec
        flush()
    rb4["missed"] = missed
    rb4["clean_pass"] = clean_ok
    rb4["status"] = "PASS" if clean_ok and not missed else ("R-B4 FAIL: clean bundle flagged" if not clean_ok else "R-B4 FAIL: rule reset needed")
    if rb4["status"] != "PASS":
        fails.append("R-B4")
    flush()


def check_main(argv=None) -> int:
    """DEC-090 B3 (one B per job; one process: in-process B=1 teacher-forced reference per label, then every scenario, the first one twice = cold / hot).
    Judged: R-B1 per row (run_model.golden_compare p5 margin rule, margin_violations == 0; accuracy-set inputs index 0 / 1 only, DEC-090 section 7), R-B3 per row
    (prefill positions byte-identical to the in-process B=1 run and, with --ref-dir, to the sealed run_model tf files), R-B5a (same row, companions differ ->
    byte-identical), R-B6 (rows 0 and slots-1 of the first scenario: region == staging, other regions unchanged), hot == cold bytes with no cache growth and no
    new program in the hot scenario (flush 0), KN-025 enumerated == compiled, compile failures 0. Recorded: R-B5b (decode positions vs B=1), NaN/Inf per row
    and step, RSS, cache files per scenario. Job commands: comment block at the top of this file."""
    ap = argparse.ArgumentParser(description="DEC-090 alternative A B3 check (NPU)")
    ap.add_argument("--B", type=int, required=True, choices=sorted(POOL_SPLIT), help="slots: 2 / 4 (one pool) or 8 (B4x2)")
    ap.add_argument("--scenarios", default=None, help="NAME=ROW,...;... (default DEFAULT_SCENARIOS[B]); the first scenario also runs hot")
    ap.add_argument("--decode-steps", type=int, default=4)
    ap.add_argument("--rb6-layers", default="3,39", help="attention layers whose KV / ck / tail R-B6 reads back (GDN pool always)")
    ap.add_argument("--no-merge", action="store_true", help="separate member kernels instead of the group programs (FAIL-045 fallback)")
    ap.add_argument("--no-rb4", action="store_true", help="skip the R-B4 fault injections (run with --B 2 only: one S + L bundle, 7 faults)")
    ap.add_argument("--ref-dir", action="append", default=[], help="run_model --mode tf out dir (npu_meta.json records input / prefill_len / cold_file)")
    ap.add_argument("--sealed-root", default=None, help="sealed code root: every engine/ kernels/ runner/ host/ file it has must be byte-identical in --code-root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--inputs-dir", default="/root/ksh/handoff/serving/task103/inputs")
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default="/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c")
    ap.add_argument("--golden-manifest", default="/root/.cache/huggingface/ksh/t103/golden_v1/golden_manifest.json")
    ap.add_argument("--tol", default="/root/ksh/handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ensure", action="store_true")
    ap.add_argument("--failure-dir", default="/root/ksh/handoff/serving/task107/out/compile_failures/batchA_check")
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        print("SETUP ERROR: FURIOSA_TORCH_PROFILE must be 'warn' before the furiosa import (KN-013)", file=sys.stderr)
        return 2
    sys.path.insert(0, os.path.join(a.code_root, "engine"))
    import run_model as rm  # noqa: E402 - engine code of --code-root

    eng = rm.eng
    try:
        scen = parse_scenarios(a.scenarios or DEFAULT_SCENARIOS[a.B])
        labels = {}
        for _n, spec in scen:
            if len(spec) != a.B:
                raise rm.SetupError(f"scenario {_n}: {len(spec)} rows != slots {a.B}")
            for sp in spec:
                if sp is None:
                    continue
                ids = rm.load_ids(a.inputs_dir, sp["name"])
                pre = sp["pre"] if sp["pre"] is not None else len(ids) - a.decode_steps
                if not 1 <= pre or pre + a.decode_steps > len(ids):
                    raise rm.SetupError(f"{sp['text']}: prefill {pre} + {a.decode_steps} teacher-forced steps outside the {len(ids)} ids")
                rm.check_limit(pre + a.decode_steps)
                sp["label"] = f"{sp['name']}_p{pre}"
                labels[sp["label"]] = {"name": sp["name"], "ids": ids, "pre": pre, "accuracy_set": sp["name"][1:] in ("0", "1")}
        a.rb6 = tuple(int(x) for x in a.rb6_layers.split(",") if x)
        rb4_spec = None
        if a.B == 2 and not a.no_rb4:
            rb4_spec = parse_scenarios(RB4_SCENARIO)[0][1]
            for sp in rb4_spec:
                ids = rm.load_ids(a.inputs_dir, sp["name"])
                pre = sp["pre"] if sp["pre"] is not None else len(ids) - a.decode_steps
                rm.check_limit(pre + a.decode_steps)
                sp["label"] = f"{sp['name']}_p{pre}"
                labels.setdefault(sp["label"], {"name": sp["name"], "ids": ids, "pre": pre, "accuracy_set": sp["name"][1:] in ("0", "1")})
        if not a.rb6 or not all(eng.S.is_attention(l) and l < eng.S.NUM_LAYERS for l in a.rb6):
            raise ValueError(f"--rb6-layers {a.rb6_layers}: attention layers ((l + 1) % 4 == 0) only")
    except (rm.SetupError, ValueError) as ex:
        print(f"SETUP ERROR: {ex}", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    meta = os.path.join(a.out_dir, "check.json")
    if os.path.exists(meta):
        print(f"SETUP ERROR: {meta} exists", file=sys.stderr)
        return 2
    files = {}
    for sub in ("engine", "kernels", "runner", "host"):
        d = os.path.join(a.code_root, sub)
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.endswith(".py"):
                files[f"{sub}/{fn}"] = _sha(os.path.join(d, fn))
    sealed = None
    if a.sealed_root:
        sf = {f"{sub}/{fn}": _sha(os.path.join(a.sealed_root, sub, fn)) for sub in ("engine", "kernels", "runner", "host")
              if os.path.isdir(os.path.join(a.sealed_root, sub)) for fn in sorted(os.listdir(os.path.join(a.sealed_root, sub))) if fn.endswith(".py")}
        diff = sorted(k for k, v in sf.items() if files.get(k) != v)
        sealed = {"root": a.sealed_root, "files": len(sf), "differ": diff, "pass": not diff}
    doc = {"format": "qwen4_batchA_check_v1", "utc": rm.utc(), "argv": sys.argv, "slots": a.B, "pools": list(POOL_SPLIT[a.B]), "merge": not a.no_merge,
           "decode_steps": a.decode_steps, "scenarios": [{"name": n, "rows": [None if s is None else s["text"] for s in spec]} for n, spec in scen],
           "labels": {k: {"name": v["name"], "pre": v["pre"], "accuracy_set": v["accuracy_set"]} for k, v in labels.items()},
           "levers": {k: os.environ[k] for k in sorted(os.environ) if k.startswith(("T105_", "T106_"))}, "code_files": files, "sealed_identity": sealed,
           "rules": {"R-B1": "golden_compare margin_violations == 0 (accuracy-set rows)", "R-B3": "prefill positions byte-identical to B=1 (in-process; sealed ref files)",
                     "R-B5a": "same row, companions differ -> byte-identical", "R-B6": "region == staging, other regions unchanged",
                     "hot": "hot == cold bytes, cache files unchanged, no program first called in hot", "KN-025": "enumerated == compiled"},
           "b1": {}, "runs": [], "status": "running"}

    def flush():
        tmp = meta + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, default=str)
        os.replace(tmp, meta)

    flush()
    rt = eng.Runtime(False, code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir, threads=a.threads,
                     log_path=os.path.join(a.out_dir, "run_log.jsonl"))
    torch, ru, rc = rt.torch, rt.ru, 0
    e = eng.Engine(rt, list(range(eng.S.NUM_LAYERS)), a.sdk_layout, a.snapshot)
    fails: list[str] = []

    def cache_n() -> int:
        return ru.count_files(a.cache_dir)

    def called() -> set:
        return {key for key, k in rt.kerns.items() if k.ok > 0}

    try:
        tol, _tsha = ru.load_tol(a.tol, ru.TOL_SHA256_EXPECTED)
        if sealed is not None and not sealed["pass"]:
            fails.append("sealed_identity")
        e.load()
        bea = BatchEngineA(e, a.B, merge=not a.no_merge)
        bea.backend.rb6_layers = a.rb6
        doc["pool_bytes"] = bea.pool_bytes()
        doc["rss_after_pools_gib"] = rt.rss_gib()
        sizes = POOL_SPLIT[a.B]
        plens = sorted({v["pre"] for v in labels.values()})
        b1_dec = sorted({p for v in labels.values() for p in range(v["pre"], v["pre"] + a.decode_steps)})
        enum = {(d["unit"], d["shape"]) for d in eng.enumerate_shapes(e.layers, plens, b1_dec, lev=rt.lev)}
        enum |= {(d["unit"], d["shape"]) for d in enumerate_batch_shapes(eng, e.layers, sizes, rt.lev, merge=not a.no_merge)}
        kn_tab = {(c["unit"], c["shape"]) for B in set(sizes) for c in bea.backend.BU.batch_decode_calls(B)}
        mine = {(d["unit"], d["shape"]) for d in enumerate_batch_shapes(eng, e.layers, sizes, rt.lev, merge=True) if not d["unit"].startswith("MIG_")}
        doc["kn025_table_equal"] = {"pass": kn_tab == mine, "only_batch_units_table": sorted(kn_tab - mine), "only_here": sorted(mine - kn_tab)}
        flush()

        def judge_row(label: str, out: dict) -> dict:
            v = labels[label]
            if not v["accuracy_set"]:
                return {"judged": False, "reason": "not an accuracy-set input (DEC-090 section 7)"}
            try:
                g = rm.golden_compare(rt, a, tol, v["name"], out, v["pre"])
            except Exception as ex:  # noqa: BLE001 - recorded, judged as fail
                return {"judged": True, "pass": False, "error": f"{type(ex).__name__}: {str(ex)[:300]}"}
            return {"judged": True, "pass": g["margin_violations"] == 0, **{k: g[k] for k in ("positions", "argmax_mismatches", "margin_violations",
                                                                                                "decode_margin_violations", "delta_nll_mean", "kl_top64_lower_bound_mean")}}

        # in-process B=1 teacher-forced reference (sealed Engine.prefill / decode on the staging state)
        b1 = {}
        c0 = cache_n()
        for label, v in labels.items():
            s = rm.Scorer(torch, v["ids"])
            e.start_request()
            e.prefill(v["ids"][:v["pre"]], row_cb=s.add)
            for t in range(v["pre"], v["pre"] + a.decode_steps):
                s.add(t, e.decode(v["ids"][t], t))
            b1[label] = s.tensors()[0]
            torch.save(b1[label], os.path.join(a.out_dir, f"b1_{label}.pt"))
            doc["b1"][label] = {"R-B1": judge_row(label, b1[label])}
            flush()
        e.req = None
        doc["b1_cache_files_delta"] = cache_n() - c0
        refs = {}
        for d in a.ref_dir:
            with open(os.path.join(d, "npu_meta.json"), encoding="utf-8") as f:
                for r in json.load(f)["records"]:
                    if r.get("type") == "p5_teacher_forced":
                        refs[(r["input"], r["prefill_len"])] = {t: os.path.join(d, r[f"{t}_file"]) for t in ("cold", "hot")}
        doc["sealed_refs"] = {f"{k[0]}_p{k[1]}": v for k, v in refs.items()}
        flush()
        plan = [scen[0]] + [(scen[0][0] + "_hot", scen[0][1])] + scen[1:]
        outs: dict = {}
        for si, (name, spec) in enumerate(plan):
            c0, k0, t0 = cache_n(), called(), time.perf_counter()
            check_rows = (0, a.B - 1) if si == 0 else ()
            res, logs = run_scenario(bea, torch, rm, spec, labels, a.decode_steps, check_rows)
            run = {"scenario": name, "rows": [None if s is None else s["text"] for s in spec], "seconds": round(time.perf_counter() - t0, 3),
                   "cache_files_delta": cache_n() - c0, "new_programs": sorted(f"{u}:{s}" for u, s in called() - k0), "rss_hwm_gib": rt.rss_gib(),
                   "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "admits": logs["admits"], "steps": logs["steps"], "rows_result": {}}
            outs[name] = {}
            for r, out in res.items():
                sp = spec[r]
                label = sp["label"]
                v = labels[label]
                outs[name][r] = (sp["text"], out)
                torch.save(out, os.path.join(a.out_dir, f"{name}_r{r}_{label}.pt"))
                pre_pos = lambda p, _v=v: p < _v["pre"]  # noqa: E731
                rr = {"label": label, "R-B1": judge_row(label, out),
                      "R-B3_b1": rm.bytes_equal(_subset(torch, out, pre_pos), _subset(torch, b1[label], pre_pos)),
                      "R-B5b_decode_eq_b1": rm.bytes_equal(_subset(torch, out, lambda p, _v=v: p >= _v["pre"]),
                                                           _subset(torch, b1[label], lambda p, _v=v, _o=out: p >= _v["pre"] and p in _o["positions"].tolist()))}
                ref = refs.get((v["name"], v["pre"]))
                if ref is not None:
                    rr["R-B3_sealed"] = {t: rm.bytes_equal(_subset(torch, out, pre_pos), _subset(torch, torch.load(p), pre_pos)) for t, p in ref.items()}
                run["rows_result"][r] = rr
                if rr["R-B1"].get("judged") and not rr["R-B1"].get("pass"):
                    fails.append(f"R-B1:{name}:r{r}")
                if not rr["R-B3_b1"] or ("R-B3_sealed" in rr and not all(rr["R-B3_sealed"].values())):
                    fails.append(f"R-B3:{name}:r{r}")
            for ad in logs["admits"]:
                if ad.get("migration_check") is not None and not ad["migration_check"]["pass"]:
                    fails.append(f"R-B6:{name}:r{ad['row']}")
            if si == 0 and len(logs["admits"]) and not any(ad.get("migration_check") for ad in logs["admits"]):
                fails.append("R-B6:not_run")
            if si == 1:
                cold = outs[plan[0][0]]
                same = all(r in cold and rm.bytes_equal(o, cold[r][1]) for r, (_t, o) in outs[name].items())
                run["hot"] = {"bytes_equal_cold": same, "flush_0": run["cache_files_delta"] == 0 and not run["new_programs"]}
                if not (same and run["hot"]["flush_0"]):
                    fails.append("hot")
            doc["runs"].append(run)
            flush()
            print(json.dumps({"scenario": name, "seconds": run["seconds"], "fails": fails[-5:]}), flush=True)
        # R-B5a: two scenarios (hot excluded), same row, same request spec, some companion differs
        pairs = []
        names = [n for n, _s in scen]
        for i, n1 in enumerate(names):
            for n2 in names[i + 1:]:
                for r, (t1, o1) in outs[n1].items():
                    if r in outs[n2] and outs[n2][r][0] == t1:
                        comp1 = {q: x[0] for q, x in outs[n1].items() if q != r}
                        comp2 = {q: x[0] for q, x in outs[n2].items() if q != r}
                        if comp1 != comp2:
                            pairs.append({"a": n1, "b": n2, "row": r, "row_spec": t1, "pass": rm.bytes_equal(o1, outs[n2][r][1])})
        doc["R-B5a"] = {"pairs": pairs, "pass": bool(pairs) and all(p["pass"] for p in pairs)}
        if not doc["R-B5a"]["pass"]:
            fails.append("R-B5a")
        if rb4_spec is not None:
            run_rb4(doc, flush, bea, torch, rm, rb4_spec, labels, a.decode_steps, b1, judge_row, outs.get(scen[0][0]), fails)
        comp = called()
        doc["KN-025"] = {"enumerated": len(enum), "compiled": len(comp), "missing": sorted(f"{u}:{s}" for u, s in enum - comp),
                         "extra": sorted(f"{u}:{s}" for u, s in comp - enum)}
        doc["KN-025"]["pass"] = not doc["KN-025"]["missing"] and not doc["KN-025"]["extra"]
        if not doc["KN-025"]["pass"]:
            fails.append("KN-025")
        if not doc["kn025_table_equal"]["pass"]:
            fails.append("kn025_table")
        doc["collective_mismatch_phases"] = sum(1 for p in rt.phases if "batch" in p and p.get("static_collectives_match") is False)  # batch phases only
        if doc["collective_mismatch_phases"]:
            fails.append("collectives")
    except BaseException as ex:  # noqa: BLE001 - recorded, rc 1
        fails.append("error")
        doc["error"] = f"{type(ex).__name__}: {str(ex)[:2000]}"
        doc["traceback"] = traceback.format_exc()[-6000:]
        print(doc["error"], file=sys.stderr, flush=True)
    finally:
        doc["compile_fail"] = len(rt.new_failure_entries()) + rt.exceptions
        if doc["compile_fail"]:
            fails.append("compile_fail")
        doc["rss_peak_gib"] = rt.rss_gib()
        doc["report"] = rt.report()
        doc["fails"] = fails
        doc["status"] = "PASS" if not fails else "FAIL"
        doc["end_utc"] = rm.utc()
        flush()
        e.close()
        rt.close()
    rc = 0 if not fails else 1
    return rc


# ======================================================================================================== N3 S2 check (DEC-092 section 4, PREREG v1 section 1)
# Job commands: handoff/serving/task108/run_b3s2.sh (one B per job). Dry: python3 batch_engine_a.py --s2 --dry --B 2 --tag d2 --out-dir /tmp/b3s2 (FakeBackend
# stateful content model, owner checks off so injected faults reach the logits; no torch needed except for the sampling dump).
S2_CLASSES = (1024, 4352, 3072)  # state.plan_chunks: P1024 chunk 0 | P2048 dense + P2048 sparse + P256 tail | P2048 dense + P1024 tail
S2_FAULTS = {"h": "one padding step of the target row between its migration and its activation (inside finish)",
             "i": "the released target row's padding position advances by one per batched step",
             "j": "the target's migration writes the companion's live region (row.region of the target := the companion's)"}
S2_RULES = {
    "R-B3": "chunk driver prefill (k in {0, 1} batched steps of a live companion between slices) vs the sealed Engine.prefill: token-1 logits bytes equal "
            "and staging state sha equal, chunk plan classes 1024 / 4352 / 3072 (dry: the backend's own chunk loop is the reference)",
    "R-B5b": "the same request alone in every row of this layout: prefill + T teacher-forced decode logits bytes equal across rows, dense (1K) and sparse (4352)",
    "R-B6b": "around every staging piece (reset / chunk) of the 4352 k=1 run: every pool region and GDN slot 0 sha unchanged; around every batched step: "
             "staging sha unchanged",
    "R-B4": "faults (h) (i) (j) on a target row next to a live companion; caught by R-B5a (target / companion logits bytes vs the clean run) or R-B6p "
            "(released row's KV region outside its frozen slot unchanged over padding steps 1..J); a fault no rule catches = FAIL",
    "R-B7": "request Y in a never-migrated region vs the same Y after X ran there and J padding steps (companions the same): logits bytes equal",
    "sampling": "logits dump (rows x steps, f32) + RowSampler tokens (seed per row); judged off-line by test_sampling.py --judge (numpy, independent)",
    "R-B3 (T109)": "TASK-109 DEC-094 section 5 extension: also with the process's T109 options, interleave modes chunk (split off, k in {0, 1} at chunk "
                   "boundaries) / layers (split on, k 1 after every layer-group piece) / ngram (k 1 after every n-gram piece) / all (k 1 before every piece); "
                   "reference = the sealed Engine.prefill after the host start_request reset",
    "R-B6b (T109)": "around every piece of the 4352 k=1 runs of every mode (reset, chunk, layer group, n-gram precompute) and around an extra device reset after "
                    "the finish: pools / GDN slot 0 sha unchanged; around every batched step: staging sha unchanged",
    "R-B3z": "device reset after a dirty 4352 staging prefill (aborted): every staging resident (42) byte-equal to independent host torch.zeros (sign bit "
             "included); the same check before the reset must fail (the check sees dirt)",
    "R-BT": "the same request admitted in BASE mode (split off, host U22 reset, lite off) and in this process's T109 mode, alone in the same row: prefill "
            "+ T teacher-forced decode logits bytes equal, dense 1024 and sparse 4352"}
LM_ROWS_DRY = 248320  # dry sampling dump: synthetic logits rows of the lm_head width (kernels/bf16_variants.py:130 VOCAB)


def s2_prompt(n: int, seed: int) -> list[int]:
    return [1000 + (seed * 7919 + i * 104729) % 200000 for i in range(n)]  # < 248044: no special token


class S2Check:
    """Scenarios of the N3 S2 rules over one BatchEngineA (NPU backend or the stateful FakeBackend). ref_prefill(ids) -> (logits digest, staging sha) of the
    sealed prefill; lgsha(logits) -> bytes digest; vec(logits) -> f32 [V] torch tensor for the sampling dump (None: no torch)."""

    def __init__(self, bea, T: int, ref_prefill, lgsha, vec=None):
        self.bea, self.be, self.T, self.ref_prefill, self.lgsha, self.vec = bea, bea.backend, T, ref_prefill, lgsha, vec
        self.cfg = {"split": bea.split, "device_reset": bea.device_reset, "lite": bool(getattr(bea.backend, "lite", False))}  # the process's T109 options

    @contextlib.contextmanager
    def _mode(self, split: bool, device_reset: bool, lite: bool):
        """Switch the T109 options for one scenario (only towards what the process was started with), restore afterwards; the staging state is
        reset again by the next begin in either direction (pre_reset dropped)."""
        bea, be = self.bea, self.be
        if (device_reset and not self.cfg["device_reset"]) or (lite and not self.cfg["lite"]):
            raise ValueError(f"mode {split, device_reset, lite} beyond the process options {self.cfg}")
        old = (bea.split, bea.device_reset, getattr(be, "lite", None))
        bea.set_split(split)
        bea.device_reset = be.device_reset = device_reset
        if old[2] is not None:
            be.lite = lite
        bea.pre_reset = None
        try:
            yield
        finally:
            self.cleanup()
            bea.set_split(old[0])
            bea.device_reset = be.device_reset = old[1]
            if old[2] is not None:
                be.lite = old[2]
            bea.pre_reset = None

    def cleanup(self) -> None:
        self.bea.abort()
        for r in self.bea.busy():
            self.bea.release(r)

    def step(self, toks: dict) -> list:
        bea = self.bea
        return bea.decode_batch([toks.get(r.index) for r in bea.rows], [r.index in toks for r in bea.rows])

    def run(self, spec: dict, T: int | None = None):
        """spec: row -> (prompt, teacher-forced tokens); atomic admissions in order, then T steps of every admitted row; rows released. ({row: [digest]}, {row: [logits]})"""
        T = self.T if T is None else T
        seqs, outs = {}, {}
        for r, (ids, _tf) in spec.items():
            lg = self.bea.admit(r, ids)
            seqs[r], outs[r] = [self.lgsha(lg)], [lg]
        for t in range(T):
            out = self.step({r: tf[t] for r, (_i, tf) in spec.items()})
            for r in spec:
                seqs[r].append(self.lgsha(out[r]))
                outs[r].append(out[r])
        for r in spec:
            self.bea.release(r)
        return seqs, outs

    def req(self, n: int, seed: int, extra: int = 0):
        full = s2_prompt(n + self.T + extra, seed)
        return full[:n], full[n:]

    # ---------------------------------------------------------------- rules
    def rb7(self) -> dict:
        f = self.bea.slots - 1  # never migrated (the warm-up admits the first row of each pool only)
        c = f - 1
        Y = self.req(1024, 71)
        first, _ = self.run({f: Y})
        self.run({f: self.req(1024, 72)})
        self.run({c: self.req(300, 73)}, T=3)  # J = 3 padding steps of row f
        second, _ = self.run({f: Y})
        return {"pass": first[f] == second[f], "row": f, "companion_row_for_padding": c, "fresh": "never migrated since pool creation (warm-up padding step only)",
                "steps": len(first[f]) - 1}

    def rb3_rb6b(self, ks=(0, 1), modes=("chunk",)) -> tuple:
        """modes: 'chunk' (split off, k in ks before every chunk) and, with split on in the process, 'layers' / 'ngram' / 'all' (k 1; see S2_RULES).
        Every run keeps the process's device reset / lite options."""
        bea, be, t, c = self.bea, self.be, 1, 0
        rows, rb6 = [], {"staging_pieces": [], "steps": []}
        for L in S2_CLASSES:
            ids = s2_prompt(L, 90 + L % 97)
            ref_lg, ref_st = self.ref_prefill(ids)
            for mode in modes:
                for k in (ks if mode == "chunk" else (1,)):
                    with self._mode(mode != "chunk", self.cfg["device_reset"], self.cfg["lite"]):
                        watch = L == 4352 and k == 1
                        comp, ctf = self.req(300, 91, extra=64)
                        bea.admit(c, comp)
                        ci = [0]

                        def comp_step():
                            s0 = be.staging_sha() if watch else None
                            self.step({c: ctf[ci[0]]})
                            ci[0] += 1
                            if watch:
                                rb6["steps"].append(s0 == be.staging_sha())

                        def piece(name, fn):
                            p0 = be.pool_shas() if watch else None
                            out = fn()
                            if watch:
                                rb6["staging_pieces"].append({"mode": mode, "piece": name, "pools_unchanged": p0 == be.pool_shas()})
                            return out

                        piece("reset", lambda: bea.begin(t, ids))
                        slices, prev = [], None
                        while bea.pending_chunks():
                            n = k if mode in ("chunk", "all") else (1 if prev == mode else 0)  # 'layers' / 'ngram': after a piece of that kind
                            for _ in range(n):
                                comp_step()
                            s = piece("chunk" if mode == "chunk" else "piece", lambda: bea.prefill_slice(t))
                            prev = s.kind
                            slices.append([s.chunk, s.P, s.p0, s.n] + ([s.kind, s.lo, s.hi] if len(s) > 6 else []))
                        lg, st = self.lgsha(bea.staging.lg), be.staging_sha()
                        bea.finish(t)
                        if watch and bea.device_reset:
                            piece("device_reset", be.reset_staging)  # the reset finish() attached, once more on its own: pools untouched
                        bea.release(t)
                        bea.release(c)
                        rows.append({"len": L, "mode": mode, "k": k, "chunks": slices, "steps_between": ci[0], "logits_equal": lg == ref_lg,
                                     "staging_equal": st == ref_st})
        r3 = {"pass": all(x["logits_equal"] and x["staging_equal"] for x in rows), "modes": list(modes), "runs": rows}
        ok6 = bool(rb6["staging_pieces"]) and all(x["pools_unchanged"] for x in rb6["staging_pieces"]) and bool(rb6["steps"]) and all(rb6["steps"])
        return r3, {"pass": ok6, "run": "len 4352, k 1, every mode", **rb6}

    def rb3z(self) -> dict:
        """R-B3z: a dirty staging state (4352 prefill, aborted), then the device reset, then all 42 residents vs host zeros (bytes)."""
        bea, be = self.bea, self.be
        if not bea.device_reset:
            return {"pass": None, "skipped": "device_reset off"}
        bea.pre_reset = None
        bea.begin(1, s2_prompt(4352, 77))
        while bea.pending_chunks():
            bea.prefill_slice(1)
        bea.abort()
        before = be.staging_zero_check()
        t0 = ns()
        be.reset_staging()
        wall = ns() - t0
        after = be.staging_zero_check()
        bea.pre_reset = None
        return {"pass": after["pass"] and not before["pass"], "dirty_seen_before": not before["pass"], "before": before, "after": after, "reset_wall_ns": wall}

    def rbt(self) -> dict:
        """R-BT: BASE mode (split off, host reset, lite off) vs this process's T109 mode, same request, same row, logits bytes of prefill + T steps."""
        res, r = {}, 1
        for name, L in (("dense", 1024), ("sparse", 4352)):
            R = self.req(L, 33 + L % 5)
            with self._mode(False, False, False):
                base = self.run({r: R})[0][r]
            with self._mode(self.cfg["split"], self.cfg["device_reset"], self.cfg["lite"]):
                t109 = self.run({r: R})[0][r]
            res[name] = {"equal": base == t109, "steps": len(base) - 1, "first_differing": next((i for i, (x, y) in enumerate(zip(base, t109)) if x != y), None)}
        return {"pass": all(v["equal"] for v in res.values()), "t109": dict(self.cfg), "inputs": res}

    def rb5b(self) -> dict:
        res = {}
        for name, L in (("dense", 1024), ("sparse", 4352)):
            R = self.req(L, 81 + L % 7)
            per = {r: self.run({r: R})[0][r] for r in range(self.bea.slots)}
            res[name] = {"rows_equal": all(v == per[0] for v in per.values()), "rows": len(per), "differing_rows": [r for r, v in per.items() if v != per[0]]}
        return {"pass": all(v["rows_equal"] for v in res.values()), "inputs": res}

    def _rb4_run(self, fault, J: int = 3) -> dict:
        bea, be, t, c = self.bea, self.be, 1, 0
        X = self.req(1024, 61)
        cids, ctf = self.req(300, 62, extra=J + 2)
        ci = [0]
        seq_c = []

        def comp(extra_rows=None):
            out = self.step({c: ctf[ci[0]]} | (extra_rows or {}))
            ci[0] += 1
            return out

        bea.admit(c, cids)
        saved_region = bea.rows[t].region
        if fault == "j":
            bea.rows[t].region = bea.rows[c].region
        if fault == "h":
            orig = be.migrate

            def mig(pi, b, check=False):
                out = orig(pi, b, check)
                seq_c.append(self.lgsha(comp()[c]))  # the target row is not active yet: a padding row on its freshly migrated region
                return out
            be.migrate = mig
        try:
            lgx = bea.admit(t, X[0])
        finally:
            if fault == "h":
                del be.migrate
            bea.rows[t].region = saved_region
        seq_t = [self.lgsha(lgx)]
        for s in range(self.T):
            out = comp({t: X[1][s]})
            seq_t.append(self.lgsha(out[t]))
            seq_c.append(self.lgsha(out[c]))
        bea.release(t)
        frozen = bea.rows[t].frozen_pos
        pi, b = bea.rows[t].pool, bea.rows[t].region
        kv = []
        for _ in range(J):
            if fault == "i":
                bea.rows[t].frozen_pos += 1
            seq_c.append(self.lgsha(comp()[c]))
            kv.append(be.region_kv_sha_except(pi, b, frozen + 1))
        bea.release(c)
        bea.rows[t].frozen_pos = frozen
        return {"t": seq_t, "c": seq_c, "pad_kv_stable": len(set(kv)) == 1}

    def rb4(self) -> dict:
        clean = self._rb4_run(None)
        out = {"clean": {"pad_kv_stable": clean["pad_kv_stable"]}, "faults": {}, "missed": []}
        for kind, desc in S2_FAULTS.items():
            rec = {"fault": desc}
            try:
                f = self._rb4_run(kind)
                caught = []
                if f["t"] != clean["t"] or f["c"] != clean["c"]:
                    caught.append("R-B5a")
                if not f["pad_kv_stable"]:
                    caught.append("R-B6p")
                rec |= {"caught_by": caught, "target_equal_clean": f["t"] == clean["t"], "companion_equal_clean": f["c"] == clean["c"],
                        "pad_kv_stable": f["pad_kv_stable"]}
            except Exception as ex:  # noqa: BLE001 - recorded; an exception is not a rule detection
                self.cleanup()
                rec |= {"exception": f"{type(ex).__name__}: {str(ex)[:300]}", "caught_by": []}
            if not rec["caught_by"]:
                out["missed"].append(kind)
            out["faults"][kind] = rec
        out["pass"] = clean["pad_kv_stable"] and not out["missed"]
        return out

    def sampling(self, out_dir: str, tag: str, steps: int = 3) -> dict:
        if self.vec is None:
            return {"status": "skipped: no torch in this python (the dump needs sampling.RowSampler)"}
        import sampling as SP  # noqa: PLC0415 - same directory

        rows = (0, 1)
        _seqs, outs = self.run({r: self.req(1024, 51 + r) for r in rows}, T=steps)
        lpath, jpath = os.path.join(out_dir, f"sampling_{tag}.f32"), os.path.join(out_dir, f"sampling_{tag}.json")
        entries, V = [], None
        with open(lpath, "wb") as f:
            for r in rows:
                sp = SP.SamplingParams(0.8, 0.9, 1000 + r)
                rs = SP.RowSampler(sp)
                for s, lg in enumerate(outs[r]):
                    v = self.vec(lg)
                    V = v.numel()
                    f.write(v.contiguous().numpy().astype("<f4").tobytes())
                    entries.append({"row": r, "step": s, "row_index": len(entries), "seed": sp.seed, "temperature": sp.temperature, "top_p": sp.top_p,
                                    "n_valid": sp.n_valid, "token": rs.pick(v)})
        doc = {"format": "qwen4_sampling_dump_v1", "V": V, "dtype": "float32 little-endian, row-major [rows, V]", "logits_file": os.path.basename(lpath),
               "logits_sha256": _sha(lpath), "entries": entries, "draws": "one uniform per token from torch.Generator(seed), in step order per row"}
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        return {"status": "dumped", "dump": jpath, "logits": lpath, "rows": len(entries), "judge": f"python test_sampling.py --judge {jpath}"}


def check_s2_main(argv=None) -> int:
    """N3 (PREREG v1 section 1): R-B7 (first, on a never-migrated region), R-B3 + R-B6b, R-B5b, R-B4 (h)(i)(j), sampling dump; one B per process. The result file
    <out-dir>/b3s2_<tag>.json is rewritten after every scenario (KN-006). Before the scenarios: the serve_bench warm-up (warmup_a) right after the pools, so
    the programs keep the fill process's op names (--ensure hits); --warm-ref checks that order."""
    ap = argparse.ArgumentParser(description="DEC-092 N3 S2 check")
    ap.add_argument("--s2", action="store_true")
    ap.add_argument("--B", type=int, required=True, choices=sorted(POOL_SPLIT))
    ap.add_argument("--dry", action="store_true", help="FakeBackend (stateful content model), no NPU")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=4, help="teacher-forced decode steps per request")
    ap.add_argument("--rb6-layers", default="3,39")
    ap.add_argument("--code-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--sealed-root", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--ensure", action="store_true")
    ap.add_argument("--warm-ref", default=None, help="fill bench.jsonl: its warmup op order must equal this process's")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--split", choices=["off", "layers"], default="off", help="TASK-109 DEC-094 L2 / L2b, set after the warm-up (as serve_bench's scheduler)")
    ap.add_argument("--lite-staging", action="store_true", help="TASK-109 DEC-094 L0")
    ap.add_argument("--device-reset", action="store_true", help="TASK-109 DEC-094 L1 (needs a fill with the same option)")
    ap.add_argument("--failure-dir", default="/root/ksh/handoff/serving/task108/out/compile_failures/b3s2")
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default="/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c")
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"b3s2_{a.tag}.json")
    if os.path.exists(path):
        print(f"SETUP ERROR: {path} exists", file=sys.stderr)
        return 2
    rb6 = tuple(int(x) for x in a.rb6_layers.split(",") if x)
    doc = {"format": "qwen4_b3s2_v1", "mode": "dry" if a.dry else "npu", "B": a.B, "pools": list(POOL_SPLIT[a.B]), "steps": a.steps, "argv": sys.argv if argv is None else argv,
           "rb6_layers": list(rb6), "rules": S2_RULES, "results": {}, "status": "running", "fails": [],
           "t109": {"split": a.split, "lite_staging": a.lite_staging, "device_reset": a.device_reset}}

    def flush():
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, default=str)
        os.replace(tmp, path)

    flush()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import warmup_a  # noqa: PLC0415 - next to this file
    rt = e = None
    try:
        torch = None
        if a.dry:
            try:
                import torch  # noqa: PLC0415
            except ImportError:
                pass
            import engine as eng_mod  # noqa: PLC0415 - state.py through engine.py (no torch at import)
            bea = BatchEngineA(None, a.B, backend=FakeBackend(POOL_SPLIT[a.B], eng_mod.S, 0.0, 0.0, 0.0, stateful=True, owner_checks=False,
                                                              device_reset_ms=0.0 if a.device_reset else None))

            def ref_prefill(ids):
                bea.pre_reset = None
                bea.backend.reset_staging()
                lg = None
                for ci, ch in enumerate(bea.backend.plan(ids)):
                    lg = bea.backend.prefill_chunk(ids, ci, ch)
                return f"i{lg}", bea.backend.staging_sha()

            lgsha = lambda lg: f"i{lg}"  # noqa: E731
            vec = None if torch is None else (lambda lg: torch.randn(LM_ROWS_DRY, generator=torch.Generator().manual_seed(int(lg))) * 3)
        else:
            if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
                raise RuntimeError("FURIOSA_TORCH_PROFILE must be 'warn' before the furiosa import (KN-013)")
            sys.path.insert(0, os.path.join(a.code_root, "engine"))
            import run_model as rm  # noqa: PLC0415

            eng_mod = rm.eng
            if a.sealed_root:
                diff = sorted(f"{sub}/{fn}" for sub in ("engine", "kernels", "runner", "host") if os.path.isdir(os.path.join(a.sealed_root, sub))
                              for fn in os.listdir(os.path.join(a.sealed_root, sub)) if fn.endswith(".py")
                              and _sha(os.path.join(a.sealed_root, sub, fn)) != _sha(os.path.join(a.code_root, sub, fn)))
                doc["sealed_identity"] = {"root": a.sealed_root, "differ": diff, "pass": not diff}
                if diff:
                    doc["fails"].append("sealed_identity")
            rt = eng_mod.Runtime(False, code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir,
                                 threads=a.threads, log_path=os.path.join(a.out_dir, f"run_log_{a.tag}.jsonl"))
            e = eng_mod.Engine(rt, list(range(eng_mod.S.NUM_LAYERS)), a.sdk_layout, a.snapshot)
            e.load()
            import torch  # noqa: PLC0415 - only after Runtime: importing torch loads the furiosa plugin, which Runtime's profile check rejects (engine.py:196-197)
            bea = BatchEngineA(e, a.B, merge=not a.no_merge, lite_staging=a.lite_staging, device_reset=a.device_reset)
            doc["cache_files_after_load"] = rt.ru.count_files(a.cache_dir)

            def ref_prefill(ids):
                bea.pre_reset = None  # the sealed prefill uses the staging state
                e.start_request()
                lg = e.prefill(ids)
                st = bea.backend.staging_sha()
                e.req = None
                return lgsha(lg), st

            lgsha = lambda lg: hashlib.sha256(lg.detach().cpu().contiguous().numpy().tobytes()).hexdigest()  # noqa: E731
            vec = lambda lg: lg.detach().cpu().float()  # noqa: E731
        bea.backend.rb6_layers = rb6
        w = warmup_a.warmup(bea)
        doc["warmup"] = {k: w[k] for k in ("after", "classes_complete", "chunk_classes", "wall_ns")}
        if a.warm_ref:
            with open(a.warm_ref, encoding="utf-8") as f:
                fill = next((json.loads(ln) for ln in f if '"kind": "warmup"' in ln), None)
            v = warmup_a.verify(w, fill, end=w["after"]) if fill else {"op_order_equal": False, "reasons": ["no warmup line in --warm-ref"]}
            doc["warm_ref"] = {"file": a.warm_ref, "op_order_equal": v["op_order_equal"], "reasons": v.get("reasons")}
            if not v["op_order_equal"]:
                doc["fails"].append("warm_op_order")
        flush()
        t109 = a.split != "off" or a.lite_staging or a.device_reset
        if a.split == "layers":
            bea.set_split(True)  # after the warm-up, as serve_bench's S2Scheduler does
        chk = S2Check(bea, a.steps, ref_prefill, lgsha, vec)
        modes = ("chunk", "layers", "ngram", "all") if a.split == "layers" else ("chunk",)
        plan = [("R-B7", chk.rb7), ("R-B3+R-B6b", lambda: chk.rb3_rb6b(modes=modes))]
        if a.device_reset:
            plan.append(("R-B3z", chk.rb3z))
        if t109:
            plan.append(("R-BT", chk.rbt))
        plan += [("R-B5b", chk.rb5b), ("R-B4", chk.rb4), ("sampling", lambda: chk.sampling(a.out_dir, a.tag))]
        for name, fn in plan:
            t0 = time.perf_counter()
            try:
                res = fn()
            except Exception as ex:  # noqa: BLE001 - recorded, the rule fails, the next scenario runs on a cleaned engine
                chk.cleanup()
                res = {"pass": False, "exception": f"{type(ex).__name__}: {str(ex)[:500]}", "traceback": traceback.format_exc()[-3000:]}
            parts = {"R-B3": res[0], "R-B6b": res[1]} if isinstance(res, tuple) else ({"R-B3": res, "R-B6b": dict(res)} if name == "R-B3+R-B6b" else {name: res})
            for k, v in parts.items():
                v["seconds"] = round(time.perf_counter() - t0, 3)
                doc["results"][k] = v
                if v.get("pass") is False:
                    doc["fails"].append(k)
            flush()
            print(json.dumps({"scenario": name, "pass": [v.get("pass") for v in parts.values()], "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
        end = warmup_a.snapshot(bea)
        doc["warm_end"] = {"new_traces": end["trace_tokens"] - w["after"]["trace_tokens"], "new_programs": sorted(set(end["programs"]) - set(w["after"]["programs"]))}
        if rt is not None:
            doc["cache_files_end"] = rt.ru.count_files(a.cache_dir)
            doc["compile_fail"] = len(rt.new_failure_entries()) + rt.exceptions
            doc["collective_mismatch_phases"] = sum(1 for p in rt.phases if p.get("static_collectives_match") is False)
            if doc["compile_fail"]:
                doc["fails"].append("compile_fail")
    except BaseException as ex:  # noqa: BLE001 - recorded, rc 1
        doc["fails"].append("error")
        doc["error"] = f"{type(ex).__name__}: {str(ex)[:2000]}"
        doc["traceback"] = traceback.format_exc()[-6000:]
        print(doc["error"], file=sys.stderr, flush=True)
    finally:
        doc["status"] = "PASS" if not doc["fails"] else "FAIL"
        doc["r_b5b_note"] = "PREREG v1 section 1: R-B5b FAIL -> measurement proceeds, wording fixed to 'seed reproducibility under load not guaranteed'"
        flush()
        if e is not None:
            e.close()
        if rt is not None:
            rt.close()
    return 0 if not doc["fails"] else 1


if __name__ == "__main__":
    raise SystemExit(check_s2_main() if "--s2" in sys.argv[1:] else check_main())
