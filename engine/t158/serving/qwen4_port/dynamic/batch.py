"""Host side of the mixed B4 path. Separate from the two hash-bound serving roots."""
from __future__ import annotations

import bisect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT.parent / 'fbxk')]

import batch_engine_a as ba
import s2_scheduler as s2
from fbxk import scheduler
from kv_pool import KVPool


class DynamicBatch(ba.BatchEngineA):
    """One staging stream, one pool. Only a dynamic backend can consume these addresses.

    As in the original engine, only the engine thread touches the pool. Staging owns
    a reservation but is not a decode row until migrate returns successfully.
    """
    def __init__(self, backend, pool: KVPool):
        if pool.slots != 4:
            raise ValueError('mixed decode requires one B4 pool')
        super().__init__(None, pool.slots, backend=backend)
        self.pool = pool
        self._addresses = [None] * self.slots
        self._pending = None
        self._device_ready = self.device_reset  # U22D is loaded and warmed only when the process starts with it

    def set_reset_mode(self, device):
        """Host U22 or the DEC-094 L1 device reset for the admissions that follow. Nothing is reset here.

        pre_reset stays valid: both resets leave zeroed residents and a fresh request state
        (engine.py:1086-1092, batch_engine_a.py:1027-1045), so the next begin still skips its own.
        A host admission's reset comes after it, as the eager slice or in the next begin. Leaving
        host mode before that would run it on the device, in addition to the next migration's.
        """
        device = bool(device)
        if self._pending is not None or self.staging is not None:
            raise RuntimeError('reset mode changes between admissions only')
        if device and not self._device_ready:
            raise RuntimeError('started without device_reset: U22D is neither loaded nor warmed')
        if device and not self.device_reset and self.pre_reset is None:
            raise RuntimeError('host mode left staging dirty: reset_ahead() before switching to the device reset')
        self.device_reset = self.backend.device_reset = device

    def reserve(self, row, req):
        if self._pending is not None or self.staging is not None:
            raise RuntimeError('staging already reserved')
        lease = self.pool.reserve(row, len(req.ids) + req.max_tokens)
        # Request.ids is mutable, including when the caller passes it back to begin.
        self._pending = lease, req, req.ids.copy()

    def begin(self, row, ids, row_cb=None):
        if self._pending is None:
            raise RuntimeError('begin requires a reservation')
        lease, req, prompt = self._pending
        if (row != lease.row or self.pool.lease(row) is not lease or ids != prompt
                or req.ids != prompt or len(prompt) + req.max_tokens != lease.tokens):
            raise ValueError('begin does not match the reserved row and prompt')
        # Keep backend errors inside S2's admission failure handler.
        self._pending = None
        self.backend.bind(req, lease)
        return super().begin(row, prompt, row_cb)

    def finish(self, row, check_migration=False):
        a = self._staged(row)
        lease = self.pool.lease(row)
        if self.pending_chunks() or a.st['pos'] != len(a.ids) or a.st['pos'] >= lease.tokens:
            raise ValueError('incomplete prefill or no reserved decode space')
        start = ba.ns()
        check = self.backend.migrate(lease, len(a.ids), check=check_migration)
        piece = ba.Slice('migrate', None, None, ba.ns() - start)
        a.slices.append(piece)
        self.last_admit = {'row': row, 'pool': 0, 'region': row, 'base': lease.base, 'generation': lease.generation,
                           'reset_U22_ns': a.slices[0].wall_ns, 'migration_ns': piece.wall_ns, 'migration_check': check,
                           'prefill_ns': sum(s.wall_ns for s in a.slices[1:-1]), 'slices': [s._asdict() for s in a.slices]}
        st = a.st
        self.rows[row].req = ba.RowState(lease.generation, st['pos'], st['ids'], st['ngram'], st['ple_state'], st.get('stage'))
        self.staging = None
        if self.device_reset:
            # DEC-094 L1 as the base finish (batch_engine_a.py:588-598). The row is already live:
            # a failed reset is recorded, pre_reset stays None and the next begin resets.
            start = ba.ns()
            try:
                with self._region('reset', ()):
                    self.backend.reset_staging()
            except Exception as exc:
                self.last_admit['post_reset_error'] = f'{type(exc).__name__}: {str(exc)[:500]}'
            else:
                self.pre_reset = ba.Slice('reset', None, None, ba.ns() - start)
                self.last_admit['post_reset'] = self.pre_reset._asdict()
        return a.lg, piece

    def release(self, row):
        lease = self.pool.lease(row)
        if self._pending is not None and self._pending[0] is lease:
            self._pending = None
        if self.staging is not None and self.staging.row == row:
            self.abort()
        self.rows[row].req = None
        self._addresses[row] = None
        try:
            self.backend.release(lease)
        finally:
            self.pool.release(lease)

    def _address(self, row, active):
        # At most one entry per row. Never cache scores or group selection.
        lease = self.pool.lease(row) if active else None
        pos = self.rows[row].req.pos if active else 0
        key = (lease, pos)
        cached = self._addresses[row]
        if cached is None or cached[0] != key:
            cached = key, (pos, self.pool.base(row, active), self.pool.address(row, pos, active))
            self._addresses[row] = cached
        return cached[1]

    def decode_batch(self, tokens, active):
        if len(tokens) != self.slots or list(active) != [r.req is not None for r in self.rows] or not any(active):
            raise ValueError('decode must cover exactly the live rows')
        positions, bases, scatter = zip(*(self._address(i, a) for i, a in enumerate(active)))
        inputs = [int(t) if a else self.eos for t, a in zip(tokens, active)]
        start = ba.ns()
        out, nonfinite = self.backend.decode(inputs, positions, bases, scatter, active, [r.req for r in self.rows])
        if len(out) != self.slots or len(nonfinite) != self.slots or any(nonfinite):
            raise ValueError(f'invalid decode result: nonfinite={nonfinite}')
        for r, token in zip(self.rows, inputs):
            if r.req is not None:
                r.req.ids.append(token)
                r.req.pos += 1
        self.steps += 1
        self.last_step = {'step': self.steps, 'positions': positions, 'active': active, 'bases': bases, 'scatter': scatter,
                          'nonfinite': nonfinite, 'pools': [{'pool': 0, 'ran': True}], 'wall_ns': ba.ns() - start}
        return out


class DynamicScheduler(scheduler.cancellable(s2)):
    """S2 FIFO: a fragmented pool stalls the queue head, never a live decode."""
    def __init__(self, engine, policy=s2.Policy(k=1), **kwargs):
        if policy.name != 'S2' or policy.split != 'off':
            raise ValueError('mixed batch requires S2 chunk admission')
        scheduler.check_sha(s2.__file__)
        super().__init__(engine, policy, **kwargs)

    def submit(self, req):
        # Reject impossible requests now; a temporary capacity shortage waits.
        self.e.pool.can_fit(len(req.ids) + req.max_tokens)
        super().submit(req)

    def _take(self):
        req = super()._take()
        if req is not None and not self.e.pool.can_fit(len(req.ids) + req.max_tokens):
            # The first non-expired item removed by _take precedes all equal arrivals.
            bisect.insort(self.queue, (req.t_arr, -1, req))
            return None
        return req

    def _start(self, req, row):
        super()._start(req, row)
        self.e.reserve(row, req)

    def _end(self, req, reason, failure=None):
        # S2 releases active rows itself, but not a staged or failed admission.
        if req.row is not None and req.row not in self.live:
            self.e.release(req.row)
        super()._end(req, reason, failure or req.failure)

    def _pick(self, req, lg):
        # The original picker stops at the 32K global. Here submit has already
        # bounded prompt + max_tokens; only stop tokens and length can end it.
        start = self.clock()
        try:
            token = (req.picker or self.picker)(lg)
        except Exception as ex:
            req.failure = s2._err(ex)
            return 'error'
        now = self.clock()
        req.tokens.append(token)
        req.t_tok.append(now)
        req.pick_ns.append(now - start)
        reason = 'stop' if token in req.stop else 'length' if len(req.tokens) >= req.max_tokens else None
        if self.on_token is not None:
            self.on_token(req.req_id, token, now, reason)
        return reason
