"""TASK-108 DEC-092 Selected Approach 2: deterministic warm-up of the batch arm (design draft section 3.3 row B) over batch_engine_a.BatchEngineA.

Why: furiosa.torch names an unnamed op `furiosa::<kernel>_<process-wide counter>` (SDK _module/kernel.py:318, :464, _module/dfg.py:102; counter
`_op_counter = itertools.count()` _module/dfg.py:24, imported by kernel.py:29) and the name enters the compile cache key, so the first batch / migration
programs of a process are keyed by the order in which that process met every decomposed op (FAIL-069). Running the same calls in the same order right
after Engine.load + pool creation makes those names independent of the traffic that follows.

warmup(bea, sizes=None, prompts=WARM_PROMPTS) -> record; plan(sizes, prompts) is the fixed call order (no device, no randomness):
  1. staging prefill of the prompts 256, 1024, 3072 (dropped: abort, no migration), then 4352 admitted into row 0 (pool 0): chunk classes by the sealed
     state.plan_chunks: 256 = P256 chunk 0; 1024 = P1024 chunk 0; 3072 = P2048 chunk 0 + P1024 tail (sparse); 4352 = P2048 chunk 0 (dense) + P2048
     (sparse) + P256 tail; together every (bucket, chunk 0 / later chunk) class of state.BUCKETS (classes_complete);
  2. one migration per pool (pool 0: the 4352 request, every further pool: a 256 prompt into its first row; a pool is stepped only with an active row);
  3. one batched decode step of every pool (one decode_batch over the warm rows, token WARM_TOKEN);
  4. release of the warm rows, then reset_ahead (the staging state is reset and free; the next begin starts at chunk 0).
  Prompt ids: warm_ids(L) = fixed ids below the base vocabulary (no special token).
snapshot(bea): SDK registry and counters without consuming them:
  op_order = list(furiosa.torch._module.kernel._op_origins) (dict op name -> origin tuple, insertion = registration order, kernel.py:41-42, written by
  _register_op kernel.py:106-129 for TclFunction kernel.py:318-319 and VisaGraphFunction kernel.py:464-466; DfgModule ops dfg.py:102 register through
  _kernel_op.register directly and are not in it, they still advance op_counter), op_counter = the value of dfg._op_counter (repr 'count(N)'),
  trace_tokens = the value of furiosa.torch._module._region._trace_token_counter (_region/__init__.py:58; one token per region trace, forward_tracing
  :485 via _next_trace_token :198-200: a compiled module traces on its first call for a new input signature [inference from decorator.py compile doc]),
  programs = engine (unit, shape) keys whose Kern completed a call (Kern.ok, engine.py:598 / :767). FakeBackend.snapshot() gives the same keys.
verify(record, fill_record, end=None): valid = same op_order sha256 (and length) after warm-up as the fill process AND no new trace (trace_tokens) and no
  new program between the end of warm-up and `end` (a snapshot taken at the end of the run; default record['end'] set by mark_end). The op counter value
  is recorded, not judged (DEC-092: counter equality alone is not the rule).
coverage(record, eng, layers, lev, merge): KN-025 table: the shapes the warm-up called (enumerate_shapes of its prefill lengths + enumerate_batch_shapes of
  its migrated and stepped pool sizes) against every shape the batch arm can call (prefill of any prompt length 1..32767 + every pool size).
"""
from __future__ import annotations

import hashlib
import json
import re
import time

MAX_POS = 32767  # batch_engine_a.MAX_POS
WARM_PROMPTS = (256, 1024, 3072, 4352)  # the last one is admitted (migration into pool 0); the others are staging-only prefills
WARM_TOKEN = 1000  # = warm_ids(1)[0]
FORMAT = "qwen4_warmup_a_v1"


def warm_ids(n: int) -> list[int]:
    return [1000 + (i * 7919) % 200000 for i in range(n)]  # < 248044 (base vocabulary, golden/make_inputs.py:30)


def first_rows(sizes) -> list[int]:
    out, r = [], 0
    for B in sizes:
        out.append(r)
        r += B
    return out


def plan(sizes, prompts=WARM_PROMPTS) -> list[tuple]:
    rows = first_rows(sizes)
    acts = [("prefill", L, 0) for L in prompts[:-1]] + [("admit", prompts[-1], rows[0])]
    acts += [("admit", prompts[0], r) for r in rows[1:]]
    return acts + [("step", tuple(rows)), ("release", tuple(rows)), ("reset",)]


def chunk_classes(S, lengths) -> list:
    return sorted({(c.P, c.p0 == 0) for L in lengths for c in S.plan_chunks(L)})


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def _count(c) -> int:
    m = re.fullmatch(r"count\((\d+)\)", repr(c))  # itertools.count: repr shows the next value without consuming it
    if m is None:
        raise RuntimeError(f"unexpected counter repr {c!r}")
    return int(m.group(1))


def sdk_snapshot(backend) -> dict:
    from furiosa.torch._module import _region, dfg, kernel  # noqa: PLC0415 - the engine process imported furiosa (Runtime)

    return {"op_order": list(kernel._op_origins), "op_counter": _count(dfg._op_counter), "trace_tokens": _count(_region._trace_token_counter),
            "programs": sorted(f"{u}:{s}" for (u, s), k in backend.rt.kerns.items() if k.ok > 0)}


def snapshot(bea) -> dict:
    b = bea.backend
    raw = b.snapshot() if hasattr(b, "snapshot") else sdk_snapshot(b)
    return {"op_order_sha256": _sha(raw["op_order"]), "op_order_len": len(raw["op_order"]), "op_counter": raw["op_counter"],
            "trace_tokens": raw["trace_tokens"], "programs": raw["programs"]}


def warmup(bea, sizes=None, prompts=WARM_PROMPTS) -> dict:
    """Right after BatchEngineA creation (no busy row, staging free). Returns the record (calls, snapshots before / after, chunk classes)."""
    sizes = tuple(bea.sizes if sizes is None else sizes)
    if sizes != tuple(bea.sizes):
        raise ValueError(f"layout {sizes} != the engine's pools {tuple(bea.sizes)}")
    if bea.busy() or bea.staging is not None or bea.pre_reset is not None:
        raise RuntimeError("warmup runs right after load + pool creation (rows free, staging untouched)")
    S = bea.backend.S
    before = snapshot(bea)
    calls = []
    t_all = time.perf_counter_ns()
    for act in plan(sizes, prompts):
        op, t0 = act[0], time.perf_counter_ns()
        c = {"op": op}
        if op in ("prefill", "admit"):
            L, row = act[1], act[2]
            bea.begin(row, warm_ids(L))
            c |= {"L": L, "row": row, "chunks": []}
            while bea.pending_chunks():
                s = bea.prefill_slice(row)
                c["chunks"].append([s.chunk, s.P, s.p0, s.n])
            if op == "admit":
                bea.finish(row)
                c |= {"pool": bea.rows[row].pool, "region": bea.rows[row].region}
            else:
                bea.abort()
        elif op == "step":
            rows = act[1]
            bea.decode_batch([WARM_TOKEN if r.index in rows else None for r in bea.rows], [r.index in rows for r in bea.rows])
            c |= {"rows": list(rows), "pools": [p["pool"] for p in bea.last_step["pools"] if p["ran"]]}
        elif op == "release":
            for r in act[1]:
                bea.release(r)
            c["rows"] = list(act[1])
        elif bea.pre_reset is None:
            bea.reset_ahead()
        else:  # DEC-094 L1 (device_reset): the last migration already reset the staging state on the device (BatchEngineA.finish); no second reset
            c["skipped"] = "staging already reset by the device reset of the last migration"
        c["wall_ns"] = time.perf_counter_ns() - t0
        calls.append(c)
    cls = chunk_classes(S, [c["L"] for c in calls if c["op"] in ("prefill", "admit")])
    rec = {"format": FORMAT, "sizes": list(sizes), "prompts": list(prompts), "calls": calls, "wall_ns": time.perf_counter_ns() - t_all,
           "before": before, "after": snapshot(bea), "chunk_classes": [list(x) for x in cls],
           "classes_complete": set(cls) == {(P, first) for P in S.BUCKETS for first in (True, False)}, "end": None}
    if getattr(bea, "device_reset", False):  # the three U22D programs ran in the plan's own order (every begin after an abort, every finish); key absent when off
        rec["device_reset"] = True
    return rec


def mark_end(record: dict, bea) -> dict:
    record["end"] = snapshot(bea)
    return record["end"]


def verify(record: dict, fill_record: dict, end: dict | None = None) -> dict:
    a, f = record["after"], fill_record["after"]
    end = end if end is not None else record.get("end")
    same = a["op_order_sha256"] == f["op_order_sha256"] and a["op_order_len"] == f["op_order_len"]
    new_traces = None if end is None else end["trace_tokens"] - a["trace_tokens"]
    new_programs = None if end is None else sorted(set(end["programs"]) - set(a["programs"]))
    reasons = [r for r, bad in (("op order differs from the fill process", not same), ("no end snapshot", end is None),
                                ("new traces after warm-up", bool(new_traces)), ("new programs after warm-up", bool(new_programs))) if bad]
    return {"valid": not reasons, "reasons": reasons, "op_order_equal": same, "op_order_sha256": a["op_order_sha256"], "fill_op_order_sha256": f["op_order_sha256"],
            "op_order_len": a["op_order_len"], "fill_op_order_len": f["op_order_len"], "op_counter": a["op_counter"], "fill_op_counter": f["op_counter"],
            "new_traces": new_traces, "new_programs": new_programs, "classes_complete": record.get("classes_complete")}


def coverage(record: dict, eng, layers, lev: dict, merge: bool = True, max_len: int = MAX_POS) -> dict:
    from batch_engine_a import enumerate_batch_shapes  # noqa: PLC0415 - same directory

    dr = bool(record.get("device_reset"))

    sizes = record["sizes"]
    lengths = [c["L"] for c in record["calls"] if c["op"] in ("prefill", "admit")]
    migrated = {sizes[c["pool"]] for c in record["calls"] if c["op"] == "admit"}
    stepped = {sizes[p] for c in record["calls"] if c["op"] == "step" for p in c["pools"]}
    key = lambda d: (d["unit"], d["shape"])  # noqa: E731
    warm = {key(d) for d in eng.enumerate_shapes(layers, lengths, [], lev)} | {key(d) for d in enumerate_batch_shapes(eng, layers, sorted(migrated & stepped), lev, merge, dr)}
    every = {key(d) for d in eng.enumerate_shapes(layers, range(1, max_len + 1), [], lev)} | {key(d) for d in enumerate_batch_shapes(eng, layers, sizes, lev, merge, dr)}
    return {"pass": warm == every, "warm": len(warm), "callable": len(every), "missing": sorted(every - warm), "extra": sorted(warm - every)}
