#!/usr/bin/env python3
# NPU check (server, submitted by the conductor; NOT run by the author). One job, two processes: the sealed B=1 reference (run_model --mode greedy) and this check.
#   /root/ksh/tools/job run -n t107_bB_check --npu npu4,npu5 --rss-cap 24G --timeout 40m --task TASK-107 -- bash -c 'set -a; . /root/ksh/handoff/serving/task107/bench/on14.env; set +a;
#     export FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; PY=/root/ksh/env/conda_torch2606b0/bin/python;
#     C=/root/ksh/handoff/serving/task106/code_v5; O=/root/ksh/handoff/serving/task107/out/batchB_check;
#     $PY $C/engine/run_model.py --mode greedy --input S0,L0:4601 --decode-steps 7 --runs 2 --code-root $C --cache-dir /root/ksh/cache/t105/fc_cs --ensure --out-dir $O/ref &&
#     $PY /root/ksh/handoff/serving/task107/engine/batch_engine.py --input S0,L0:4601 --decode-steps 7 --code-root $C --cache-dir /root/ksh/cache/t105/fc_cs --ensure
#       --inject swap_req,swap_st --ref-dir $O/ref --out-dir $O/batchB'
"""TASK-107 DEC-090 alternative B: request-slot engine over the sealed B=1 Engine (engine.py, not modified).

R slots, each with its OWN resident state set (KV k/v, indexer ck / tail per attention layer, GDN ssm / conv) made by the engine's own Engine._init_state
(engine.py:1070-1083) and its own host RequestState (engine.py:1092: pos, ids, n-gram history, PLE conv state). Every call runs the existing B=1 kernels for
one slot (time slicing): no new kernel shape, no batch axis, so no throughput gain is expected; it is the scheduler / metrics skeleton and the fallback of
DEC-090 (Alternatives B, implementation order step 1).

Why the same programs serve every slot (from the source, not measured):
  - Kernels are registered per (unit, shape) (Runtime.kern, engine.py:329-335); a slot's residents are placed by the same Kern.resident(i) call
    (Engine._res -> Kern.resident, engine.py:457-464) in that Kern's fixed layout self.layouts[i], so they have the shape, dtype and DRAM layout of slot 0's.
  - Kern._arg checks a resident's layout once per (arg index, Resident.sid) (T105_ARGFAST, engine.py:531-537); a new slot's residents pass the same check.
  - The compile key is (shapes, dtypes, DRAM layouts) (engine.py:613); T105_FASTCALL reuses the captured program while the (shape, dtype) signature equals
    the capture (engine.py:580); T106_ARGPLAN keys its resident check by sid too (_call_plan). So a new slot is new tensors for the same compiled program.
State swap points (the only Engine fields that differ per slot; BatchEngine._bind sets them before every engine call):
  - Engine.st (engine.py:978): read by U5 / U6 (engine.py:1167, 1261, 1265), U8 / U9 / U10 / U11 (1173, 1190, 1195, 1272, 1290, 1310, 1341).
  - Engine.residents (engine.py:984, 1082-1083): the list start_request zeroes (U22, engine.py:1086-1092).
  - Engine.req (engine.py:979): replaced by start_request (1092); prefill / decode positions (1377-1401, 1406-1419); n-gram history and PLE conv state
    (Engine._ple, engine.py:1222-1226). NGramHost keeps no per-request state of its own (host/ngram_host.py:239-247 advances the state passed in).
Not swapped (slot independent):
  - _hdev per-call memo (engine.py:1232-1241): key (shape, p0, n, rope_off, prefill); every memoised operand is a function of the position only (KV slot
    p0 + 1, RoPE rows, indexer host indices), and the same position means the same slot index inside every slot's own buffers. place_host refuses an
    operand the kernel mutates (engine.py:473-474), so a shared memo entry is read-only. Slots at different positions just rebuild it (as B=1 does per step).
  - _hdev per-layer constants (_const, engine.py:1243): GDN gather / scatter = state.gdn_slot(l) / gdn_scatter_index(l, Nc), the same numbering inside
    each slot's own Mc = 95 ssm / conv (DEC-090 alternative A would need row / slot keys here, design section 4).
  - weights, rope table, EmbedHost, NGramHost, Runtime (kernels, phases, counters).
Scheduler policy (serve_bench.py --engine batchB): S1 fixed cohort (DEC-090 section 5). Inactive / finished slots are SKIPPED (no EOS row, no compute, position
frozen by construction); the DEC-090 section 5 padding-row rule is for the batched kernels of alternative A only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback

STATE_GROUPS = ("kv", "ck", "tail", "ssm", "conv")


class Slot:
    __slots__ = ("index", "st", "residents", "req", "busy")

    def __init__(self, index: int, st: dict, residents: list, req=None):
        self.index, self.st, self.residents, self.req, self.busy = index, st, residents, req, False


class BatchEngine:
    """Request slots over ONE loaded Engine (composition; engine.py untouched). Slot 0 = the state Engine.load made; slots 1..R-1 get new resident sets from
    Engine._init_state. API: admit(slot, ids) -> prefill logits, step(active_slots, tokens) -> {slot: logits}, release(slot)."""

    def __init__(self, engine, slots: int):
        if slots < 1:
            raise ValueError(f"slots {slots} < 1")
        e = engine
        if not e.residents:
            raise RuntimeError("Engine.load() first: slot 0 is the state Engine._init_state made during load")
        if e.inject:
            raise RuntimeError("Engine.inject is set (P4 hooks): not a serving engine")
        self.e, self.running = e, None
        self.slots = [Slot(0, e.st, e.residents, e.req)]
        self.cur = self.slots[0]
        try:
            for s in range(1, slots):
                e.st = {k: ({} if isinstance(v, dict) else None) for k, v in self.slots[0].st.items()}  # Engine.__init__ layout (engine.py:978)
                e.residents = []
                with e.rt.phase("load_state_slot", slot=s):
                    e._init_state()
                self.slots.append(Slot(s, e.st, e.residents))
        finally:
            s0 = self.slots[0]
            e.st, e.residents, e.req = s0.st, s0.residents, s0.req

    # ------------------------------------------------------------------ binding
    def _bind(self, s: int) -> Slot:
        if not 0 <= s < len(self.slots):
            raise IndexError(f"slot {s} outside 0..{len(self.slots) - 1}")
        e = self.e
        self.cur.req = e.req  # start_request rebinds Engine.req (engine.py:1092); prefill / decode update it in place
        sl = self.slots[s]
        e.st, e.residents, e.req = sl.st, sl.residents, sl.req
        self.cur = sl
        return sl

    # ------------------------------------------------------------------ request lifecycle
    def reset(self, s: int) -> None:
        """U22 of slot s only (zeroes this slot's residents, new RequestState)."""
        if self.slots[s].busy:
            raise RuntimeError(f"slot {s} busy: release() first")
        sl = self._bind(s)
        self.e.start_request()
        sl.req, sl.busy = self.e.req, True

    def prefill(self, s: int, ids: list[int]):
        sl = self._bind(s)
        if not sl.busy:
            raise RuntimeError(f"slot {s}: reset() first")
        return self.e.prefill(ids)

    def admit(self, s: int, ids: list[int]):
        """start_request on slot s + prefill -> f32 logits of the last prompt row (token 1 is picked from them)."""
        self.reset(s)
        return self.prefill(s, ids)

    def step(self, active_slots, tokens, on_row=None) -> dict:
        """One B=1 decode per active slot, in ascending slot order; slot s decodes tokens[i] at its own position. on_row(slot, logits) runs right after each
        slot's decode (the caller picks / timestamps there). If a decode raises, `running` names the slot and the later slots of this step did not run."""
        active_slots, tokens = list(active_slots), list(tokens)
        if len(active_slots) != len(tokens):
            raise ValueError(f"{len(active_slots)} slots vs {len(tokens)} tokens")
        if any(b <= a for a, b in zip(active_slots, active_slots[1:])):
            raise ValueError(f"active slots {active_slots} not strictly ascending")
        out = {}
        for s, tok in zip(active_slots, tokens):
            self.running = s
            sl = self._bind(s)
            if not sl.busy or sl.req is None or sl.req.pos == 0:
                raise RuntimeError(f"slot {s} has no prefilled request")
            lg = self.e.decode(int(tok), sl.req.pos)
            if on_row is not None:
                on_row(s, lg)
            out[s] = lg
        self.running = None
        return out

    def release(self, s: int) -> None:
        sl = self.slots[s]
        sl.req, sl.busy = None, False
        if self.cur is sl:
            self.e.req = None

    # ------------------------------------------------------------------ bookkeeping
    def busy(self) -> list[int]:
        return [sl.index for sl in self.slots if sl.busy]

    def slot_bytes(self, s: int) -> dict:
        """Resident.nbytes (logical host bytes, engine.py:132-143) of slot s by group."""
        st, g = self.slots[s].st, {}
        for k in STATE_GROUPS:
            v = st.get(k)
            if isinstance(v, dict):
                g[k] = sum(r.nbytes for x in v.values() for r in (x if isinstance(x, tuple) else (x,)))
            else:
                g[k] = v.nbytes if v is not None else 0
        return g


# ---------------------------------------------------------------------------------------------------------------- NPU check (R-B3 / R-B5a analogue)
def _sha(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def run_scenario(be: BatchEngine, torch, prompts: list[list[int]], steps: int, inject: str | None, topk: int = 64) -> list[dict]:
    """Admit prompts[j] on slot j (serial prefill), then `steps` steps with every slot active, greedy = first index of topk (run_model.run_greedy,
    run_model.py:461-471). Returns per slot {tokens, npu_top_val, npu_top_idx} in run_model's greedy record format. inject (fault, expected to be caught):
    swap_req = slots 0 / 1 exchange n-gram history + PLE conv state after prefill; swap_st = slots 0 / 1 exchange their resident sets after prefill."""
    R = len(prompts)
    for s in be.busy():
        be.release(s)
    recs = [{"tokens": [], "tv": [], "ti": []} for _ in range(R)]

    def take(s, lg):
        tv, ti = torch.topk(lg, topk)
        recs[s]["tokens"].append(int(ti[0]))
        recs[s]["tv"].append(tv.clone())
        recs[s]["ti"].append(ti.to(torch.int32))

    a, b = be.slots[0], be.slots[min(1, R - 1)]
    try:
        for s, ids in enumerate(prompts):
            take(s, be.admit(s, ids))
        be._bind(0)  # write back the last admitted slot's RequestState before touching slot fields directly
        if inject == "swap_req":
            a.req.ngram, b.req.ngram = b.req.ngram, a.req.ngram
            a.req.ple_state, b.req.ple_state = b.req.ple_state, a.req.ple_state
        elif inject == "swap_st":
            a.st, b.st, a.residents, b.residents = b.st, a.st, b.residents, a.residents
        for _ in range(steps):
            be.step(range(R), [recs[s]["tokens"][-1] for s in range(R)], on_row=take)
    finally:
        if inject == "swap_st":
            a.st, b.st, a.residents, b.residents = b.st, a.st, b.residents, a.residents
        be._bind(0)
        for s in be.busy():
            be.release(s)
    return [{"tokens": torch.tensor(r["tokens"], dtype=torch.int64), "npu_top_val": torch.stack(r["tv"]), "npu_top_idx": torch.stack(r["ti"])} for r in recs]


def check_main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DEC-090 alternative B NPU check: each slot's greedy tokens / top-64 logits vs the sealed B=1 run_model greedy files")
    ap.add_argument("--input", default="S0,L0:4601", help="NAME or NAME:LEN list, one slot each (same labels as run_model --mode greedy)")
    ap.add_argument("--decode-steps", type=int, default=7)
    ap.add_argument("--inject", default="", help="comma list of swap_req, swap_st: extra scenarios that MUST mismatch (R-B4 analogue)")
    ap.add_argument("--ref-dir", required=True, help="run_model --mode greedy --runs 2 out dir (cold_<label>.pt, hot_<label>.pt)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--inputs-dir", default="/root/ksh/handoff/serving/task103/inputs")
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default="/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ensure", action="store_true")
    ap.add_argument("--failure-dir", default="/root/ksh/handoff/serving/task107/out/compile_failures/batchB_check")
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        print("SETUP ERROR: FURIOSA_TORCH_PROFILE must be 'warn' before the furiosa import (KN-013)", file=sys.stderr)
        return 2
    injects = [x for x in a.inject.split(",") if x]
    if any(x not in ("swap_req", "swap_st") for x in injects):
        print(f"SETUP ERROR: --inject {a.inject!r}", file=sys.stderr)
        return 2
    sys.path.insert(0, os.path.join(a.code_root, "engine"))
    import run_model as rm  # noqa: E402 - sealed engine code of --code-root

    eng = rm.eng
    seqs = {}
    try:
        for spec in [x for x in a.input.split(",") if x]:
            base, _, ln = spec.partition(":")
            ids = rm.load_ids(a.inputs_dir, base)
            plen = int(ln) if ln else len(ids)
            rm.check_limit(plen + a.decode_steps)
            seqs[f"{base}_p{plen}" if ln else base] = ids[:plen]  # run_model.run_greedy label rule (run_model.py:445)
    except rm.SetupError as ex:
        print(f"SETUP ERROR: {ex}", file=sys.stderr)
        return 2
    labels = list(seqs)
    if len(labels) < 2 and injects:
        print("SETUP ERROR: --inject needs >= 2 inputs", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    meta = os.path.join(a.out_dir, "check.json")
    if os.path.exists(meta):
        print(f"SETUP ERROR: {meta} exists", file=sys.stderr)
        return 2
    here = os.path.abspath(__file__)
    doc = {"format": "qwen4_batchB_check_v1", "utc": rm.utc(), "argv": sys.argv, "labels": labels, "decode_steps": a.decode_steps,
           "levers": {k: os.environ[k] for k in sorted(os.environ) if k.startswith(("T105_", "T106_"))},
           "engine_py_sha256": _sha(os.path.join(a.code_root, "engine", "engine.py")), "batch_engine_sha256": _sha(here),
           "ref": {lb: {t: _sha(os.path.join(a.ref_dir, f"{t}_{lb}.pt")) for t in ("cold", "hot")} for lb in labels},
           "rule": "every slot of every non-inject scenario byte-identical to ref cold AND hot (same programs: bit identity expected); every inject scenario mismatching",
           "scenarios": [], "status": "running"}

    def flush():
        tmp = meta + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, default=str)
        os.replace(tmp, meta)

    flush()
    rt = eng.Runtime(False, code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir, threads=a.threads,
                     log_path=os.path.join(a.out_dir, "run_log.jsonl"))
    torch, rc = rt.torch, 0
    e = eng.Engine(rt, list(range(eng.S.NUM_LAYERS)), a.sdk_layout, a.snapshot)
    try:
        e.load()
        be = BatchEngine(e, len(labels))
        doc["slots"] = {"count": len(labels), "bytes_per_slot": be.slot_bytes(0), "lever_state": dict(rt.lev)}
        flush()
        refs = {lb: {t: torch.load(os.path.join(a.ref_dir, f"{t}_{lb}.pt")) for t in ("cold", "hot")} for lb in labels}
        plan = [("order", labels, None), ("reversed", labels[::-1], None)] + [(f"inject_{x}", labels, x) for x in injects]
        for name, order, inj in plan:
            t0 = time.perf_counter()
            outs = run_scenario(be, torch, [seqs[lb] for lb in order], a.decode_steps, inj)
            res = {}
            for s, (lb, out) in enumerate(zip(order, outs)):
                fn = f"{name}_{lb}.pt"
                torch.save(out, os.path.join(a.out_dir, fn))
                ref = refs[lb]["cold"]
                first = {k: v[:1] for k, v in out.items()}
                res[lb] = {"slot": s, "file": fn, "tokens": out["tokens"].tolist(), "tokens_sha256": rm.ids_sha(out["tokens"].tolist()),
                           "eq_ref_cold": rm.bytes_equal(out, refs[lb]["cold"]), "eq_ref_hot": rm.bytes_equal(out, refs[lb]["hot"]),
                           "prefill_eq_ref_cold": rm.bytes_equal(first, {k: v[:1] for k, v in ref.items()})}  # R-B3 analogue: token 1 + prefill top-64
            same = all(r["eq_ref_cold"] and r["eq_ref_hot"] for r in res.values())
            ok = (not same) if inj else same
            rc |= 0 if ok else 1
            doc["scenarios"].append({"scenario": name, "inject": inj, "expect": "mismatch" if inj else "identical", "pass": ok, "results": res,
                                     "seconds": round(time.perf_counter() - t0, 3), "compile_fail": len(rt.new_failure_entries()) + rt.exceptions})
            flush()
            print(json.dumps({"scenario": name, "pass": ok, "identical": same}), flush=True)
        doc["status"] = "PASS" if rc == 0 else "FAIL"
    except BaseException as ex:  # noqa: BLE001 - recorded, rc 1
        doc["status"], rc = "ERROR", 1
        doc["error"] = f"{type(ex).__name__}: {str(ex)[:2000]}"
        doc["traceback"] = traceback.format_exc()[-6000:]
        print(doc["error"], file=sys.stderr, flush=True)
    finally:
        doc["compile_fail"] = len(rt.new_failure_entries()) + rt.exceptions
        doc["rss_peak_gib"] = rt.rss_gib()
        doc["end_utc"] = rm.utc()
        flush()
        e.close()
        rt.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(check_main())
