#!/usr/bin/env python3
# Run (server, conductor-submitted through run_s2_pair.sh; ONE process = ONE arm (B) = ONE cell; arm A is the sealed serve_bench b1 process of TASK-170 (b)):
#   FURIOSA_TORCH_PROFILE=warn (set BEFORE python starts, KN-013) + on14 levers: see run_s2_pair.sh, which builds the command line.
#   OFF reference (MODE=greedy-check): --mtp off (V2 n=1 every round, no MTP layer) -> s2.jsonl -> s2_stats.py record-off -> out/s2_off_tokens.json.
#   CPU pipeline test: --fake (no torch, no furiosa; sleep-based model).  Tiny simulator path on the server (job --npu none): --dry-cpu (Runtime(simulate=True), layers 0 and 3).
"""TASK-172 slice 2, PREREG_slice2.md S2-T: live MTP K=1 speculative decode (arm B) end to end against the sealed b1 TPOT (arm A, serve_bench).

Arm B process: V2Model(mtp='live', gdn='u5v', merged) serves --n-req requests of ONE cell (ENTRY@1: A0 dense 1K, B0 sparse 4K, a class letter H = the 14 chat prompts, round robin by
arrival exactly as serve_bench.run_cell: warm-up w -> inputs[w % n], measured arrival i -> inputs[i % n]). Per request the engine itself generates (no teacher forcing): start_request ->
prefill (sealed chunks + MTP prompt fill, first_draft=False so that g0 is timestamped BEFORE the first draft) -> t_tok1 = perf_counter_ns right after g0 is a host int -> first draft
(MtpLayer.draft of row L-1 = (hc39[L-1], g0), the same call V2Model.prefill makes; inside the TPOT window) -> rounds: t0 = last confirmed token, d1 = V2Model.PENDING (the engine's own
draft) while >= 2 tokens remain, d1 = None (n=1) for the last token; EOS is IGNORED (V2Model ignore_eos=True) and the request runs to exactly --out-len confirmed tokens (DEC-089 section 3,
same as arm A --out-len). The model decides n (H.round_plan) and the commit (V2Model.verify_round, force_accept never used); an MTP update (hole fill + next draft) follows every committed
round unless the request ends there (remaining <= 2 before the round: remaining_after = 0).
Token times: every token of a round carries the round's t_verify_done_ns (perf_counter_ns after pick + commit = the tokens are host ints; the MTP update of that round is NOT in it and
therefore falls into the interval of the next round), g0 carries t_tok1. TPOT_i = (t_tokN - t_tok1) / (N - 1), TTFT_i = t_tok1 - t_arr (t_arr taken right before start_request, like
serve_bench.serve: reset + prefill + pick). Both are RE-computed by s2_stats.py from the round records.
--mtp off: the OFF arm (V2Model mtp='off', n=1 every round, d1 None): tokens = the reference every live request must equal (R-M1, PREREG S2-T "정확성 검증 전제"); the same driver.
--max-rounds R: stop each request after R rounds (the 4-round short run of KN-025; refused together with the measurement script).
Records, one directory per process <out-root>/<process-tag>/s2.jsonl, every line flushed at once: header (t_ns + perf_ns, args, shas, levers, inputs, off_ref), load, cell_start, round
(req_id, warmup, i, p0, n, remaining, committed_accept, accepted, tokens, a0, a1, t_start_ns, t_verify_done_ns, t_done_ns, mtp{draft_ns, hole_ns, hole_row, row, skipped}), request
(tokens, t_tok_ns, t_arr_ns, ttft_ns, tpot_ns, first_token, failure), abort, error, cell_end, end (run_status, V2Model.counters verbatim incl. counters['mtp'], compile_state, shapes =
KN-025 enumerate_shapes_v2 vs Kern.ok > 0). header / end carry t_ns like serve_bench so longjob_check.py --arm-wall reads this file too.
Exit: 0 every request ok, 1 request failure / abort / run error, 2 setup error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e3_bench as E3  # noqa: E402 - Recorder, read_levers, shas, ON14 (stdlib only; the same frozen helpers as the slice-1 arm B)

FORMAT = "t172_s2_bench_v1"
OFF_FORMAT = "t172_s2_off_tokens_v1"
SetupError, Recorder, pc, stamp, file_sha, ids_sha, proc_mem = E3.SetupError, E3.Recorder, E3.pc, E3.stamp, E3.file_sha, E3.ids_sha, E3.proc_mem
SEALED_ENGINE_SHA256 = E3.SEALED_ENGINE_SHA256
SERVER_TASK = E3.SERVER_TASK
CODE_FILES = (("engine", ("engine.py", "mtp_v2_host.py", "mtp_v2_engine.py", "mtp_v2_model.py", "mtp_v2_mtp.py", "mtp_v2_shapes.py")),
              ("kernels", ("v2_units.py", "v2_groups.py", "u5v.py", "mtp_units.py")))


# ------------------------------------------------------------------------------------------------------ arguments
def parse(argv):
    server = os.path.isdir(SERVER_TASK)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cell", required=True, help="ENTRY@1: A0 / B0 (one input) or a class letter (H = the chat-14 inputs, round robin); B = 1")
    ap.add_argument("--mtp", default="live", choices=["live", "off"], help="live = the measured arm; off = the V2 n=1 reference (tokens every live request must equal)")
    ap.add_argument("--off-ref", default=None, help="out/s2_off_tokens.json (s2_stats.py record-off): required for --mtp live unless --fake without a file")
    ap.add_argument("--input-set", default="/root/ksh/handoff/serving/task107/inputs,/root/ksh/handoff/serving/task103/inputs", help="comma list of directories with inputs_<letter>.json")
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--n-req", default="rule", help="'rule' = 20 measured (DEC-089 section 3, as arm A: max(20, 4C), C = 1) or an integer")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-rounds", type=int, default=0, help="> 0: the 4-round short run (KN-025); never in a measurement")
    ap.add_argument("--process-tag", default=None)
    ap.add_argument("--out-root", default=os.path.join(HERE, "out", "s2_bench"))
    ap.add_argument("--levers-env", default=None)
    ap.add_argument("--ensure", action="store_true", help="compile cache ensure=True: a miss fails the request (measurement)")
    ap.add_argument("--code-root", default=os.path.join(SERVER_TASK, "code") if server else os.path.normpath(os.path.join(HERE, "..", "..", "..", "serving", "qwen4_port")))
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default=None, help="default engine/run_model.py SNAPSHOT")
    ap.add_argument("--cache-dir", default="/root/ksh/cache/t172/fc/s2")
    ap.add_argument("--failure-dir", default=os.path.join(HERE, "out", "compile_failures", "s2_bench"))
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--variant", default="r", choices=["r", "s"], help="M_GDN_B2c variant (r = U7~cs, the judged one)")
    ap.add_argument("--gdn", default="u5v", choices=["u5x2", "u5v"], help="V2 GDN mode: u5v = the V2(u5v) verify path of this slice (PREREG_U5V)")
    ap.add_argument("--mtp-merged", type=int, default=1, choices=[0, 1], help="MtpLayer merged groups (R1; 0 = the unmerged fallback)")
    ap.add_argument("--mtp-chain", default="host", choices=["host", "dev"])
    ap.add_argument("--max-consec-fail", type=int, default=5)
    ap.add_argument("--dry-cpu", action="store_true", help="Runtime(simulate=True), layers 0 and 3, prompts cut to --dry-prompt-len: the SAME code on the CPU host simulator (FAIL-036); never a measurement")
    ap.add_argument("--dry-prompt-len", type=int, default=48)
    ap.add_argument("--fake", action="store_true", help="sleep-based FakeModel + synthetic inputs (CPU pipeline test, no torch), never a measurement")
    ap.add_argument("--fake-round-ms", type=float, default=3.0)
    ap.add_argument("--fake-draft-ms", type=float, default=0.4)
    ap.add_argument("--fake-hole-ms", type=float, default=0.2)
    ap.add_argument("--fake-miss-every", type=int, default=5, help="--fake: every N-th draft is wrong (acceptance about 1 - 1/N)")
    ap.add_argument("--fake-prompt-len", type=int, default=64)
    a = ap.parse_args(argv)
    ent, _, c = a.cell.partition("@")
    if not ent or not ent[0].isalpha() or c != "1":
        ap.error(f"--cell {a.cell!r}: ENTRY@1 (one request in flight, B=1)")
    a.entry = ent
    a.n_req_val = 20 if a.n_req == "rule" else int(a.n_req)
    if a.n_req_val < 1 or a.out_len < 3 or a.warmup < 0:
        ap.error("--n-req >= 1, --out-len >= 3, --warmup >= 0")
    if a.mtp == "live" and not a.off_ref and not a.fake:
        ap.error("--mtp live needs --off-ref (the V2 n=1 reference tokens, R-M1)")
    if a.fake and a.dry_cpu:
        ap.error("--fake and --dry-cpu are exclusive")
    a.process_tag = a.process_tag or f"s2b_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}"
    a.out_dir = os.path.join(a.out_root, a.process_tag)
    a.input_dirs = [d for d in a.input_set.split(",") if d]
    return a


# ------------------------------------------------------------------------------------------------------ inputs and the off reference
def resolve_inputs(rm, a) -> list[dict]:
    """The inputs of the cell in serve_bench.resolve_entry order: a class letter -> every inputs of that class (H0, H1, ... by index), else the one named input. check_limit on every
    one (rows = prompt + out_len - 1). --dry-cpu cuts the prompts to --dry-prompt-len ids (the tiny simulator path)."""
    letter = a.entry[0]
    path = next((os.path.join(d, f"inputs_{letter}.json") for d in a.input_dirs if os.path.exists(os.path.join(d, f"inputs_{letter}.json"))), None)
    if path is None:
        raise SetupError(f"inputs_{letter}.json not in any of {a.input_dirs}")
    if len(a.entry) == 1:
        with open(path, encoding="utf-8") as f:
            names = sorted((s["name"] for s in json.load(f)["sequences"] if s["name"][0] == a.entry and s["name"][1:].isdigit()), key=lambda n: int(n[1:]))
        if not names:
            raise SetupError(f"no inputs of class {a.entry} in {path}")
    else:
        names = [a.entry]
    out = []
    for nm in names:
        ids = rm.load_ids(os.path.dirname(path), nm)
        if a.dry_cpu:
            ids = ids[:a.dry_prompt_len]
        rm.check_limit(len(ids) + a.out_len - 1)
        out.append({"name": nm, "ids": ids, "prompt_len": len(ids), "ids_sha256": ids_sha(ids), "file": path})
    return out


def load_off_ref(a, inputs: list[dict]) -> tuple[dict, str]:
    """{input name: tokens} of this cell from the off reference file; every input of the cell must be in it with the same prompt length / ids sha / out_len."""
    with open(a.off_ref, encoding="utf-8") as f:
        doc = json.load(f)
    cell = (doc.get("cells") or {}).get(a.cell)
    if doc.get("format") != OFF_FORMAT or cell is None:
        raise SetupError(f"{a.off_ref}: not a {OFF_FORMAT} file with cell {a.cell}")
    if cell["out_len"] != a.out_len:
        raise SetupError(f"{a.off_ref}: cell {a.cell} out_len {cell['out_len']} != --out-len {a.out_len}")
    ref = {}
    for inp in inputs:
        e = (cell["inputs"] or {}).get(inp["name"])
        if e is None or (e["prompt_len"], e["ids_sha256"]) != (inp["prompt_len"], inp["ids_sha256"]):
            raise SetupError(f"{a.off_ref}: input {inp['name']} missing or its length / ids sha differ (stored {e and (e['prompt_len'], e['ids_sha256'][:12])}, here {inp['prompt_len']} {inp['ids_sha256'][:12]})")
        toks = [int(t) for t in e["tokens"]]
        if len(toks) != a.out_len or ids_sha(toks) != e["tokens_sha256"]:
            raise SetupError(f"{a.off_ref}: input {inp['name']} tokens: {len(toks)} != out_len {a.out_len} or sha mismatch")
        ref[inp["name"]] = toks
    return ref, file_sha(a.off_ref)


# ------------------------------------------------------------------------------------------------------ fake model (pipeline test only)
class FakeModel:
    """Contract of V2Model(mtp=...) used by this driver, with sleeps. Token at position p + 1 = nxt(token at p, p): OFF and LIVE produce the same tokens by construction (never evidence)."""
    fake = True
    PENDING = "PENDING"

    def __init__(self, a, mtp: str):
        import mtp_v2_host as H  # noqa: PLC0415 - sealed engine.py only, no torch / furiosa
        self.a, self.H, self.mtp_mode, self.layers = a, H, mtp, (0, 3)
        self._pending, self._pos, self.nd = None, None, 0
        self.counters = {"nonfinite_rows": 0, "commits": {"accepted": 0, "rejected": 0}, "pair_calls": {"n1": 0, "n2": 0}, "u5v_calls": 0, "u5_calls": 0, "core_join_calls": 0,
                         "model": {"rounds_n1": 0, "rounds_n2": 0, "prefills": 0, "d1_dropped_plan": 0},
                         "mtp": {"mtp_draft_calls": 0, "hole_fills": 0, "mtp_fill_rows": 0, "rope_off_violations": 0, "nonfinite_draft_rows": 0, "mtp_eos_stops": 0}}

    @staticmethod
    def nxt(t: int, p: int) -> int:
        return (t * 7919 + p * 104729 + 13) % 248000

    def load(self):
        time.sleep(0.05)

    def start_request(self):
        time.sleep(0.002)
        self._pending, self._pos = None, None

    def prefill(self, ids, first_draft=True):
        time.sleep(0.01)
        self._pos = len(ids)
        self.counters["model"]["prefills"] += 1
        if self.mtp_mode != "off":
            self.counters["mtp"]["mtp_fill_rows"] += len(ids) - 1
        return self.nxt(ids[-1], len(ids) - 1)

    def _draft(self, tok: int, pos: int, row: int) -> int:
        time.sleep(self.a.fake_draft_ms * 1e-3)
        self.nd += 1
        self.counters["mtp"]["mtp_draft_calls"] += 1
        d = self.nxt(tok, pos)
        return d + 1 if self.a.fake_miss_every and self.nd % self.a.fake_miss_every == 0 else d

    def first_draft(self, ids, g0):
        self._pending = (self._draft(g0, len(ids), len(ids) - 1), len(ids), g0, len(ids) - 1)

    def verify_round(self, t0, d1, p0, force_accept=False, *, draft_next=True, remaining_after=None):
        pend, self._pending = self._pending, None
        if d1 is self.PENDING:
            if pend is None or pend[1] != p0 or pend[2] != t0:
                raise RuntimeError(f"fake: no pending draft for t0={t0} p0={p0}")
            d1 = pend[0]
        if p0 != self._pos:
            raise RuntimeError(f"fake position {p0} != {self._pos}")
        n, _ = self.H.round_plan(p0, 2 if d1 is not None else 1)
        if d1 is not None and n == 1:
            self.counters["model"]["d1_dropped_plan"] += 1
        time.sleep(self.a.fake_round_ms * 1e-3)
        a0 = self.nxt(t0, p0)
        a1 = self.nxt(a0, p0 + 1) if n == 2 else None
        accepted = n == 2 and d1 == a0
        tokens = [d1, a1] if accepted else [a0]
        self.counters["commits"]["accepted" if accepted else "rejected"] += 1
        self.counters["pair_calls"][f"n{n}"] += 1
        self.counters["model"][f"rounds_n{n}"] += 1
        self._pos = p0 + len(tokens)
        t_ver = pc()
        r = {"n": n, "regime": "dense", "accepted": accepted, "match": accepted, "committed_accept": accepted, "tokens": tokens, "argmax": [a0, a1], "p_next": self._pos,
             "t_done_ns": t_ver, "t_verify_done_ns": t_ver, "eos_in_tokens": False, "eos_stop": False}
        if self.mtp_mode != "off":
            more = draft_next and (remaining_after is None or remaining_after > 0)
            out = {"draft": None, "row": None, "hole_row": None, "draft_ns": 0, "hole_ns": 0, "skipped": not more}
            if more:
                if accepted:
                    h0 = pc()
                    time.sleep(self.a.fake_hole_ms * 1e-3)
                    self.counters["mtp"]["hole_fills"] += 1
                    out.update(hole_row=p0, hole_ns=pc() - h0)
                d0 = pc()
                d = self._draft(tokens[-1], self._pos, self._pos - 1)
                out.update(draft=d, row=p0 + 1 if accepted else p0, draft_ns=pc() - d0)
                self._pending = (d, self._pos, tokens[-1], out["row"])
            r["mtp"] = out
            r["t_done_ns"] = pc()
        return r

    def close(self):
        pass


def first_draft(vm, ids: list[int], g0: int) -> None:
    """The first draft of a request, made AFTER g0 was timestamped: exactly the call V2Model.prefill(first_draft=True) makes (mtp_v2_model.py prefill), split out so that t_tok1 does not
    contain it (PREREG S2-T: the first draft sits inside the TPOT window, MTP prompt fill inside TTFT)."""
    if getattr(vm, "fake", False):
        vm.first_draft(ids, g0)
        return
    if not hasattr(vm, "_pending") or getattr(vm, "mtp", None) is None:
        raise SetupError("V2Model has no _pending / mtp: the engine's first-draft contract changed")
    d = vm.mtp.draft(len(ids) - 1, vm.mtp.last_hc, g0, src={"prefill_row": len(ids) - 1, "token": "g0"})
    vm._pending = (d.token, len(ids), g0, len(ids) - 1)


# ------------------------------------------------------------------------------------------------------ one request
def serve(a, vm, pending, rec: Recorder, inp: dict, ref: list[int] | None, req_id: str, warmup: bool, info: dict) -> dict:
    """One request to exactly --out-len confirmed tokens (or --max-rounds rounds). Every round line is written at once; the request line carries tokens and token times."""
    live, n_target, ids = a.mtp == "live", a.out_len, inp["ids"]
    out = {"req_id": req_id, "warmup": warmup, "cell": a.cell, "input": inp["name"], "prompt_len": len(ids), "ids_sha256": inp["ids_sha256"], "out_len": n_target,
           "mtp": a.mtp, "tokens": None, "t_tok_ns": None, "t_arr_ns": None, "first_token": None, "t_first_ns": None, "ttft_ns": None, "tpot_ns": None, "rounds": 0,
           "off_equal": None, "first_diff": None, "failure": None}
    try:
        out["t_arr_ns"] = t_arr = pc()
        vm.start_request()
        g0 = int(vm.prefill(ids, first_draft=False))
        t_first = pc()  # g0 is a host int
        toks, t_tok = [g0], [t_first]
        out["first_token"], out["t_first_ns"] = g0, t_first
        p = len(ids)  # position of toks[-1]
        if live:
            first_draft(vm, ids, g0)
        i = 0
        while len(toks) < n_target and not (a.max_rounds and i >= a.max_rounds):
            remaining = n_target - len(toks)
            ts = pc()
            if live:
                r = vm.verify_round(toks[-1], pending if remaining >= 2 else None, p, remaining_after=0 if remaining <= 2 else None)
            else:
                r = vm.verify_round(toks[-1], None, p)
            n = int(r["n"])
            tk = [int(t) for t in r["tokens"]]
            if len(tk) > remaining:
                raise RuntimeError(f"round {i}: {len(tk)} committed tokens > {remaining} remaining (the planner must never overshoot)")
            t_ver = int(r.get("t_verify_done_ns", r["t_done_ns"]))
            m = r.get("mtp") or {}
            rec.put("round", req_id=req_id, warmup=warmup, i=i, p0=p, n=n, remaining=remaining, committed_accept=bool(r["committed_accept"]), accepted=bool(r["accepted"]),
                    tokens=tk, a0=int(r["argmax"][0]), a1=None if r["argmax"][1] is None else int(r["argmax"][1]), p_next=int(r["p_next"]), t_start_ns=ts, t_verify_done_ns=t_ver,
                    t_done_ns=int(r["t_done_ns"]), eos_in_tokens=bool(r.get("eos_in_tokens")),
                    mtp={"draft_ns": m.get("draft_ns"), "hole_ns": m.get("hole_ns"), "hole_row": m.get("hole_row"), "row": m.get("row"), "skipped": m.get("skipped")} if live else None)
            if int(r["p_next"]) != p + len(tk):
                raise RuntimeError(f"round {i}: p_next {r['p_next']} != p0 {p} + {len(tk)} committed")
            toks += tk
            t_tok += [t_ver] * len(tk)
            p, i = int(r["p_next"]), i + 1
            info["rounds"] += 1
        out["rounds"] = i
        out["tokens"], out["t_tok_ns"] = toks, t_tok
        out["ttft_ns"] = t_first - t_arr
        if len(toks) > 1:
            out["tpot_ns"] = (t_tok[-1] - t_tok[0]) / (len(toks) - 1)
        if not a.max_rounds and len(toks) != n_target:
            raise RuntimeError(f"request ended with {len(toks)} tokens != out_len {n_target}")
        if ref is not None:
            k = min(len(toks), len(ref))
            fd = next((j for j in range(k) if toks[j] != ref[j]), None)
            out["first_diff"], out["off_equal"] = fd, fd is None and (a.max_rounds > 0 or len(toks) == len(ref))
    except Exception as ex:  # noqa: BLE001 - per-request failure, the next request starts after start_request
        out["failure"] = {"type": type(ex).__name__, "text": f"{type(ex).__name__}: {str(ex)[:2000]}", "traceback": traceback.format_exc()[-4000:]}
    out["t_end_ns"] = pc()
    rec.put("request", **out)
    return out


def shape_check(a, rt, vm, plens, p0s, rows) -> dict:
    """KN-025 table check of the realized run: enumerate_shapes_v2 over the prompt lengths, the round positions p0 and the real draft rows vs Kern.ok > 0 pairs."""
    import mtp_v2_shapes as SH  # noqa: PLC0415
    mode = "live" if a.mtp == "live" else "off"
    enum = SH.enumerate_shapes_v2(sorted(plens), sorted(p0s), rt.lev, variant=a.variant, merged=True, layers=list(vm.layers), cs_sel=rt.cs_sel, gdn=a.gdn, mtp=mode,
                                  mtp_merged=bool(a.mtp_merged), mtp_rows=sorted(rows) if mode == "live" else None)
    return SH.compare(enum, SH.compiled_pairs(rt))


def execute(a) -> int:
    if os.path.exists(a.out_dir):
        raise SetupError(f"out dir exists: {a.out_dir} (use a new --process-tag)")
    eng_dir = os.path.join(a.code_root, "engine")
    need = ["engine.py", "mtp_v2_host.py"] + ([] if a.fake else ["mtp_v2_engine.py", "mtp_v2_model.py", "mtp_v2_mtp.py", "mtp_v2_shapes.py"])
    for f in need:
        if not os.path.isfile(os.path.join(eng_dir, f)):
            raise SetupError(f"no engine/{f} under --code-root {a.code_root}")
    eng_sha = file_sha(os.path.join(eng_dir, "engine.py"))
    if eng_sha != SEALED_ENGINE_SHA256:
        raise SetupError(f"engine/engine.py sha256 {eng_sha} is not the sealed {SEALED_ENGINE_SHA256}")
    real = not a.fake
    if real and os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        raise SetupError("FURIOSA_TORCH_PROFILE must be 'warn' before the furiosa import (KN-013)")
    levers = E3.read_levers(a.levers_env) if real else {"file": None, "file_sha256": None, "effective": {}}
    sys.path.insert(0, eng_dir)
    if a.fake:
        ids0 = [(k * 7919 + 13) % 248000 for k in range(a.fake_prompt_len)]
        if len(a.entry) == 1:
            inputs = [{"name": f"{a.entry}{j}", "ids": [(t + 97 * j) % 248000 for t in ids0], "prompt_len": len(ids0), "file": "fake"} for j in range(14)]
        else:
            inputs = [{"name": a.entry, "ids": ids0, "prompt_len": len(ids0), "file": "fake"}]
        for x in inputs:
            x["ids_sha256"] = ids_sha(x["ids"])
        rm = None
    else:
        import run_model as rm  # noqa: PLC0415 - no torch / furiosa at import
        inputs = resolve_inputs(rm, a)
    ref_by_input, off_sha = None, None
    if a.mtp == "live" and a.off_ref:
        ref_by_input, off_sha = load_off_ref(a, inputs)
    os.makedirs(a.out_dir)
    rec = Recorder(os.path.join(a.out_dir, "s2.jsonl"))
    shas = {f"{d}/{k}": file_sha(os.path.join(a.code_root, d, k)) for d, ks in CODE_FILES for k in ks}
    shas.update({"s2_bench.py": file_sha(os.path.abspath(__file__)), "e3_bench.py": file_sha(E3.__file__), "off_ref": off_sha})
    rec.put("header", format=FORMAT, dry=bool(a.fake or a.dry_cpu), fake=a.fake, dry_cpu=a.dry_cpu, process_tag=a.process_tag, cell=a.cell, out_len=a.out_len, n_req=a.n_req_val,
            warmup=a.warmup, max_rounds=a.max_rounds, variant=a.variant, gdn=a.gdn, mtp=a.mtp, mtp_merged=bool(a.mtp_merged), mtp_chain=a.mtp_chain, ensure=a.ensure,
            inputs=[{k: v for k, v in x.items() if k != "ids"} for x in inputs], off_ref={"file": a.off_ref, "sha256": off_sha}, levers=levers, sha256=shas,
            args={k: v for k, v in vars(a).items() if k not in ("input_dirs",)}, env={k: v for k, v in sorted(os.environ.items()) if k.startswith(("FURIOSA", "OMP_", "MKL_", "T105_", "T106_"))},
            **stamp())
    rc, status, vm, rt, info = 1, "running", None, None, {"rounds": 0}
    fails, streak = 0, 0
    plens, p0s, rows = set(), set(), set()
    try:
        t0 = pc()
        if a.fake:
            vm, pending = FakeModel(a, a.mtp), FakeModel.PENDING
            comp = lambda: {"cache_files": None, "new_failure_entries": 0, "engine_exceptions": 0}  # noqa: E731
        else:
            import engine as eng  # noqa: PLC0415
            os.makedirs(a.failure_dir, exist_ok=True)
            rt = eng.Runtime(bool(a.dry_cpu), code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir, threads=a.threads, log_path=None)
            import mtp_v2_model as v2m  # noqa: PLC0415 - after the Runtime (the profile guard refuses a process that imported furiosa earlier)
            vm = v2m.V2Model(rt, a.sdk_layout, a.snapshot or rm.SNAPSHOT, variant=a.variant, merged=True, gdn=a.gdn, layers=(0, 3) if a.dry_cpu else None, mtp=a.mtp,
                             mtp_merged=bool(a.mtp_merged), mtp_chain=a.mtp_chain, mtp_log=False, ignore_eos=True)
            pending = v2m.PENDING
            comp = lambda: {"cache_files": None if rt.simulate else rt.ru.count_files(a.cache_dir), "new_failure_entries": len(rt.new_failure_entries()),  # noqa: E731
                            "engine_exceptions": rt.exceptions}
        vm.load()
        rec.put("load", seconds=(pc() - t0) / 1e9, mem=proc_mem(), compile_state=comp(), rss_hwm_gib=None if rt is None else rt.rss_gib())
        reqs = [(f"w{j}", True, inputs[j % len(inputs)]) for j in range(a.warmup)] + [(f"r{j}", False, inputs[j % len(inputs)]) for j in range(a.n_req_val)]
        rec.put("cell_start", cell=a.cell, planned_requests=a.n_req_val, warmup=a.warmup, compile_state=comp(), load1=os.getloadavg()[0], **stamp())
        for rid, wu, inp in reqs:
            out = serve(a, vm, pending, rec, inp, None if ref_by_input is None else ref_by_input[inp["name"]], rid, wu, info)
            if rt is not None:
                rt.phases.clear()
            plens.add(inp["prompt_len"])
            if out["failure"] is None:
                streak = 0
                continue
            fails += 1
            streak += 1
            print(f"FAILED request {rid}: {out['failure']['text'][:300]}", file=sys.stderr, flush=True)
            if a.max_consec_fail and streak >= a.max_consec_fail:
                rec.put("abort", reason="consecutive_failures", n=streak, req_id=rid, **stamp())
                status = "CONSECUTIVE_FAILURES"
                break
        rec.put("cell_end", cell=a.cell, compile_state=comp(), load1=os.getloadavg()[0], **stamp())
        if status == "running":
            status = "OK" if not fails else "REQUEST_FAILURES"
        rc = 0 if status == "OK" else 1
    except Exception as ex:  # noqa: BLE001
        status = "FAILED"
        rec.put("error", text=f"{type(ex).__name__}: {str(ex)[:2000]}", traceback=traceback.format_exc()[-4000:], **stamp())
        print(f"FAILED: {ex}", file=sys.stderr, flush=True)
    finally:
        counters, cs, shapes = None, None, None
        try:
            counters = None if vm is None else json.loads(json.dumps(vm.counters, default=str))
            cs = None if rt is None else {"cache_files": None if rt.simulate else rt.ru.count_files(a.cache_dir), "new_failure_entries": len(rt.new_failure_entries()),
                                          "engine_exceptions": rt.exceptions}
            if rt is not None and not a.max_rounds and status in ("OK", "REQUEST_FAILURES"):  # realized positions / draft rows from the written records
                for ln in open(os.path.join(a.out_dir, "s2.jsonl"), encoding="utf-8"):
                    r = json.loads(ln)
                    if r.get("kind") == "round":
                        p0s.add(r["p0"])
                        m = r.get("mtp") or {}
                        if m.get("row") is not None:
                            rows.add(m["row"])
                rows |= {x - 1 for x in plens}
                shapes = shape_check(a, rt, vm, plens, p0s, rows)
        except Exception as ex:  # noqa: BLE001
            counters = counters or {"error": f"{type(ex).__name__}: {ex}"}
            shapes = shapes or {"error": f"{type(ex).__name__}: {str(ex)[:500]}"}
        rec.put("end", run_status=status, failed_requests=fails, rounds=info["rounds"], counters=counters, compile_state=cs, shapes=shapes, mem=proc_mem(), **stamp())
        rec.close()
        try:
            if vm is not None:
                vm.close()
            if rt is not None:
                rt.close()
        except Exception as ex:  # noqa: BLE001
            print(f"close: {ex}", file=sys.stderr, flush=True)
    return rc


def main(argv=None) -> int:
    try:
        return execute(parse(argv))
    except SetupError as ex:
        print(f"SETUP ERROR: {ex}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
