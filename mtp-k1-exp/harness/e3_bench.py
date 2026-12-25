#!/usr/bin/env python3
# Run (server, conductor-submitted through run_e3_pair.sh; ONE process = ONE arm (B) = ONE cell; arm A is the sealed serve_bench b1 process of TASK-170 (b)):
#   FURIOSA_TORCH_PROFILE=warn (set BEFORE python starts, KN-013) + on14 levers: see run_e3_pair.sh, which builds the command line.
#   record greedy (CPU, seconds, no torch): python3 e3_bench.py --record-greedy --bench <arm A serve_bench bench.jsonl> [--bench ...] --out out/e3_greedy.json
"""TASK-172 slice 1, PREREG_slice1.md section 3.2 stage 2 (E3): verify-only V2 round wall time (arm B) against the sealed b1 ITL (arm A).

Arm B process: V2Model (engine/mtp_v2_model.py, contract of VerifyModel: all 40 layers + logits, merged V2 groups, variant r) serves --n-req requests of ONE cell
(entry NAME@1: prompt = input NAME, e.g. A0@1 dense 1K, B0@1 sparse 4K). Per request: start_request -> prefill (sealed chunks) -> rounds. The rounds are TEACHER-FORCED
on the stored sealed greedy tokens g[0..out_len-1] of that prompt (--greedy file, written by --record-greedy from a sealed arm A bench.jsonl): confirmed token g[cur] at
position p0 = prompt_len + cur, oracle draft d1 = g[cur+1], round plan = mtp_v2_host.round_plan(p0, remaining) (n=2 unless the boundary 2051 / the position cap /
one remaining token say n=1), remaining = out_len - 1 - cur (tokens g[1..out_len-1] are the ones the rounds confirm; g[0] comes from the prefill, as in serve_bench.serve).
The V2 token comparison (d1 == a0, a1 == g[cur+2], g[cur+1] == a0) is RECORDED ONLY: verify_round is called with force_accept=True so the n=2 round always commits
as accepted (V2 numerics may differ from the sealed greedy, v3 section 6; PREREG 3.2 as amended). The next round starts from the stored token, never from V2's own.
dense 1K, out_len 128: 127 tokens to confirm = 63 n=2 rounds + 1 final n=1 round (planned, recorded per request).
Value RW_B (per process): median over the pooled measured requests of the interval between the completion times (t_done_ns of verify_round = the picked ids are host
ints) of two consecutive n=2 rounds, where the FIRST n=2 round of a request (its predecessor is the prefill) and the final n=1 round are left out: n=2 rounds
k = 3..63 of the 63 n=2 rounds give 61 intervals per request (>= 60). The warm-up request (--warmup, default 1) is not measured. Validity per request: counted n=2 rounds == planned
n=2 rounds and every round's n == planned n (e3_stats.py proc B judges it from the records, not from this process's say-so).
Records, one directory per process <out-root>/<process-tag>/e3.jsonl, every line written and flushed at once: header (t_ns + perf_ns, args, shas, levers, plan),
load (seconds, rss, compile_state), round (req_id, i, p0, n, plan_n, remaining, t_start_ns, t_done_ns, accepted = d1 == a0, forced, a0, a1, g_next, g_next2), request
(prefill, first-token match, planned / counted n=2 and n=1, forced-comparison counts, failure), abort (--max-consec-fail), end (run_status OK | FAILED | CONSECUTIVE_FAILURES,
V2Model.counters verbatim, compile_state). header / end carry time_ns like serve_bench so longjob_check.py --arm-wall reads the wall of this process too.
--fake: sleep-based FakeV2Model + synthetic prompt / greedy (pipeline test on CPU, never a measurement). --max-rounds R: stop each request after R rounds (the 4-round short
run of KN-025: shapes compile, nothing is measured; planned counts are capped the same way; refused together with the measurement script).
Exit: 0 every request ok, 1 request failure / abort / run error, 2 setup error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = "t172_e3_bench_v1"
GREEDY_FORMAT = "t172_e3_greedy_v1"
SEALED_ENGINE_SHA256 = "a01e4c8d8831ea15aece5a27993c6aad51f75851579edc1ccebaa1b8a90cb6bb"
SERVER_TASK = "/root/ksh/handoff/serving/task172"
ON14 = ("T105_ARGFAST", "T105_DIRECT", "T105_FASTCALL", "T105_HOSTCACHE", "T105_MERGE_AA", "T105_MERGE_AB", "T105_MERGE_GB", "T105_PHASE_LITE", "T105_RELAYOUT",
        "T105_SIGLITE", "T105_VMASK", "T106_ARGPLAN", "T106_COPY_ASYNC", "T106_CONFORM_SKIP")  # task107/on14.env
CS_SITES_ON = "U12:decode,ATT:decode"
L_OUT = 128


class SetupError(Exception):
    pass


def pc() -> int:
    return time.perf_counter_ns()


def stamp() -> dict:
    return {"t_ns": time.time_ns(), "perf_ns": pc()}


def file_sha(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()
    except OSError:
        return None


def ids_sha(ids) -> str:
    """run_model.ids_sha (judge.py): 8-byte little-endian signed per id."""
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def proc_mem() -> dict:
    v = {}
    with open("/proc/self/status", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith(("VmRSS:", "VmHWM:")):
                v[ln.split(":")[0].lower() + "_kb"] = int(ln.split()[1])
    return v


class Recorder:
    def __init__(self, path: str):
        self.f = open(path, "a", encoding="utf-8")

    def put(self, kind: str, **rec) -> None:
        self.f.write(json.dumps({"kind": kind, **rec}, ensure_ascii=False, default=str) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


# ------------------------------------------------------------------------------------------------------ record greedy (CPU, no torch)
def record_greedy(a) -> int:
    """Sealed arm A bench.jsonl (serve_bench --engine b1) -> stored greedy tokens per cell. Every non-failed request of a cell must carry the same tokens (greedy,
    one input per cell); a difference stops the step (no file written)."""
    cells: dict = {}
    srcs = []
    out_len = None
    for path in a.bench:
        recs = []
        with open(path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    recs.append(json.loads(ln))
        hdr = next((r for r in recs if r.get("kind") == "header"), None)
        end = next((r for r in recs if r.get("kind") == "end"), None)
        if hdr is None or end is None or end.get("run_status") != "OK" or (hdr.get("args") or {}).get("engine") != "b1" or bool(hdr.get("dry")) != a.dry:
            raise SetupError(f"{path}: not a finished real --engine b1 serve_bench run (header {hdr is not None}, end {end and end.get('run_status')})")
        srcs.append({"bench": os.path.abspath(path), "sha256": file_sha(path), "process_tag": hdr.get("process_tag"), "code_root": hdr["args"].get("code_root"),
                     "levers_file_sha256": ((hdr.get("env") or {}).get("levers") or {}).get("file_sha256"), "engine_py_sha256": ((hdr.get("env") or {}).get("code") or {}).get("engine_py_sha256")})
        by_cid = {c["cell_id"]: c for c in hdr.get("cells") or []}
        for r in recs:
            if r.get("kind") != "request" or r.get("failure") is not None:
                continue
            c = by_cid[r["cell_id"]]
            if c.get("C") != 1:
                raise SetupError(f"{path}: cell {c['cell_id']} has C {c.get('C')} (greedy is recorded from B=1 cells)")
            key = f"{c['entry']}@{c['C']}"
            out_len = c["out_len"] if out_len is None else out_len
            e = cells.setdefault(key, {"name": r["input"], "prompt_len": r["prompt_len"], "ids_sha256": r["input_ids_sha256"], "tokens": r["tokens"], "n_requests": 0})
            if (e["name"], e["prompt_len"], e["ids_sha256"], e["tokens"]) != (r["input"], r["prompt_len"], r["input_ids_sha256"], r["tokens"]):
                raise SetupError(f"{path}: cell {key} request {r['req_id']}: tokens / input differ from the first request (greedy must be reproducible)")
            if len(r["tokens"]) != c["out_len"]:
                raise SetupError(f"{path}: cell {key} request {r['req_id']}: {len(r['tokens'])} tokens != out_len {c['out_len']}")
            e["n_requests"] += 1
    if not cells:
        raise SetupError("no non-failed request in the given bench.jsonl files")
    for k, e in cells.items():
        e["tokens_sha256"] = ids_sha(e["tokens"])
        if e["n_requests"] < 2:
            raise SetupError(f"cell {k}: {e['n_requests']} request(s); >= 2 are needed to see the tokens repeat")
    if os.path.exists(a.out):
        raise SetupError(f"{a.out} exists (a greedy file is written once; use a new name)")
    doc = {"format": GREEDY_FORMAT, "out_len": out_len, "sources": srcs, "cells": cells,
           "rule": "tokens = serve_bench --engine b1 greedy (topk 64 first index, EOS ignored); identical in every request of the cell"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, a.out)
    print(json.dumps({"greedy_file": a.out, "sha256": file_sha(a.out), "cells": {k: {"name": e["name"], "prompt_len": e["prompt_len"], "n_requests": e["n_requests"],
                                                                                     "tokens_sha256": e["tokens_sha256"]} for k, e in cells.items()}}))
    return 0


# ------------------------------------------------------------------------------------------------------ arguments
def parse(argv):
    server = os.path.isdir(SERVER_TASK)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record-greedy", action="store_true", help="CPU step: extract the stored greedy tokens from sealed arm A bench.jsonl files (--bench, --out)")
    ap.add_argument("--dry", action="store_true", help="--record-greedy: the bench.jsonl must be a --dry-schedule run (CPU pipeline test)")
    ap.add_argument("--bench", action="append", default=[], help="--record-greedy: serve_bench bench.jsonl of a finished --engine b1 process")
    ap.add_argument("--out", default=None, help="--record-greedy: output json")
    ap.add_argument("--cell", default="A0@1", help="ENTRY@1 of this process (one cell)")
    ap.add_argument("--greedy", default=None, help="stored greedy tokens (--record-greedy output); required unless --fake")
    ap.add_argument("--input-set", default=("/root/ksh/handoff/serving/task107/inputs,/root/ksh/handoff/serving/task103/inputs"), help="comma list of directories with inputs_<letter>.json")
    ap.add_argument("--out-len", type=int, default=L_OUT)
    ap.add_argument("--n-req", default="rule", help="'rule' = max(20, 4C) = 20 (DEC-089 section 3, as arm A) or an integer")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-rounds", type=int, default=0, help="> 0: the 4-round short run (KN-025); never in a measurement")
    ap.add_argument("--process-tag", default=None)
    ap.add_argument("--out-root", default=os.path.join(HERE, "out", "e3_bench"))
    ap.add_argument("--levers-env", default=None)
    ap.add_argument("--ensure", action="store_true", help="compile cache ensure=True: a miss fails the request (measurement)")
    ap.add_argument("--code-root", default=os.path.join(SERVER_TASK, "code") if server else os.path.normpath(os.path.join(HERE, "..", "..", "..", "serving", "qwen4_port")))
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default=None, help="default engine/run_model.py SNAPSHOT")
    ap.add_argument("--cache-dir", default="/root/ksh/cache/t172/fc/e3")
    ap.add_argument("--failure-dir", default=os.path.join(HERE, "out", "compile_failures", "e3_bench"))
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--variant", default="r", choices=["r", "s"], help="M_GDN_B2c variant (r = U7~cs, the judged one)")
    ap.add_argument("--gdn", default="u5x2", choices=["u5x2", "u5v"], help="V2Model GDN mode (mtp_v2_engine.GDN_MODES): u5x2 = sealed U5 twice + core join | u5v = kernels/u5v.py "
                    "(PREREG_U5V section 3); recorded in the header, e3_stats.py keys U_B on it")
    ap.add_argument("--max-consec-fail", type=int, default=5)
    ap.add_argument("--fake", action="store_true", help="sleep-based FakeV2Model + synthetic input and greedy (CPU pipeline test)")
    ap.add_argument("--fake-round-ms", type=float, default=2.0)
    ap.add_argument("--fake-prompt-len", type=int, default=1024)
    ap.add_argument("--fake-mismatch-every", type=int, default=0, help="--fake: every N-th round the fake V2 argmax differs from the stored token (record-only path test)")
    a = ap.parse_args(argv)
    if a.record_greedy:
        if not a.bench or not a.out:
            ap.error("--record-greedy needs --bench and --out")
        return a
    ent, _, c = a.cell.partition("@")
    if not ent or not ent[0].isalpha() or c != "1":
        ap.error(f"--cell {a.cell!r}: ENTRY@1 (one request in flight, B=1)")
    a.entry = ent
    a.n_req_val = 20 if a.n_req == "rule" else int(a.n_req)
    if a.n_req_val < 1 or a.out_len < 3:
        ap.error("--n-req >= 1, --out-len >= 3")
    if not a.fake and not a.greedy:
        ap.error("--greedy is required (the stored sealed greedy tokens)")
    a.process_tag = a.process_tag or f"e3b_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}"
    a.out_dir = os.path.join(a.out_root, a.process_tag)
    a.input_dirs = [d for d in a.input_set.split(",") if d]
    return a


def read_levers(path: str | None) -> dict:
    """Same rule as serve_bench.read_levers: the file replaces every T105_ / T106_ variable; only the all-14-on set (+ CS_SITES) is accepted (the V2 shape names exist for it only)."""
    if not path:
        raise SetupError("--levers-env is required (on14.env)")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    kv = {}
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        k, sep, v = ln.partition("=")
        if not sep or not k.strip().startswith(("T105_", "T106_")):
            raise SetupError(f"--levers-env line {ln!r}: only T105_* / T106_* KEY=VALUE")
        kv[k.strip()] = v.strip().strip("'\"")
    for k in [k for k in os.environ if k.startswith(("T105_", "T106_"))]:
        del os.environ[k]
    os.environ.update(kv)
    off = [k for k in ON14 if os.environ.get(k) != "1"]
    if off or os.environ.get("T106_CS_SITES") != CS_SITES_ON:
        raise SetupError(f"on14 required: off {off}, T106_CS_SITES={os.environ.get('T106_CS_SITES')!r}")
    if os.environ.get("T105_TRACE_RUN"):
        raise SetupError("T105_TRACE_RUN is set (profiler process only)")
    return {"file": os.path.abspath(path), "file_sha256": file_sha(path), "effective": {k: os.environ[k] for k in sorted(os.environ) if k.startswith(("T105_", "T106_"))}}


# ------------------------------------------------------------------------------------------------------ fake model (pipeline test only)
class FakeV2Model:
    """Contract of V2Model with sleeps. The fake argmax equals the stored next token unless --fake-mismatch-every hits (then +1)."""
    dry = True

    def __init__(self, a, greedy: list[int]):
        self.a, self.g, self.p, self.nr = a, greedy, 0, 0
        self.counters = {"nonfinite_rows": 0, "commits": {"accepted": 0, "rejected": 0}, "pair_calls": {"n1": 0, "n2": 0}}

    def load(self):
        time.sleep(0.05)

    def start_request(self):
        time.sleep(0.002)
        self.p = 0

    def prefill(self, ids):
        time.sleep(0.01)
        self.p = len(ids)
        return self.g[0]

    def verify_round(self, t0, d1, p0, force_accept=False):
        if p0 != self.p:
            raise RuntimeError(f"fake position {p0} != {self.p}")
        t_start = pc()
        time.sleep(self.a.fake_round_ms * 1e-3)
        self.nr += 1
        n = 1 if d1 is None else 2
        cur = p0 - len(self.fake_ids)
        nxt = self.g[cur + 1] + (1 if self.a.fake_mismatch_every and self.nr % self.a.fake_mismatch_every == 0 else 0)
        nxt2 = self.g[cur + 2] if cur + 2 < len(self.g) else 0
        acc = n == 2 and d1 == nxt
        if n == 2 and (acc or force_accept):
            self.counters["commits"]["accepted"] += 1
            self.p = p0 + 2
        else:
            self.counters["commits"]["rejected"] += 1
            self.p = p0 + 1
        self.counters["pair_calls"]["n2" if n == 2 else "n1"] += 1
        return {"n": n, "accepted": acc, "tokens": [d1, nxt2] if (acc or (n == 2 and force_accept)) else [nxt], "argmax": [nxt, nxt2], "p_next": self.p, "t_done_ns": pc(), "t_start_ns": t_start}

    def close(self):
        pass


# ------------------------------------------------------------------------------------------------------ run
def resolve_input(rm, a) -> dict:
    letter = a.entry[0]
    for d in a.input_dirs:
        p = os.path.join(d, f"inputs_{letter}.json")
        if os.path.exists(p):
            ids = rm.load_ids(d, a.entry)
            rows = len(ids) + a.out_len - 1
            rm.check_limit(rows)
            return {"name": a.entry, "ids": ids, "prompt_len": len(ids), "ids_sha256": rm.ids_sha(ids), "file": p}
    raise SetupError(f"inputs_{letter}.json not in any of {a.input_dirs}")


def plan_rounds(H, p_start: int, n_conf: int, cap: int = 0) -> list[int]:
    """Planned n of every round (mtp_v2_host.round_plan, the engine's own rule) for a request whose first confirmed token g[0] sits at p_start and which must confirm
    n_conf more tokens; cap > 0 cuts the list (short run)."""
    plan, p, rem = [], p_start, n_conf
    while rem > 0 and (not cap or len(plan) < cap):
        n, _ = H.round_plan(p, rem)
        plan.append(n)
        p, rem = p + n, rem - n
    return plan


def serve(a, vm, H, rec: Recorder, ids: list[int], g: list[int], req_id: str, warmup: bool, info: dict) -> dict:
    plen, n_conf = len(ids), a.out_len - 1
    plan = plan_rounds(H, plen, n_conf, a.max_rounds)
    out = {"req_id": req_id, "warmup": warmup, "cell": a.cell, "prompt_len": plen, "planned_rounds": len(plan), "planned_n2": plan.count(2), "planned_n1": plan.count(1),
           "counted_n2": 0, "counted_n1": 0, "n_mismatch_plan": 0, "forced_cmp": {"d1_eq_a0": 0, "a1_eq_g": 0, "n2_rounds": 0}, "first_match": None, "prefill_ns": None,
           "t_start_ns": pc(), "failure": None}
    try:
        vm.start_request()
        t0 = pc()
        first = vm.prefill(ids)
        t1 = pc()
        out["prefill_ns"], out["t_prefill_done_ns"], out["first_token"], out["first_match"] = t1 - t0, t1, int(first), int(first) == g[0]
        cur, p = 0, plen  # g[cur] is the confirmed token whose position is p
        for i, pn in enumerate(plan):
            d1 = g[cur + 1] if pn == 2 else None
            ts = pc()
            r = vm.verify_round(g[cur], d1, p, force_accept=True)
            n = int(r["n"])
            nxt, nxt2 = (g[cur + 1], g[cur + 2] if cur + 2 < len(g) else None)
            a0, a1 = int(r["argmax"][0]), (int(r["argmax"][1]) if n == 2 else None)
            rec.put("round", req_id=req_id, warmup=warmup, i=i, p0=p, n=n, plan_n=pn, remaining=n_conf - cur, t_start_ns=ts, t_done_ns=int(r["t_done_ns"]),
                    accepted=bool(r["accepted"]), forced=n == 2, a0=a0, a1=a1, g_next=nxt, g_next2=nxt2, p_next=r.get("p_next"))
            if n == 2:
                out["counted_n2"] += 1
                out["forced_cmp"]["n2_rounds"] += 1
                out["forced_cmp"]["d1_eq_a0"] += int(bool(r["accepted"]))
                out["forced_cmp"]["a1_eq_g"] += int(nxt2 is not None and a1 == nxt2)
            else:
                out["counted_n1"] += 1
            out["n_mismatch_plan"] += int(n != pn)
            if n != pn:
                raise RuntimeError(f"round {i}: V2Model ran n={n}, plan n={pn} (p0 {p})")
            cur, p = cur + n, p + n
        info["rounds"] += len(plan)
    except Exception as ex:  # noqa: BLE001 - per-request failure, the next request starts after start_request
        out["failure"] = {"type": type(ex).__name__, "text": f"{type(ex).__name__}: {str(ex)[:2000]}", "traceback": traceback.format_exc()[-4000:]}
    out["t_end_ns"] = pc()
    rec.put("request", **out)
    return out


def execute(a) -> int:
    if os.path.exists(a.out_dir):
        raise SetupError(f"out dir exists: {a.out_dir} (use a new --process-tag)")
    eng_dir = os.path.join(a.code_root, "engine")
    for f in ("engine.py", "mtp_v2_host.py") + (() if a.fake else ("mtp_v2_engine.py", "mtp_v2_model.py")):
        if not os.path.isfile(os.path.join(eng_dir, f)):
            raise SetupError(f"no engine/{f} under --code-root {a.code_root}")
    eng_sha = file_sha(os.path.join(eng_dir, "engine.py"))
    if eng_sha != SEALED_ENGINE_SHA256:
        raise SetupError(f"engine/engine.py sha256 {eng_sha} is not the sealed {SEALED_ENGINE_SHA256}")
    if not a.fake and os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        raise SetupError("FURIOSA_TORCH_PROFILE must be 'warn' before the furiosa import (KN-013)")
    levers = read_levers(a.levers_env) if not a.fake else {"file": None, "file_sha256": None, "effective": {}}
    greedy_doc = None
    sys.path.insert(0, eng_dir)
    if a.fake:
        ids = [(i * 7919 + 13) % 248000 for i in range(a.fake_prompt_len)]
        g = [(i * 104729 + 5) % 248000 for i in range(a.out_len)]
        inp = {"name": a.entry, "ids": ids, "prompt_len": len(ids), "ids_sha256": ids_sha(ids), "file": "fake"}
    else:
        import run_model as rm  # noqa: PLC0415 - no torch / furiosa at import
        with open(a.greedy, encoding="utf-8") as f:
            greedy_doc = json.load(f)
        cell = (greedy_doc.get("cells") or {}).get(a.cell)
        if greedy_doc.get("format") != GREEDY_FORMAT or cell is None:
            raise SetupError(f"{a.greedy}: not a {GREEDY_FORMAT} file with cell {a.cell}")
        inp = resolve_input(rm, a)
        g = [int(t) for t in cell["tokens"]]
        if (cell["name"], cell["prompt_len"], cell["ids_sha256"]) != (inp["name"], inp["prompt_len"], inp["ids_sha256"]):
            raise SetupError(f"stored greedy input {cell['name']}/{cell['prompt_len']}/{cell['ids_sha256'][:12]} != this process's {inp['name']}/{inp['prompt_len']}/{inp['ids_sha256'][:12]}")
        if len(g) != a.out_len or ids_sha(g) != cell["tokens_sha256"]:
            raise SetupError(f"stored greedy tokens: {len(g)} != out_len {a.out_len} or sha mismatch")
    os.makedirs(a.out_dir)
    rec = Recorder(os.path.join(a.out_dir, "e3.jsonl"))
    shas = {k: file_sha(os.path.join(eng_dir, k)) for k in ("engine.py", "mtp_v2_host.py", "mtp_v2_engine.py", "mtp_v2_model.py")}
    shas["e3_bench.py"] = file_sha(os.path.abspath(__file__))
    shas["greedy_file"] = file_sha(a.greedy) if a.greedy else None
    rec.put("header", format=FORMAT, dry=a.fake, process_tag=a.process_tag, cell=a.cell, out_len=a.out_len, n_req=a.n_req_val, warmup=a.warmup, max_rounds=a.max_rounds,
            variant=a.variant, gdn=a.gdn, ensure=a.ensure, input={k: v for k, v in inp.items() if k != "ids"}, greedy_sha256=ids_sha(g), levers=levers, sha256=shas,
            args={k: v for k, v in vars(a).items() if k not in ("input_dirs",)}, env={k: v for k, v in sorted(os.environ.items()) if k.startswith(("FURIOSA", "OMP_", "MKL_", "T105_", "T106_"))},
            **stamp())
    rc, status, vm, rt, info = 1, "running", None, None, {"rounds": 0}
    fails, streak = 0, 0
    try:
        import mtp_v2_host as H  # noqa: PLC0415 - sealed engine.py only, no torch / furiosa at module level
        t0 = pc()
        if a.fake:
            vm = FakeV2Model(a, g)
            vm.fake_ids = inp["ids"]
            comp = lambda: {"cache_files": None, "new_failure_entries": 0, "engine_exceptions": 0}  # noqa: E731
        else:
            import engine as eng  # noqa: PLC0415
            os.makedirs(a.failure_dir, exist_ok=True)
            rt = eng.Runtime(False, code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir, threads=a.threads, log_path=None)
            import mtp_v2_model as v2m  # noqa: PLC0415 - after the Runtime (the profile guard refuses a process that imported furiosa earlier)
            vm = v2m.V2Model(rt, a.sdk_layout, a.snapshot or rm.SNAPSHOT, variant=a.variant, merged=True, **({"gdn": a.gdn} if a.gdn != "u5x2" else {}))
            comp = lambda: {"cache_files": rt.ru.count_files(a.cache_dir), "new_failure_entries": len(rt.new_failure_entries()), "engine_exceptions": rt.exceptions}  # noqa: E731
        vm.load()
        rec.put("load", seconds=(pc() - t0) / 1e9, mem=proc_mem(), compile_state=comp(), rss_hwm_gib=None if rt is None else rt.rss_gib())
        reqs = [(f"w{j}", True) for j in range(a.warmup)] + [(f"r{j}", False) for j in range(a.n_req_val)]
        rec.put("cell_start", cell=a.cell, planned_requests=a.n_req_val, warmup=a.warmup, compile_state=comp(), load1=os.getloadavg()[0], **stamp())
        for rid, wu in reqs:
            out = serve(a, vm, H, rec, inp["ids"], g, rid, wu, info)
            if rt is not None:
                rt.phases.clear()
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
        counters, cs = None, None
        try:
            counters = None if vm is None else json.loads(json.dumps(vm.counters, default=str))
            cs = None if rt is None else {"cache_files": rt.ru.count_files(a.cache_dir), "new_failure_entries": len(rt.new_failure_entries()), "engine_exceptions": rt.exceptions}
        except Exception as ex:  # noqa: BLE001
            counters = counters or {"error": f"{type(ex).__name__}: {ex}"}
        rec.put("end", run_status=status, failed_requests=fails, rounds=info["rounds"], counters=counters, compile_state=cs, mem=proc_mem(), **stamp())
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
        a = parse(argv)
        if a.record_greedy:
            return record_greedy(a)
        return execute(a)
    except SetupError as ex:
        print(f"SETUP ERROR: {ex}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
