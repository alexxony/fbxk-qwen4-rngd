# Run (server; the conductor submits; one process per job, set_multi_chip is process-global). Files: /root/ksh/handoff/serving/task107/cert/
#   order (DEC-091 section 8): make_tol_long.py (PREREG sha) -> smoke C2 / D2 -> tf C0,C1 and D0,D1 -> greedy C0,C1,D0,D1 -> long_golden --run-dir -> judge_long.py
#   /root/ksh/tools/job run -n t107_cert_tf16 --npu npu4,npu5 --rss-cap 24G --task TASK-107 -- bash -c 'python3 /root/ksh/tools/harness/preflight.py ... || exit 2; \
#     FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 nice -n 10 /root/ksh/env/conda_torch2606b0/bin/python \
#     /root/ksh/handoff/serving/task107/cert/run_long_cert.py --mode tf --input C0,C1 --expect-tol-sha <sha> --levers-env <on14.env | none> --allow-over-certified-limit --ensure'
"""TASK-107 DEC-091 16K / 32K certification runner of the 2-chip engine (engine.py / run_model.py of --code-root, imported unchanged).

run_model.py refuses prompt + generated > CERTIFIED_MAX_TOKENS (4608, run_model.check_limit). DEC-091 section 8 allows longer requests ONLY through a dedicated
certification option: this runner never calls check_limit; it needs --allow-over-certified-limit for any request above 4608 and caps every request at the
engine geometry (KV slots NB - 1 = 32768 rows). run_model.py and the 4608 default stay unchanged until a PASS revises CERTIFIED_MAX_TOKENS.

Modes (inputs are fixed by DEC-091; the runner never reads a reference file):
  tf      C0, C1, D0, D1 (section 3): prefill L-32 tokens with every row scored (Engine.prefill all_rows, run_model.Scorer: argmax, top-64 values / ids,
          logsumexp, NLL of the next token), then 32 teacher-forced decode steps -> positions 0..L-2. Two runs (cold, hot = after a U22 reset);
          cold_<in>.pt / hot_<in>.pt are written as soon as each run ends; the record gets bit identity, non-finite counts, compile failures.
  greedy  C0, C1, D0, D1 (section 4): whole input as prompt, 128 tokens (127 decode steps; token 0 from the prefill logits). The cold token sha256 and its UTC
          are written to npu_meta.json right after the cold run, before the hot run and before any CPU work; records use the run_model p5_greedy format, so
          golden/long_golden.py --run-dir <dir> (chunk 1024) fills cpu_tf_file.
  smoke   C2..C7, D2..D7 only (section 8 c: inputs without a reference; compile + RSS): the tf pass (L-32 all rows + 32 decode) and the greedy pass
          (L + 127 decode) of each input, --runs times (default 1). Only counts are recorded (finite, NLL mean of the input's own next tokens, times, RSS); no logits saved.
Every mode needs the frozen tol file (sha == --expect-tol-sha, name tol_long_qwen4_dec091, status FIXED) and refuses to start before its frozen_utc (section 8 b).
Levers: --levers-env FILE (KEY=VAL lines, the DEC-088 14-lever set, e.g. task107/on14.env) or 'none' (all off); DEC-088 supports only all on or all off.
Every T105_* / T106_* variable inherited from the caller is removed first; Runtime reads the levers once (engine.Runtime.lev, recorded in the meta).
Ledger (section 8 d): one JSON line at start and one at end of every process in --ledger (judge_long.py checks that a judged run is the first complete one).
Output: <out-dir>/{npu_meta.json, run_log.jsonl (every engine phase as it ends), cold_*.pt, hot_*.pt}. Exit: 0 ok, 1 run / check failure, 2 setup error (nothing run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

T107 = "/root/ksh/handoff/serving/task107"
TOL_NAME = "tol_long_qwen4_dec091"
CERT_INPUTS = ("C0", "C1", "D0", "D1")
SMOKE_INPUTS = tuple(f"{s}{i}" for s in "CD" for i in range(2, 8))
TF_TAIL = 32
GREEDY_TOKENS = 128
CS_SITES_14 = "U12:decode,ATT:decode"  # DEC-088: T106_CONFORM_SKIP is defined only together with this value
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"


class SetupError(Exception):
    pass


def utc() -> str:
    return time.strftime(UTC_FMT, time.gmtime())


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", required=True, choices=["tf", "greedy", "smoke"])
    ap.add_argument("--input", required=True, help="tf / greedy: subset of C0,C1,D0,D1; smoke: subset of C2..C7,D2..D7")
    ap.add_argument("--tol", default=f"{T107}/out/tol_long_qwen4_dec091.json")
    ap.add_argument("--expect-tol-sha", required=True)
    ap.add_argument("--levers-env", required=True, help="KEY=VAL file of the DEC-088 14-lever set, or 'none' (all off)")
    ap.add_argument("--allow-over-certified-limit", action="store_true", help="DEC-091 section 8 dedicated option: requests above CERTIFIED_MAX_TOKENS")
    ap.add_argument("--code-root", default="/root/ksh/handoff/serving/task106/code_v5", help="engine/engine.py + run_model.py + runner/ + kernels/ (imported, not modified)")
    ap.add_argument("--runs", type=int, default=None, help="tf / greedy: 2 (fixed); smoke: default 1")
    ap.add_argument("--cache-dir", default="/root/ksh/cache/t105/fc_cs")
    ap.add_argument("--ensure", action="store_true", help="cache_context(ensure=True): a cache miss fails instead of compiling")
    ap.add_argument("--failure-dir", default=f"{T107}/out/compile_failures/long_cert")
    ap.add_argument("--inputs-dir", default=f"{T107}/inputs")
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default=None, help="default: run_model.SNAPSHOT")
    ap.add_argument("--freeze-sha-file", default="/root/ksh/env/conda_torch2606b0.freeze.sha256")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--ledger", default=f"{T107}/out/long_cert/ledger.jsonl")
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    a.input_names = [x for x in a.input.split(",") if x]
    allowed = SMOKE_INPUTS if a.mode == "smoke" else CERT_INPUTS
    bad = [n for n in a.input_names if n not in allowed]
    if not a.input_names or bad or len(set(a.input_names)) != len(a.input_names):
        raise SetupError(f"--mode {a.mode} takes distinct inputs from {allowed}; got {a.input_names}")
    if a.runs is None:
        a.runs = 1 if a.mode == "smoke" else 2
    if a.mode != "smoke" and a.runs != 2:
        raise SetupError("tf / greedy need --runs 2 (cold, hot)")
    if a.runs < 1:
        raise SetupError("--runs must be >= 1")
    a.out_dir = a.out_dir or f"{T107}/out/long_cert/{a.mode}__{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    # run_model.Meta reads these
    a.full_model, a.layers_list = True, list(range(40))
    return a


def read_levers(path: str) -> dict[str, str]:
    if path == "none":
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.split("#", 1)[0].strip()
            if not ln:
                continue
            k, sep, v = ln.partition("=")
            if not sep:
                raise SetupError(f"levers file line without '=': {ln!r} ({path})")
            out[k.strip()] = v.strip()
    return out


def apply_levers(lev: dict[str, str]) -> None:
    for k in [k for k in os.environ if k.startswith(("T105_", "T106_"))]:
        del os.environ[k]
    os.environ.update(lev)


def check_levers(eng, lev: dict[str, str]) -> str:
    known = set(eng.LEVERS) | {"T106_CS_SITES"}
    unknown = sorted(set(lev) - known)
    if unknown:
        raise SetupError(f"unknown lever variables {unknown}")
    if not lev:
        return "all_off"
    if all(lev.get(k) == "1" for k in eng.LEVERS) and lev.get("T106_CS_SITES") == CS_SITES_14 and len(lev) == len(eng.LEVERS) + 1:
        return "dec088_14_on"
    raise SetupError(f"levers {lev}: DEC-088 supports only the 14-lever set (all '1' + T106_CS_SITES={CS_SITES_14}) or none")


class Ledger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def add(self, **kw) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"utc": utc(), **kw}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def nonfinite_counts(torch, d: dict) -> dict:
    return {k: int((~torch.isfinite(v)).sum()) for k, v in d.items() if v.is_floating_point()}


def save_pt(torch, out_dir: str, fn: str, d: dict) -> str:
    path = os.path.join(out_dir, fn)
    if os.path.exists(path):
        raise RuntimeError(f"{path} exists, not overwritten")
    tmp = path + ".part"
    torch.save(d, tmp)
    os.replace(tmp, path)
    return sha256_file(path)


# ------------------------------------------------------------------------------------------------------ modes
def tf_pass(rt, e, rm, ids: list[int], pre: int):
    """One teacher-forced pass: prefill ids[:pre] with every row scored, then decode ids[pre:] teacher forced. Returns (tensors, full_coverage, seconds)."""
    torch = rt.torch
    sc = rm.Scorer(torch, ids)
    e.start_request()
    t0 = time.perf_counter()
    e.prefill(ids[:pre], row_cb=sc.add, all_rows=True)
    t1 = time.perf_counter()
    for t in range(pre, len(ids)):
        sc.add(t, e.decode(ids[t], t))
    t2 = time.perf_counter()
    out, full = sc.tensors()
    return out, full, {"prefill_all_rows_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3)}


def greedy_pass(rt, e, prompt: list[int], steps: int):
    torch = rt.torch
    e.start_request()
    t0 = time.perf_counter()
    lg = e.prefill(prompt)
    t1 = time.perf_counter()
    toks, tvs, tis = [], [], []
    pos = len(prompt)
    for j in range(steps + 1):
        tv, ti = torch.topk(lg, 64)
        toks.append(int(ti[0]))
        tvs.append(tv.clone())
        tis.append(ti.to(torch.int32))
        if j < steps:
            lg = e.decode(toks[-1], pos)
            pos += 1
    t2 = time.perf_counter()
    out = {"tokens": torch.tensor(toks, dtype=torch.int64), "npu_top_val": torch.stack(tvs), "npu_top_idx": torch.stack(tis)}
    return out, {"prefill_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3)}


def compile_fail(rt) -> int:
    return len(rt.new_failure_entries()) + rt.exceptions


def run_tf(a, rt, e, rm, seqs: dict, meta, state: dict) -> int:
    torch = rt.torch
    rc = 0
    for nm, ids in seqs.items():
        pre = len(ids) - TF_TAIL
        rec = {"id": f"long_tf_{nm}", "type": "long_teacher_forced", "input": nm, "ids_sha256": rm.ids_sha(ids), "tokens": len(ids), "prefill_len": pre,
               "tf_tail": TF_TAIL, "tf_all_rows": True, "status": "running", "runs": []}
        meta.doc["records"].append(rec)
        outs = []
        for run_i in range(a.runs):
            tag = ("cold", "hot")[run_i]
            out, full, secs = tf_pass(rt, e, rm, ids, pre)
            fn = f"{tag}_{nm}.pt"
            sha = save_pt(torch, a.out_dir, fn, out)
            nf = nonfinite_counts(torch, out)
            outs.append(out)
            rec[f"{tag}_file"], rec[f"{tag}_sha256"] = fn, sha
            rec["runs"].append({"tag": tag, "utc": utc(), "full_coverage": full, "positions": int(out["positions"].numel()), "nonfinite": nf, **secs,
                                "nll_mean": float(out["nll"].double().mean()), "rss_peak_gib": rt.rss_gib(), "compile_fail": compile_fail(rt)})
            state["nonfinite"] += sum(nf.values())
            meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": compile_fail(rt)}
            meta.flush()
            print(json.dumps({"input": nm, **rec["runs"][-1]}), flush=True)
        rec.update(full_coverage=all(r["full_coverage"] for r in rec["runs"]), positions_scored=int(outs[0]["positions"].numel()),
                   tensors=rm.tensors_meta(outs[0]), cold_hot_bit_identical=bool(rm.bytes_equal(outs[0], outs[1])), compile_fail=compile_fail(rt), status="done")
        state["inputs_done"].append(nm)
        meta.flush()
        if not (rec["cold_hot_bit_identical"] and rec["full_coverage"]) or sum(sum(r["nonfinite"].values()) for r in rec["runs"]):
            rc = 1
        del outs
    return rc


def run_greedy(a, rt, e, rm, seqs: dict, meta, state: dict) -> int:
    torch = rt.torch
    steps = GREEDY_TOKENS - 1
    rc = 0
    for nm, ids in seqs.items():
        rec = {"id": f"p5_greedy_{nm}", "type": "p5_greedy", "input": nm, "input_name": nm, "prompt_len": len(ids), "decode_steps": steps,
               "ids_sha256": rm.ids_sha(ids), "cpu_tf_file": None, "status": "running", "runs": [],
               "cpu_tf_status": "pending: golden/long_golden.py --run-dir (chunk 1024), DEC-091 section 4; sha recorded before it"}
        meta.doc["records"].append(rec)
        outs = []
        for run_i in range(a.runs):
            tag = ("cold", "hot")[run_i]
            out, secs = greedy_pass(rt, e, ids, steps)
            fn = f"{tag}_{nm}.pt"
            sha = save_pt(torch, a.out_dir, fn, out)
            outs.append(out)
            rec[f"{tag}_file"], rec[f"{tag}_sha256"] = fn, sha
            if tag == "cold":  # section 4: token sha first, flushed before the hot run and any CPU work
                rec["npu_tokens_sha256"], rec["npu_tokens_recorded_utc"] = rm.ids_sha(out["tokens"].tolist()), utc()
            nf = nonfinite_counts(torch, out)
            state["nonfinite"] += sum(nf.values())
            rec["runs"].append({"tag": tag, "utc": utc(), "nonfinite": nf, **secs, "rss_peak_gib": rt.rss_gib(), "compile_fail": compile_fail(rt)})
            meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": compile_fail(rt)}
            meta.flush()
            print(json.dumps({"input": nm, **rec["runs"][-1]}), flush=True)
        rec.update(tensors=rm.tensors_meta(outs[0]), compile_fail=compile_fail(rt), status="done",
                   cold_hot_bit_identical=bool(rm.bytes_equal(outs[0], outs[1])))
        state["inputs_done"].append(nm)
        meta.flush()
        if not rec["cold_hot_bit_identical"]:
            rc = 1
    return rc


def run_smoke(a, rt, e, rm, seqs: dict, meta, state: dict) -> int:
    torch = rt.torch
    rc = 0
    for nm, ids in seqs.items():
        rec = {"id": f"smoke_{nm}", "type": "long_smoke", "input": nm, "tokens": len(ids), "status": "running", "runs": []}
        meta.doc["records"].append(rec)
        for run_i in range(a.runs):
            out, full, secs = tf_pass(rt, e, rm, ids, len(ids) - TF_TAIL)
            nf = nonfinite_counts(torch, out)
            r = {"run": run_i, "pass": "tf", "utc": utc(), "full_coverage": full, "nonfinite": nf, **secs, "nll_mean_own_tokens": float(out["nll"].double().mean()),
                 "rss_peak_gib": rt.rss_gib(), "compile_fail": compile_fail(rt)}
            del out
            rec["runs"].append(r)
            meta.flush()
            print(json.dumps({"input": nm, **r}), flush=True)
            g, gsecs = greedy_pass(rt, e, ids, GREEDY_TOKENS - 1)
            gnf = nonfinite_counts(torch, g)
            r2 = {"run": run_i, "pass": "greedy", "utc": utc(), "nonfinite": gnf, **gsecs, "rss_peak_gib": rt.rss_gib(), "compile_fail": compile_fail(rt)}
            rec["runs"].append(r2)
            state["nonfinite"] += sum(nf.values()) + sum(gnf.values())
            meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": compile_fail(rt)}
            meta.flush()
            print(json.dumps({"input": nm, **r2}), flush=True)
            if not full or sum(nf.values()) or sum(gnf.values()):
                rc = 1
        rec["status"] = "done"
        state["inputs_done"].append(nm)
        meta.flush()
    return rc


# ------------------------------------------------------------------------------------------------------ main
def execute(a) -> int:
    lev = read_levers(a.levers_env)
    apply_levers(lev)
    if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        raise SetupError(f"FURIOSA_TORCH_PROFILE={os.environ.get('FURIOSA_TORCH_PROFILE')!r}, must be 'warn' before the furiosa import (KN-013)")
    eng_dir = os.path.join(os.path.abspath(a.code_root), "engine")
    sys.path.insert(0, eng_dir)
    import engine as eng  # noqa: E402  (code root engine, unchanged)
    import run_model as rm  # noqa: E402

    for mod in (eng, rm):
        if os.path.dirname(os.path.abspath(mod.__file__)) != eng_dir:
            raise SetupError(f"{mod.__name__} imported from {mod.__file__}, expected {eng_dir}")
    lever_set = check_levers(eng, lev)
    S = eng.S
    try:
        seqs = {nm: rm.load_ids(a.inputs_dir, nm) for nm in a.input_names}
    except rm.SetupError as ex:
        raise SetupError(str(ex))
    cap = S.NB - 1
    for nm, ids in seqs.items():
        rows = len(ids) + (GREEDY_TOKENS - 1 if a.mode in ("greedy", "smoke") else 0)
        if rows > cap:
            raise SetupError(f"{nm}: {rows} rows > engine KV capacity {cap}")
        if rows > S.CERTIFIED_MAX_TOKENS and not a.allow_over_certified_limit:
            raise SetupError(f"{nm}: {rows} > CERTIFIED_MAX_TOKENS {S.CERTIFIED_MAX_TOKENS}; certification runs need --allow-over-certified-limit (DEC-091 section 8)")
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.exists(os.path.join(a.out_dir, "npu_meta.json")):
        raise SetupError(f"out dir already holds an npu_meta.json: {a.out_dir}")
    rt = eng.Runtime(False, code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir, threads=a.threads,
                     log_path=os.path.join(a.out_dir, "run_log.jsonl"))
    ru = rt.ru
    try:
        try:
            tol, tol_sha = ru.load_tol(a.tol, a.expect_tol_sha)
            freeze = ru.read_freeze_sha(a.freeze_sha_file)
        except ru.SetupError as ex:
            raise SetupError(str(ex))
        if tol.get("name") != TOL_NAME or tol.get("status") != "FIXED":
            raise SetupError(f"tol {a.tol}: name / status {tol.get('name')!r} / {tol.get('status')!r}")
        start = utc()
        frozen = datetime.strptime(tol["frozen_utc"], UTC_FMT).replace(tzinfo=timezone.utc)
        if not datetime.strptime(start, UTC_FMT).replace(tzinfo=timezone.utc) > frozen:
            raise SetupError(f"run start {start} is not after tol frozen_utc {tol['frozen_utc']} (DEC-091 section 8 b)")
    except SetupError:
        rt.close()
        raise
    a.snapshot = a.snapshot or rm.SNAPSHOT
    meta = rm.Meta(a, rt, freeze)
    meta.doc["format"] = "qwen4_long_cert_v1"
    code = {f"engine/{n}": sha256_file(os.path.join(eng_dir, n)) for n in ("engine.py", "run_model.py", "state.py")}
    code["run_long_cert.py"] = sha256_file(os.path.abspath(__file__))
    plens = [len(ids) - TF_TAIL for ids in seqs.values()] if a.mode in ("tf", "smoke") else []
    dpos = [p for ids in seqs.values() for p in range(len(ids) - TF_TAIL, len(ids))] if a.mode in ("tf", "smoke") else []
    if a.mode in ("greedy", "smoke"):
        plens += [len(ids) for ids in seqs.values()]
        dpos += [p for ids in seqs.values() for p in range(len(ids), len(ids) + GREEDY_TOKENS - 1)]
    meta.doc["shapes"]["enumerated"] = eng.enumerate_shapes(list(range(S.NUM_LAYERS)), plens, sorted(set(dpos)), lev=rt.lev)
    meta.doc["cert"] = {"dec": "DEC-091", "mode": a.mode, "inputs": a.input_names, "over_certified_limit": bool(a.allow_over_certified_limit),
                        "certified_max_tokens_default": S.CERTIFIED_MAX_TOKENS, "kv_rows_cap": cap, "tf_tail": TF_TAIL, "greedy_tokens": GREEDY_TOKENS}
    meta.doc["run"].update({"start_utc": start, "host": os.uname().nodename, "pid": os.getpid(), "simulate": False, "tol": {"file": os.path.abspath(a.tol), "sha256": tol_sha,
                            "frozen_utc": tol["frozen_utc"]}, "packages": ru.package_versions(), "furiosa_smi": ru.smi_versions(), "fusion": str(rt.fusion),
                            "cache": {"dir": a.cache_dir, "ensure": a.ensure, "files_before": ru.count_files(a.cache_dir)}, "code_root": os.path.abspath(a.code_root),
                            "code_sha256": code, "levers": {"file": a.levers_env, "set": lever_set, "env": lev, "runtime_lev": dict(rt.lev),
                                                            "file_sha256": None if a.levers_env == "none" else sha256_file(a.levers_env)},
                            "env": {k: v for k, v in os.environ.items() if k.startswith(("NPU", "FURIOSA", "T105_", "T106_"))}})
    meta.flush()
    ledger = Ledger(a.ledger)
    ledger.add(event="start", run_dir=os.path.abspath(a.out_dir), mode=a.mode, inputs=a.input_names, tol_sha256=tol_sha, levers=lever_set, pid=os.getpid())
    state = {"nonfinite": 0, "inputs_done": []}
    e = eng.Engine(rt, list(range(S.NUM_LAYERS)), a.sdk_layout, a.snapshot)
    rc, status = 1, "FAILED"
    try:
        e.load()
        meta.doc["run"]["load"] = {"rss_hwm_gib": rt.rss_gib(), "embed_preads": e.embed.preads}
        meta.flush()
        rc = {"tf": run_tf, "greedy": run_greedy, "smoke": run_smoke}[a.mode](a, rt, e, rm, seqs, meta, state)
        status = "OK" if rc == 0 else "CHECK_FAILED"
    except BaseException as ex:  # noqa: BLE001 - recorded, rc 1
        meta.doc["run"]["error"] = f"{type(ex).__name__}: {str(ex)[:2000]}"
        meta.doc["run"]["traceback"] = traceback.format_exc()[-6000:]
        print(meta.doc["run"]["error"], file=sys.stderr, flush=True)
        rc = 1
    finally:
        meta.doc["run_status"] = status
        meta.doc["run"]["end_utc"] = utc()
        meta.doc["run"]["rss_peak_gib"] = rt.rss_gib()
        done = {key for key, k in rt.kerns.items() if k.ok > 0}
        meta.doc["shapes"]["enumerated_not_compiled"] = [x for x in meta.doc["shapes"]["enumerated"] if (x["unit"], x["shape"]) not in done]
        meta.flush()
        cf = compile_fail(rt)
        ledger.add(event="end", run_dir=os.path.abspath(a.out_dir), mode=a.mode, status=status, inputs_done=state["inputs_done"],
                   infra_ok=bool(status != "FAILED" and cf == 0 and state["nonfinite"] == 0),
                   infra={"compile_fail": cf, "nonfinite": state["nonfinite"], "error": meta.doc["run"].get("error")})
        e.close()
        rt.close()
    return rc


def main(argv=None) -> int:
    try:
        return execute(parse(sys.argv[1:] if argv is None else argv))
    except SetupError as ex:
        print(f"SETUP ERROR: {ex}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
