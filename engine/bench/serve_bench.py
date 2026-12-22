#!/usr/bin/env python3
# Run (server, submitted by the conductor in a job with npu4 + npu5 free; env FURIOSA_TORCH_PROFILE=warn set BEFORE python starts, KN-013):
#   /root/ksh/tools/job run -n t107_sb_smoke --npu npu4,npu5 --rss-cap 24G --timeout 40m --task TASK-107 -- env FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 \
#     HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /root/ksh/env/conda_torch2606b0/bin/python <bench>/serve_bench.py \
#     --code-root /root/ksh/handoff/serving/task106/code_v5 --cache-dir /root/ksh/cache/t105/fc_cs --ensure --levers-env <on14.env> \
#     --cells S0@1,S0@2,A0@1,A0@2 --n-req 4 --process-tag smoke1
# CPU pipeline check (fake engine, < 30 s):  python3 serve_bench.py --dry-schedule --out-root /tmp/sb --process-tag d1 ... ; then bench_stats.py /tmp/sb/d1
"""TASK-107 in-process serving benchmark (DEC-089; DEC-090 section 6 record fields) on the sealed B=1 Qwen4-35B-A3B-FP8 RNGD 2-chip engine.

The engine is imported unchanged from --code-root (engine/run_model.py -> engine.py) and built the way run_model.execute builds it (Runtime + Engine of all 40
layers + load); requests go through Engine.start_request (U22) -> prefill -> decode exactly as run_model.run_greedy calls them. Greedy pick = first index of
torch.topk(logits, 64) (run_model.py run_greedy, chat.py TOPK), EOS ignored, L_out tokens per request (token 1 from the prefill logits, L_out - 1 decode steps).
Measured: engine process request path only (token ids in -> token id as host int); no HTTP, tokenizer or network time.

Load generator (DEC-089 section 3): closed loop, C logical clients, synchronous arrival, no think time, no SLO. Client c issues its first request at the cell
start and its next request the instant its previous one finished, N_req / C requests per client (N_req = max(20, 4C) unless --n-req). The engine is B=1:
requests are served FIFO one at a time ("batch unsupported (serial)", schedule policy B1_serial_fifo, k none); clients are logical (no threads) so no
GIL contention enters the timings. Warm-up: --warmup requests per cell before the window (recorded, excluded from statistics by bench_stats.py).
Inputs: a --lengths / --cells entry is a class letter (A -> A0..A7 round robin by arrival order, so the C requests in flight are distinct when the class has
>= C inputs), a name (S0) or NAME:LEN / X:LEN (first LEN ids). Files inputs_<letter>.json are looked up in the --input-set directories in order
(run_model.load_ids, sha checked). Every input must pass run_model.check_limit(prompt + L_out - 1) BEFORE anything is loaded: a 16K / 32K cell stops the
run with "uncertified" (exit 2) until state.CERTIFIED_MAX_TOKENS is raised after the accuracy PASS (DEC-089 section 7); nothing is bypassed.

Records (one directory per process, <out-root>/<process-tag>, refused if it exists), every line written and flushed at once:
  bench.jsonl   header (DEC-089 section 9 environment, levers file verbatim, schedule policy, args, cells in run order, time_ns + perf_counter_ns at write = process
                wall start for longjob_check.py), mark (idle / load / post_load windows: time_ns + perf_counter_ns),
                load, residents (Resident.nbytes by group kv / ck / tail / ssm / conv / weights), cell_start / cell_end (time_ns + perf_counter_ns pair,
                load1, VmRSS / VmHWM, compile cache file count + new compile-failure entries), request (t_arr, t_start, per-token perf_counter_ns taken when
                the picked id is a host int, tokens sha256 (run_model.ids_sha), TTFT parts, prefill phase seconds, per decode step active rows /
                prefill chunk P inserted / wall / non-finite logits count, failure with exception text), abort (--max-consec-fail reached: reason
                consecutive_failures, n, last_failures = type / text / cell / request of the last n failed requests, cell_index, cell_id; the cell has no
                cell_end), end.
  sampler.jsonl smi_sampler.py (separate process, --sampler on): power, temperature, HBM used, `furiosa-smi ps`, load1, VmRSS of this process, 1 s.
  rss.jsonl     --sampler off only: VmRSS / VmHWM of this process from a 1 s thread.
Failures (DEC-089 section 6): exception (text + traceback tail; "oom" when the text matches a device-allocation message), timeout (600 s after t_arr,
checked before every decode step). The next request starts after a U22 reset. If the process dies, bench.jsonl has no "end" line and the
missing requests count as not attempted (bench_stats.py). --max-consec-fail N (default 5, 0 = off; FAIL-069): N failed requests in a row anywhere in the run
(every cell, warm-up included, B=1 and batch paths, soak) stop the run at once: abort line, then the end line (run_status CONSECUTIVE_FAILURES), exit 1;
a successful request resets the count.
Lever settings: --levers-env FILE (KEY=VALUE lines, T105_* / T106_* only) replaces every T105_ / T106_ variable of the environment before the Runtime
reads them; the file text is recorded verbatim. Supported (DEC-088): all 14 on with T106_CS_SITES=U12:decode,ATT:decode, or all off; anything else exits 2.
Engine phase log: Runtime(log_path=None) like chat.py (no per-token file append); prefill / reset phase seconds are copied into the request record and
Runtime.phases is cleared after each request (not used by engine logic; keeps host RSS flat over a soak).
--engine batchB --slots R (DEC-090 alternative B, implementation order step 1): engine/batch_engine.py (--batch-engine; not part of the sealed --code-root) gives
the loaded Engine R request slots, each with its own resident state set, and runs the sealed B=1 kernels once per active slot (time slicing, no new kernel
shape). Scheduler S1 fixed cohort (DEC-090 section 5): when every slot is free, up to R queued requests take slots 0..; each is reset (U22 of its slot),
prefilled and picks token 1 in turn, then decode steps run over the rows still going (ascending slot order) until every row has L_out tokens. Inactive or
finished slots are skipped (no EOS padding row; the section 5 padding rule is for alternative A). Extra request fields: slot, cohort, cohort_size,
ttft_parts_ns.row_wait (slot assigned -> own reset, i.e. the earlier rows' prefills), steps.row_ns (this row's decode + pick inside the step); token time =
perf_counter_ns right after each row's pick (rows of one step are sequential). Warm-up = --warmup cohorts of min(R, C) rows.
--engine batchA --slots B (DEC-090 alternative A, engine/batch_engine_a.py via --batch-engine-a; B in {2, 4}, 8 = two B=4 pools 'B4x2'): the loaded Engine's
own residents are the staging state (sealed prefill), decode pools per DEC-090 section 1 are made once inside the load window. Scheduler S1 fixed cohort: when
every row is free, up to B queued requests take rows 0..; each in turn: staging U22 -> prefill -> migration into its pool region -> pick token 1; then batched
decode steps over all rows (finished / empty rows run as EOS padding rows at a frozen position, DEC-090 section 5) until every row has L_out tokens. Extra
request fields: slot, pool, region, cohort, cohort_size, ttft_parts_ns.migration, steps.pick_ns (step end -> this row's pick), steps.pad_nonfinite (non-finite
logits of the padding rows of that step); token time = perf_counter_ns right after each row's pick, after the step's logits D2H. The code root must hold the
batch kernels next to the sealed ones (code_v5 copy + kernels/{indexer_batch,batch_units,batch_groups,migrate_batch}.py); on14 levers only.
--dry-schedule: the same scheduler and records with a sleep-based fake engine (no torch, no furiosa) and the sampler in --fake mode; for the CPU pipeline test.
Exit: 0 every request ok, 1 some request failed / run error / --max-consec-fail abort, 2 setup error (nothing measured).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import importlib.util
import json
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = "qwen4_serve_bench_v1"
TASK_DIR = "/root/ksh/handoff/serving/task107"
TOPK = 64
L_OUT = 128
OOM_RE = re.compile(r"(?i)out of (device )?memory|\boom\b|fail(ed)? to alloc|allocation fail|cannot allocate|insufficient (device )?memory")
CS_SITES_ON = "U12:decode,ATT:decode"  # DEC-088: the only supported T106_CS_SITES value (with T106_CONFORM_SKIP=1)
SCHEDULE = {"policy": "B1_serial_fifo", "k": None, "batch": "unsupported (serial)", "prefill_blocks_decode": True,
            "note": "B=1 engine: one request at a time, FIFO; C>1 only adds queue wait (DEC-089 section 3, 6)"}
LABELS = ["closed loop, synchronous arrival, no SLO (DEC-089 section 3)", "engine process only: no HTTP / tokenizer / network time",
          "greedy argmax (topk 64 first index), EOS ignored, fixed L_out"]


class SetupError(Exception):
    pass


def pc() -> int:
    return time.perf_counter_ns()


def file_sha(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()
    except OSError:
        return None


def proc_mem() -> dict:
    v = {}
    with open("/proc/self/status", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith(("VmRSS:", "VmHWM:")):
                v[ln.split(":")[0].lower() + "_kb"] = int(ln.split()[1])
    return v


def stamp() -> dict:
    return {"t_ns": time.time_ns(), "perf_ns": pc()}


# ------------------------------------------------------------------------------------------------------ arguments
def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input-set", default=f"{TASK_DIR}/inputs,/root/ksh/handoff/serving/task103/inputs", help="comma list of directories with inputs_<letter>.json")
    ap.add_argument("--lengths", default="A", help="comma list of entries: class letter (A), name (S0) or NAME:LEN / X:LEN")
    ap.add_argument("--concurrency", default="1", help="comma list of C")
    ap.add_argument("--cells", default=None, help="ENTRY@C comma list in run order (overrides --lengths x --concurrency)")
    ap.add_argument("--out-len", type=int, default=L_OUT)
    ap.add_argument("--n-req", default="rule", help="'rule' = max(20, 4C) (DEC-089 section 3) or an integer (multiple of every C; smoke only)")
    ap.add_argument("--warmup", type=int, default=1, help="warm-up requests per cell before the window (serial engine: 1)")
    ap.add_argument("--soak-minutes", type=float, default=0.0, help="> 0: clients keep issuing requests until this many minutes after the window start (DEC-089 section 6)")
    ap.add_argument("--timeout-s", type=float, default=600.0, help="request timeout from t_arr (DEC-089 section 6)")
    ap.add_argument("--process-tag", default=None, help="name of this process's directory under --out-root (default p<pid>_<utc>)")
    ap.add_argument("--out-root", default=f"{TASK_DIR}/out/serve_bench")
    ap.add_argument("--sampler", choices=["on", "off"], default="on")
    ap.add_argument("--sampler-devices", default="npu4,npu5")
    ap.add_argument("--sampler-interval", type=float, default=1.0)
    ap.add_argument("--idle-s", type=float, default=30.0, help="idle window before the engine is built (DEC-089 section 5 idle W, section 4 HBM before load)")
    ap.add_argument("--post-load-s", type=float, default=10.0, help="window right after load (DEC-089 section 4 HBM after load)")
    ap.add_argument("--levers-env", default=None, help="KEY=VALUE file of T105_* / T106_* variables, recorded verbatim")
    ap.add_argument("--ensure", action="store_true", help="compile cache ensure=True: a miss fails (DEC-089 section 3: required for measurement)")
    ap.add_argument("--long-cert-verdict", default=None, help="judge_long verdict JSON (DEC-091): with 16K and 32K PASS, inputs above the sealed 4,608 limit up to the KV capacity are allowed")
    ap.add_argument("--long-smoke-uncertified", action="store_true", help="TASK-114 capacity 98304 code root only: NON-reference smoke, rows up to 98304 without a certification (header long_cert.uncertified_smoke, no accuracy claim); excludes --long-cert-verdict, refuses index 0 / 1 inputs")
    ap.add_argument("--nan-check", choices=["on", "off"], default="on", help="count non-finite logits per step (DEC-090 section 6 placeholder for batch rows)")
    ap.add_argument("--code-root", default=os.path.dirname(HERE), help="engine code root (server: task106/code_v5 = DEC-088 14-lever engine)")
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default="/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c")
    ap.add_argument("--cache-dir", default="/root/ksh/cache/t105/fc_cs")
    ap.add_argument("--failure-dir", default=f"{TASK_DIR}/out/compile_failures/serve_bench")
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tol", default="/root/ksh/handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json", help="sha recorded only")
    ap.add_argument("--golden-manifest", default="/root/.cache/huggingface/ksh/t103/golden_v1/golden_manifest.json", help="sha recorded only")
    ap.add_argument("--dry-schedule", action="store_true", help="fake sleep-based engine, sampler --fake (CPU pipeline test)")
    ap.add_argument("--dry-decode-ms", type=float, default=2.0)
    ap.add_argument("--dry-prefill-us-per-tok", type=float, default=5.0)
    ap.add_argument("--dry-fail", default="", help="dry only: comma list of CELL_INDEX:REQUEST_INDEX that raise inside prefill (failure path test)")
    ap.add_argument("--engine", choices=["b1", "batchB", "batchA"], default="b1",
                    help="b1 = sealed B=1 engine, FIFO; batchB = DEC-090 alternative B request slots; batchA = DEC-090 alternative A pool + staging; batch = scheduler S1")
    ap.add_argument("--slots", type=int, default=1, help="batchB: request slots R (one resident state set each); batchA: rows B in {2, 4, 8} (8 = B4x2)")
    ap.add_argument("--batch-engine", default=os.path.join(os.path.dirname(HERE), "engine", "batch_engine.py"), help="batchB: path of batch_engine.py")
    ap.add_argument("--batch-engine-a", default=None, help="batchA: path of batch_engine_a.py (default <code-root>/engine/batch_engine_a.py)")
    ap.add_argument("--max-consec-fail", type=int, default=5, help="stop the run when this many requests in a row failed (whole run, warm-up and soak included; 0 = off; FAIL-069)")
    ap.add_argument("--schedule", choices=["S1", "S2"], default="S1", help="batchA: S1 fixed cohort (serve_cohort_a, default) or S2 continuous batching (engine/s2_scheduler.py, DEC-092)")
    ap.add_argument("--k", type=int, default=2, help="S2: batched steps after each admission piece (DEC-092 S2-B; 0 with --fragments off = S2-A)")
    ap.add_argument("--eager-reset", action="store_true", help="S2: reset the staging state right after a migration when no request can be admitted")
    ap.add_argument("--fragments", choices=["on", "off"], default="on", help="S2: admission in pieces (reset | chunk i | last chunk + migration) or whole")
    ap.add_argument("--split", choices=["off", "layers"], default="off",
                    help="S2 (TASK-109 DEC-094 L2 / L2b): chunk pieces split into layer groups + n-gram precompute pieces (engine/staging_split.py SPLIT_PLAN)")
    ap.add_argument("--lite-staging", action="store_true", help="batchA (DEC-094 L0): staging phases without the cache-dir walk (staging_split.staging_phases)")
    ap.add_argument("--device-reset", action="store_true",
                    help="batchA (DEC-094 L1): staging reset by the kernels/zero_staging.py programs, attached to the migration (needs a fill with the same option)")
    ap.add_argument("--dry-device-reset-ms", type=float, default=1.0, help="dry with --device-reset: FakeBackend device reset sleep")
    ap.add_argument("--warm-ref", default=None, help="batchA: bench.jsonl of the fill process; its warm-up op order must equal this process's, else setup error (DEC-092)")
    ap.add_argument("--requests", action="append", default=None,
                    help="batchA: request spec JSONL, repeatable, run after the --cells in the given order: open loop (t_arr_s, entry, max_tokens, stop, sampling) or "
                         "closed loop (spec line loop=closed, C, entry; one max_tokens per measured request, variable length); with --gen-poisson: output file")
    ap.add_argument("--gen-poisson", default=None, help="LAMBDA,N,SEED: write a Poisson arrival request file to --requests and exit (entries --gen-entries, lengths --gen-max-tokens)")
    ap.add_argument("--gen-entries", default="A0", help="--gen-poisson: comma list of input names, round robin")
    ap.add_argument("--gen-max-tokens", default=str(L_OUT), help="--gen-poisson: N or LO,HI (uniform integer, variable output length)")
    a = ap.parse_args(argv)
    a.process_tag = a.process_tag or f"p{os.getpid()}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.process_tag):
        raise SetupError(f"--process-tag {a.process_tag!r}: letters, digits, _ . - only")
    a.out_dir = os.path.join(a.out_root, a.process_tag)
    a.input_dirs = [d for d in a.input_set.split(",") if d]
    if a.out_len < 1:
        raise SetupError("--out-len must be >= 1")
    if a.max_consec_fail < 0:
        raise SetupError("--max-consec-fail must be >= 0 (0 = off)")
    if a.cells:
        cells = []
        for it in a.cells.split(","):
            ent, sep, c = it.rpartition("@")
            if not sep or not c.isdigit() or int(c) < 1:
                raise SetupError(f"--cells item {it!r}: ENTRY@C")
            cells.append((ent, int(c)))
    else:
        cs = [int(c) for c in a.concurrency.split(",") if c]
        cells = [(e, c) for e in a.lengths.split(",") if e for c in cs]
    a.cell_list = cells
    if a.gen_poisson:
        if not a.requests or len(a.requests) != 1:
            raise SetupError("--gen-poisson needs one --requests (output file)")
        return a
    if a.engine != "batchA" and (a.schedule != "S1" or a.warm_ref or a.requests):
        raise SetupError("--schedule S2 / --warm-ref / --requests are batchA options")
    a.requests = a.requests or []
    if a.requests and not a.cells:
        a.cell_list = []  # request files alone: no default --lengths x --concurrency cells
    if a.k < 0:
        raise SetupError("--k must be >= 0")
    if a.split != "off" and (a.engine != "batchA" or a.schedule != "S2"):
        raise SetupError("--split layers is a batchA --schedule S2 option")
    if (a.lite_staging or a.device_reset) and a.engine != "batchA":
        raise SetupError("--lite-staging / --device-reset are batchA options")
    a.dry_fail_set = {tuple(int(x) for x in s.split(":")) for s in a.dry_fail.split(",") if s}
    if a.engine == "batchA":
        if a.slots not in (2, 4, 8):
            raise SetupError(f"--slots {a.slots}: batchA takes 2, 4 or 8 (8 = two B=4 pools, DEC-090 section 3)")
        a.batch_engine_a = a.batch_engine_a or os.path.join(a.code_root, "engine", "batch_engine_a.py")
    elif a.slots < 1 or (a.engine == "b1" and a.slots != 1):
        raise SetupError(f"--slots {a.slots}: >= 1, and only with --engine batchB / batchA")
    return a


def schedule_of(a) -> dict:
    if a.engine == "b1":
        return SCHEDULE
    if a.engine == "batchA":
        mods = {m: {"file": os.path.abspath(getattr(sys.modules[m], "__file__", "")), "sha256": file_sha(sys.modules[m].__file__)}
                for m in ("warmup_a", "s2_scheduler", "sampling") if m in sys.modules}
        base = {"engine": "batchA", "slots": f"A{a.slots}", "pools": list(batch_mod.POOL_SPLIT[a.slots]),
                "batch": "DEC-090 alternative A: staging prefill (sealed B=1 programs) + migration into a request-state pool, batched decode kernels at T=B",
                "inactive_rows": "EOS padding row at a frozen position (never advanced), query_counts >= 1, no PLE call; pool without active rows not stepped (DEC-090 section 5)",
                "token_time": "perf_counter_ns right after each row's host pick, after the batched step's logits D2H (all rows of a step share the device step)",
                "batch_engine_a": {"file": os.path.abspath(a.batch_engine_a), "sha256": file_sha(a.batch_engine_a)}, "modules": mods,
                "warmup": "warmup_a.warmup right after the pools (DEC-092 Selected Approach 2); kinds 'warmup' / 'warmup_end', cell_end.warm",
                "key_note": "slots label 'A<B>' keeps batchA cells apart from batchB cells in bench_stats cell keys"}
        t109 = {k: v for k, v in (("split", a.split if a.split != "off" else None), ("lite_staging", a.lite_staging or None),
                                  ("device_reset", a.device_reset or None)) if v is not None}  # TASK-109 options: keys only when on (defaults unchanged)
        if t109:
            base |= {"t109": t109 | {"split_plan_sha256": sys.modules["staging_split"].plan_sha() if a.split != "off" and "staging_split" in sys.modules else None}}
        sfx = ("_split" if a.split != "off" else "") + ("_lite" if a.lite_staging else "") + ("_devreset" if a.device_reset else "")
        if a.schedule == "S1":
            return {"policy": "S1_fixed_cohort" + sfx, "k": None, "prefill_blocks_decode": True,
                    "cohort": "all rows free -> up to min(slots, queued) requests; serial staging U22 + prefill + migration + token 1 per row; batched steps until every row ends"} | base
        pol = f"S2_k{a.k}" + ("_eager" if a.eager_reset else "") + ("" if a.fragments == "on" else "_whole") + sfx
        return {"policy": pol, "k": a.k, "eager_reset": a.eager_reset, "fragments": a.fragments == "on", "prefill_blocks_decode": a.fragments == "off" or a.k == 0,
                "loop": "s2_scheduler.S2Scheduler: per boundary one admission piece (reset | chunk i | last chunk + migration; whole admission with fragments off) "
                        "then up to k batched steps; packing: pool with most active rows, lowest row; end at the step boundary (stop token, max_tokens, "
                        "position 32767, timeout), row released at once",
                "token_pick": "sampling.greedy (topk 64 first index) unless the request carries non-greedy SamplingParams (sampling.RowSampler); "
                              "dry: params recorded, fake pick"} | base
    return {"policy": "S1_fixed_cohort", "k": None, "engine": "batchB", "slots": a.slots,
            "batch": "DEC-090 alternative B: one resident state set per slot, the sealed B=1 kernels run once per active slot (time slicing, no batch axis)",
            "prefill_blocks_decode": True, "cohort": "all slots free -> up to min(slots, queued) requests; serial U22 + prefill + token 1 per row; decode steps until every row ends",
            "inactive_rows": "skipped (no EOS padding row, no compute, position unchanged); the DEC-090 section 5 padding-row rule is for alternative A",
            "token_time": "perf_counter_ns right after each row's pick inside the step (rows of one step run one after another)",
            "batch_engine": {"file": os.path.abspath(a.batch_engine), "sha256": file_sha(a.batch_engine)},
            "note": "no throughput gain expected (DEC-090 Alternatives B): scheduler / record skeleton for alternative A"}


def n_req_for(a, C: int) -> tuple[int, str]:
    if a.n_req == "rule":
        n, how = max(20, 4 * C), "max(20,4C)"
    else:
        n, how = int(a.n_req), "override (not DEC-089 section 3)"
    if n < C or n % C:
        raise SetupError(f"N_req {n} is not a positive multiple of C={C} (N_req / C requests per client)")
    return n, how


# ------------------------------------------------------------------------------------------------------ inputs, levers
def input_file(dirs: list[str], letter: str) -> str:
    for d in dirs:
        p = os.path.join(d, f"inputs_{letter}.json")
        if os.path.exists(p):
            return p
    raise SetupError(f"inputs_{letter}.json not in any of {dirs}")

LONG_CERT_BASE = 4608  # state.CERTIFIED_MAX_TOKENS of the sealed engine (design 2.4)
LONG_CERT: dict = {"limit": None, "verdict": None}  # set by --long-cert-verdict (DEC-091 PASS for 16K and 32K)


def load_long_cert(path: str) -> None:
    """DEC-091 section 8: rows above the sealed 4,608 limit only with a judge_long verdict whose 16K and 32K classes both PASS (VER-17)."""
    with open(path, encoding="utf-8") as f:
        v = json.load(f)
    st = {c: (v.get("classes", {}).get(c) or {}).get("status") for c in ("16K", "32K")}
    if st != {"16K": "PASS", "32K": "PASS"}:
        raise SetupError(f"--long-cert-verdict {path}: classes {st}, both must be PASS")
    LONG_CERT.update(limit=32768, verdict={"file": os.path.abspath(path), "sha256": file_sha(path), "classes": st, "tol": v.get("tol")})



def resolve_entry(rm, dirs: list[str], entry: str, out_len: int) -> list[dict]:
    """Inputs of one entry; check_limit on every one (refusal = 'uncertified')."""
    base, _, ln = entry.partition(":")
    if not base or not base[0].isalpha():
        raise SetupError(f"entry {entry!r}")
    path = input_file(dirs, base[0])
    if len(base) == 1:
        with open(path, encoding="utf-8") as f:
            names = sorted((s["name"] for s in json.load(f)["sequences"] if s["name"][0] == base and s["name"][1:].isdigit()), key=lambda n: int(n[1:]))
        if not names:
            raise SetupError(f"no inputs of class {base} in {path}")
    else:
        names = [base]
    out = []
    for nm in names:
        try:
            ids = rm.load_ids(os.path.dirname(path), nm)
        except rm.SetupError as ex:
            raise SetupError(str(ex))
        plen = int(ln) if ln else len(ids)
        if not 1 <= plen <= len(ids):
            raise SetupError(f"{entry}: prompt length {plen} outside [1, {len(ids)}] of {nm}")
        rows = plen + out_len - 1  # rows written: prompt + decode inputs (last pick never fed back), as run_model.run_greedy
        if LONG_CERT["limit"] is not None and rows > LONG_CERT_BASE:
            if rows > LONG_CERT["limit"]:
                raise SetupError(f"{nm}: {rows} rows > {LONG_CERT['limit']} (engine KV capacity, DEC-091 certified classes)")
        else:
            try:
                rm.check_limit(rows)
            except rm.SetupError as ex:
                raise SetupError(f"uncertified: cell input {nm} (entry {entry}) {ex}; not run until the length class passes the DEC-089 section 7 accuracy gate")
        idx = int(nm[1:]) if nm[1:].isdigit() else -1
        if (LONG_CERT["verdict"] or {}).get("uncertified_smoke") and idx in (0, 1):  # TASK-114 smoke: accuracy-set names stay out
            raise SetupError(f"{nm}: accuracy-set input (index 0 / 1) refused under --long-smoke-uncertified")
        out.append({"name": nm, "prompt_len": plen, "full_len": len(ids), "ids": ids[:plen], "ids_sha256": rm.ids_sha(ids[:plen]), "file": path,
                    "accuracy_set": idx in (0, 1) and plen == len(ids)})  # DEC-090 section 7: index 0 / 1 of each length class, whole input
    return out


def read_levers(path: str | None, lever_names: tuple[str, ...]) -> dict:
    text = None
    if path:
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            raise SetupError(f"--levers-env {path}: {e}")
        kv = {}
        for ln in text.splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            ln = ln[7:].strip() if ln.startswith("export ") else ln
            k, sep, v = ln.partition("=")
            k, v = k.strip(), v.strip().strip("'\"")
            if not sep or not k.startswith(("T105_", "T106_")):
                raise SetupError(f"--levers-env line {ln!r}: only T105_* / T106_* KEY=VALUE")
            kv[k] = v
        for k in [k for k in os.environ if k.startswith(("T105_", "T106_"))]:
            del os.environ[k]
        os.environ.update(kv)
    eff = {k: os.environ[k] for k in sorted(os.environ) if k.startswith(("T105_", "T106_"))}
    vals = [os.environ.get(k, "0") == "1" for k in lever_names]
    cs = os.environ.get("T106_CS_SITES", "")
    if all(vals) and cs == CS_SITES_ON:
        cfg = "on14"
    elif not any(vals) and not cs:
        cfg = "off"
    else:
        raise SetupError(f"lever setting {eff} is neither all 14 on (+ T106_CS_SITES={CS_SITES_ON}) nor all off (DEC-088 supported combinations)")
    if os.environ.get("T105_TRACE_RUN"):
        raise SetupError("T105_TRACE_RUN is set (profiler process only)")
    return {"file": os.path.abspath(path) if path else None, "file_text": text, "file_sha256": file_sha(path) if path else None, "effective": eff,
            "config": cfg, "T106_CS_SITES": cs}


# ------------------------------------------------------------------------------------------------------ engines
def resident_groups(e, Resident) -> dict:
    """Logical bytes (Resident.nbytes, engine.py:138-141) by group; weights = every Resident reachable from Engine.w / shared / rope."""
    g = {"kv": sum(r.nbytes for pair in e.st["kv"].values() for r in pair), "ck": sum(r.nbytes for r in e.st["ck"].values()),
         "tail": sum(r.nbytes for r in e.st["tail"].values()), "ssm": e.st["ssm"].nbytes if e.st["ssm"] is not None else 0,
         "conv": e.st["conv"].nbytes if e.st["conv"] is not None else 0}
    seen, w = set(), 0

    def walk(x):
        nonlocal w
        if isinstance(x, Resident):
            if id(x) not in seen:
                seen.add(id(x))
                w += x.nbytes
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk([e.w, e.shared, e.rope])
    g["weights"] = w
    st = sum(g[k] for k in ("kv", "ck", "tail", "ssm", "conv"))
    return {"bytes": g, "state_total": st, "total": st + w, "weight_residents": len(seen), "state_residents": len(e.residents),
            "note": "logical bytes, fixed-capacity preallocation (independent of the input length); device padding / programs / memo operands not included"}


class RealEngine:
    dry = False

    def __init__(self, a, rm):
        self.a, self.rm, self.eng = a, rm, rm.eng
        if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
            raise SetupError("FURIOSA_TORCH_PROFILE must be 'warn' before the furiosa import (KN-013)")
        os.makedirs(a.failure_dir, exist_ok=True)
        self.rt = self.eng.Runtime(False, code_root=a.code_root, device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir,
                                   threads=a.threads, log_path=None)
        self.torch = self.rt.torch
        self.e = self.eng.Engine(self.rt, list(range(self.eng.S.NUM_LAYERS)), a.sdk_layout, a.snapshot)

    def load(self) -> dict:
        self.e.load()
        out = {"rss_hwm_gib": self.rt.rss_gib(), "phases": [{k: p.get(k) for k in ("phase", "layer", "seconds", "rss_hwm_gib")} for p in self.rt.phases],
               "fusion": str(self.rt.fusion)}
        self.rt.phases.clear()
        return out

    def reset(self):
        self.e.start_request()

    def prefill(self, ids):
        return self.e.prefill(ids)

    def decode(self, tok: int, pos: int):
        return self.e.decode(tok, pos)

    def pick(self, lg) -> int:
        return int(self.torch.topk(lg, TOPK)[1][0])

    def nonfinite(self, lg) -> int:
        return int((~self.torch.isfinite(lg)).sum())

    def take_phases(self) -> dict:
        ph = self.rt.phases
        out = {"prefill_chunks": [{"chunk": p.get("chunk"), "P": p.get("P"), "n": p.get("n"), "seconds": p["seconds"]} for p in ph if p["phase"] == "prefill_chunk"],
               "reset_U22_s": [p["seconds"] for p in ph if p["phase"] == "reset_state_U22"],
               "collective_mismatch": sum(1 for p in ph if p.get("static_collectives_match") is False), "phase_errors": [p["error"] for p in ph if "error" in p]}
        ph.clear()
        return out

    def residents(self) -> dict:
        return resident_groups(self.e, self.eng.Resident)

    def compile_state(self) -> dict:
        rt = self.rt
        return {"cache_files": rt.ru.count_files(self.a.cache_dir), "new_failure_entries": len(rt.new_failure_entries()), "engine_exceptions": rt.exceptions}

    def close(self):
        self.e.close()
        self.rt.close()


class FakeEngine:
    """--dry-schedule: sleeps instead of kernels; tokens are a deterministic function of (previous token, position); residents from the engine.py _init_state
    shapes (state.py constants), weights 0. Same method surface as RealEngine."""
    dry = True

    def __init__(self, a, rm):
        self.a, self.S = a, rm.S
        self.pos, self.ph, self.fail_next = 0, [], False

    def load(self) -> dict:
        time.sleep(0.2)
        return {"rss_hwm_gib": None, "phases": [], "fusion": "dry"}

    def reset(self):
        time.sleep(0.002)
        self.ph.append(("reset", 0.002))
        self.pos = 0

    def prefill(self, ids):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("dry injected failure: failed to allocate device memory (fake)")
        for ci, ch in enumerate(self.S.plan_chunks(len(ids))):
            s = ch.P * self.a.dry_prefill_us_per_tok * 1e-6
            time.sleep(s)
            self.ph.append(("chunk", {"chunk": ci, "P": ch.P, "n": ch.n, "seconds": round(s, 4)}))
        self.pos = len(ids)
        return (sum(ids[-8:]) * 31 + len(ids)) % 248000

    def decode(self, tok: int, pos: int):
        if pos != self.pos:
            raise RuntimeError(f"decode position {pos} != {self.pos}")
        time.sleep(self.a.dry_decode_ms * 1e-3)
        self.pos += 1
        return (tok * 1103515245 + pos) % 248000

    def pick(self, lg) -> int:
        return int(lg)

    def nonfinite(self, lg) -> int:
        return 0

    def take_phases(self) -> dict:
        out = {"prefill_chunks": [v for k, v in self.ph if k == "chunk"], "reset_U22_s": [v for k, v in self.ph if k == "reset"], "collective_mismatch": 0,
               "phase_errors": []}
        self.ph = []
        return out

    def residents(self) -> dict:
        S = self.S
        n_att = sum(S.is_attention(l) for l in range(S.NUM_LAYERS))
        g = {"kv": n_att * 2 * S.NB * 1 * 2 * 256 * 2, "ck": n_att * (S.GCAP + 1) * 128 * 2, "tail": n_att * 4 * 128 * 2, "ssm": S.MC * 32 * 128 * 128 * 4,
             "conv": S.MC * 3 * 8192 * 2, "weights": 0}
        st = sum(v for k, v in g.items() if k != "weights")
        return {"bytes": g, "state_total": st, "total": st, "weight_residents": 0, "state_residents": 3 * n_att + 2, "note": "dry: state from engine.py _init_state shapes, weights not loaded"}

    def compile_state(self) -> dict:
        return {"cache_files": None, "new_failure_entries": 0, "engine_exceptions": 0}

    def close(self):
        pass


batch_mod = None  # engine/batch_engine.py (batchB) or engine/batch_engine_a.py (batchA), loaded in execute


def load_batch_module(path: str, name: str = "t107_batch_engine"):
    if not os.path.isfile(path):
        raise SetupError(f"batch engine {path}: not a file")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def batch_residents(be, base: dict) -> dict:
    """Resident.nbytes of every slot's state (BatchEngine.slot_bytes) summed by group; weights from the B=1 grouping `base`."""
    per = [be.slot_bytes(s) for s in range(len(be.slots))]
    g = {k: sum(p[k] for p in per) for k in per[0]}
    g["weights"] = base["bytes"]["weights"]
    st = sum(v for k, v in g.items() if k != "weights")
    return {"bytes": g, "state_total": st, "total": st + g["weights"], "weight_residents": base["weight_residents"],
            "state_residents": sum(len(sl.residents) for sl in be.slots), "slots": len(per), "per_slot_bytes": per, "per_slot_total": [sum(p.values()) for p in per],
            "note": base["note"] + "; batchB: state bytes summed over the slots (one resident set per slot)"}


class _Slots:
    """--engine batchB surface over self.be (batch_engine.BatchEngine): slot-addressed reset / prefill, step over active slots, release."""
    be = None

    def reset(self, slot: int):
        self.be.reset(slot)

    def prefill(self, slot: int, ids):
        return self.be.prefill(slot, ids)

    def step(self, slots, toks, on_row):
        return self.be.step(slots, toks, on_row)

    def release(self, slot: int):
        self.be.release(slot)

    @property
    def running(self):
        return self.be.running

    def residents(self) -> dict:
        return batch_residents(self.be, super().residents())


class RealBatchEngine(_Slots, RealEngine):
    """--engine batchB: RealEngine + batch_engine.BatchEngine over its Engine; slots 1..R-1 are made right after Engine.load, inside the load window."""

    def load(self) -> dict:
        out = super().load()
        self.be = batch_mod.BatchEngine(self.e, self.a.slots)
        out["slots"] = {"count": self.a.slots, "rss_hwm_gib": self.rt.rss_gib(),
                        "phases": [{k: p.get(k) for k in ("phase", "slot", "seconds", "rss_hwm_gib")} for p in self.rt.phases]}
        self.rt.phases.clear()
        return out


class _FakeRes:
    __slots__ = ("name", "nbytes", "owner")

    def __init__(self, name: str, nbytes: int):
        self.name, self.nbytes, self.owner = name, nbytes, None


class FakeCore:
    """--dry-schedule --engine batchB: the Engine fields / methods BatchEngine touches (st, residents, req, inject, rt.phase, _init_state, start_request,
    prefill, decode), sleeping like FakeEngine and returning the same tokens. Every state object records the RequestState that prefilled it, and decode
    raises when the bound state belongs to another request: a wrong slot swap in BatchEngine fails the dry run."""

    def __init__(self, fe: "FakeBatchEngine"):
        self.fe, self.S = fe, fe.S
        self.st = {"kv": {}, "ck": {}, "tail": {}, "ssm": None, "conv": None}
        self.residents, self.req, self.inject = [], None, None
        self.rt = type("FakeRt", (), {"phase": staticmethod(lambda name, **info: contextlib.nullcontext())})()
        self._init_state()

    def _init_state(self):  # shapes of Engine._init_state (engine.py:1070-1083), state.py constants
        S = self.S
        for l in range(S.NUM_LAYERS):
            if S.is_attention(l):
                self.st["kv"][l] = (_FakeRes(f"L{l}.k_cache", S.NB * 2 * 256 * 2), _FakeRes(f"L{l}.v_cache", S.NB * 2 * 256 * 2))
                self.st["tail"][l] = _FakeRes(f"L{l}.tail_k", 4 * 128 * 2)
                self.st["ck"][l] = _FakeRes(f"L{l}.ck_cache", (S.GCAP + 1) * 128 * 2)
        self.st["ssm"] = _FakeRes("gdn.ssm_cache", S.MC * 32 * 128 * 128 * 4)
        self.st["conv"] = _FakeRes("gdn.conv_cache", S.MC * 3 * 8192 * 2)
        self.residents = [r for l in self.st["kv"].values() for r in l] + list(self.st["tail"].values()) + list(self.st["ck"].values())
        self.residents += [self.st["ssm"], self.st["conv"]]

    def start_request(self):
        time.sleep(0.002)
        self.fe.ph.append(("reset", 0.002))
        for r in self.residents:
            r.owner = None
        self.req = self.S.RequestState(None)

    def prefill(self, ids):
        req = self.req
        if req is None or req.pos != 0:
            raise RuntimeError("prefill needs a fresh request")
        if self.fe.fail_next:
            self.fe.fail_next = False
            raise RuntimeError("dry injected failure: failed to allocate device memory (fake)")
        for r in self.residents:
            r.owner = req
        for ci, ch in enumerate(self.S.plan_chunks(len(ids))):
            s = ch.P * self.fe.a.dry_prefill_us_per_tok * 1e-6
            time.sleep(s)
            self.fe.ph.append(("chunk", {"chunk": ci, "P": ch.P, "n": ch.n, "seconds": round(s, 4)}))
        req.pos, req.ids = len(ids), list(ids)
        return (sum(ids[-8:]) * 31 + len(ids)) % 248000

    def decode(self, tok: int, pos: int):
        req = self.req
        if req is None or pos != req.pos:
            raise RuntimeError(f"decode position {pos} != {None if req is None else req.pos}")
        st_objs = [r for pair in self.st["kv"].values() for r in pair] + [self.st["ssm"], self.st["conv"], *self.st["ck"].values(), *self.st["tail"].values()]
        bad = [r.name for r in st_objs + self.residents if r.owner is not req]
        if bad:
            raise RuntimeError(f"fake state of another request bound: {bad[:3]}")
        time.sleep(self.fe.a.dry_decode_ms * 1e-3)
        req.pos += 1
        req.ids.append(int(tok))
        return (tok * 1103515245 + pos) % 248000


class FakeBatchEngine(_Slots, FakeEngine):
    """--dry-schedule --engine batchB: the real BatchEngine (batch_engine.py) over FakeCore."""

    def load(self) -> dict:
        out = super().load()
        self.be = batch_mod.BatchEngine(FakeCore(self), self.a.slots)
        out["slots"] = {"count": self.a.slots}
        return out


def batcha_residents(bea, base: dict) -> dict:
    """Staging = the B=1 state groups of `base` (Engine residents) + the decode pools (BatchEngineA.pool_bytes, Resident.nbytes), logical bytes."""
    pool = bea.pool_bytes()
    st = base["state_total"] + sum(pool.values())
    return {"bytes": dict(base["bytes"]), "pool_bytes": pool, "staging_state_total": base["state_total"], "state_total": st, "total": st + base["bytes"]["weights"],
            "weight_residents": base["weight_residents"], "state_residents": base["state_residents"], "pools": list(bea.sizes),
            "note": base["note"] + "; batchA: bytes = staging (the B=1 residents), pool_bytes = decode pools (DEC-090 section 1)"}


class _RowsA:
    """--engine batchA surface over self.bea (batch_engine_a.BatchEngineA): admit / decode_batch / release by row."""
    bea = None

    def admit(self, row: int, ids):
        return self.bea.admit(row, ids)

    def decode_batch(self, toks, active):
        return self.bea.decode_batch(toks, active)

    def release(self, row: int):
        self.bea.release(row)

    def residents(self) -> dict:
        return batcha_residents(self.bea, super().residents())


class RealBatchEngineA(_RowsA, RealEngine):
    """--engine batchA: RealEngine + batch_engine_a.BatchEngineA over its Engine; the pools are made right after Engine.load, inside the load window."""

    def load(self) -> dict:
        out = super().load()
        kw = {k: True for k, on in (("lite_staging", self.a.lite_staging), ("device_reset", self.a.device_reset)) if on}  # TASK-109 options only when on
        self.bea = batch_mod.BatchEngineA(self.e, self.a.slots, **kw)
        out["pools"] = {"slots": self.a.slots, "sizes": list(self.bea.sizes), "rss_hwm_gib": self.rt.rss_gib(),
                        "phases": [{k: p.get(k) for k in ("phase", "pool", "B", "seconds", "rss_hwm_gib")} for p in self.rt.phases]}
        self.rt.phases.clear()
        return out


class FakeBatchEngineA(_RowsA, FakeEngine):
    """--dry-schedule --engine batchA: the real BatchEngineA (batch_engine_a.py) over its FakeBackend (region owner tracking, sleeps)."""

    def load(self) -> dict:
        out = super().load()
        kw = {"device_reset_ms": self.a.dry_device_reset_ms} if self.a.device_reset else {}
        self.fb = batch_mod.FakeBackend(batch_mod.POOL_SPLIT[self.a.slots], self.S, self.a.dry_decode_ms, self.a.dry_prefill_us_per_tok, **kw)
        self.bea = batch_mod.BatchEngineA(None, self.a.slots, backend=self.fb)
        out["pools"] = {"slots": self.a.slots, "sizes": list(self.bea.sizes)}
        return out

    def arm_fail(self):
        self.fb.fail_next = True

    def take_phases(self) -> dict:
        self.ph = list(self.fb.ph)
        self.fb.ph.clear()
        return super().take_phases()


# ------------------------------------------------------------------------------------------------------ environment (DEC-089 section 9)
def host_record() -> dict:
    cpu = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), None)
        with open("/proc/meminfo", encoding="utf-8") as f:
            mem = next((int(ln.split()[1]) for ln in f if ln.startswith("MemTotal:")), None)
    except OSError:
        mem = None
    return {"node": platform.node(), "kernel": platform.release(), "cpu_model": cpu, "cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)),
            "mem_total_kb": mem, "load": os.getloadavg()}


def code_record(code_root: str) -> dict:
    files = {}
    for sub in ("engine", "kernels", "runner", "host"):
        d = os.path.join(code_root, sub)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".py"):
                    files[f"{sub}/{fn}"] = file_sha(os.path.join(d, fn))
    try:
        commit = subprocess.run(["git", "-C", code_root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        commit = None
    return {"root": os.path.abspath(code_root), "engine_py_sha256": files.get("engine/engine.py"), "git_commit": commit or "unavailable (not a git tree)",
            "files": files, "bench": {fn: file_sha(os.path.join(HERE, fn)) for fn in ("serve_bench.py", "smi_sampler.py", "bench_stats.py")}}


def job_record() -> dict:
    env = {k: v for k, v in os.environ.items() if k.startswith("JOB_")}
    meta = None
    if env.get("JOB_DIR"):
        try:
            with open(os.path.join(env["JOB_DIR"], "meta.json"), encoding="utf-8") as f:
                m = json.load(f)
            meta = {k: m.get(k) for k in ("name", "task", "npu", "rss_cap_kb", "timeout_s", "argv", "cmd") if k in m}
        except (OSError, ValueError):
            meta = None
    return {"env": env, "meta": meta, "id": env.get("JOB_NAME")}


def environment(a, rm, levers: dict, cells: list[dict]) -> dict:
    ru = rm.eng._load("t103_run_unit", os.path.join(a.code_root, "runner", "run_unit.py"))  # same module name Runtime uses (engine.py:204)
    in_files = sorted({i["file"] for c in cells for i in c["inputs"]})
    snap_cfg = os.path.join(a.snapshot, "config.json")
    smi = {"note": "dry: not read"} if a.dry_schedule else ru.smi_versions()
    if not a.dry_schedule:
        try:
            p = subprocess.run(["furiosa-smi", "ps"], capture_output=True, text=True, timeout=30)
            smi["ps_at_start"] = (p.stdout + p.stderr)[:4000]
        except (OSError, subprocess.TimeoutExpired) as e:
            smi["ps_at_start"] = f"{type(e).__name__}: {e}"
    return {"utc": ru.utc(), "argv": sys.argv, "pid": os.getpid(), "python": sys.version, "executable": sys.executable, "packages": ru.package_versions(),
            "furiosa_smi": smi, "driver": "see furiosa_smi.version / info text (which prints firmware vs driver is unconfirmed, run_unit.py:143-146)",
            "host": host_record(), "job": job_record(), "code": code_record(a.code_root), "levers": levers,
            "model": {"snapshot": a.snapshot, "config_sha256": file_sha(snap_cfg), "sdk_layout": a.sdk_layout,
                      "sdk_layout_json_sha256": {fn: file_sha(os.path.join(a.sdk_layout, fn)) for fn in (sorted(os.listdir(a.sdk_layout)) if os.path.isdir(a.sdk_layout) else []) if fn.endswith(".json")}},
            "cache": {"dir": a.cache_dir, "ensure": a.ensure, "failure_dir": a.failure_dir},
            "inputs": {p: file_sha(p) for p in in_files}, "tol": {"file": a.tol, "sha256": file_sha(a.tol)},
            "golden_manifest": {"file": a.golden_manifest, "sha256": file_sha(a.golden_manifest)},
            "env": {k: v for k, v in os.environ.items() if k.startswith(("FURIOSA", "NPU", "OMP_", "MKL_", "OPENBLAS_", "PYTHON", "HF_", "RUST_"))},
            "gc": {"enabled": __import__("gc").isenabled(), "threshold": __import__("gc").get_threshold()}}


# ------------------------------------------------------------------------------------------------------ recorder, samplers
class Recorder:
    def __init__(self, path: str):
        self.f = open(path, "a", encoding="utf-8")

    def put(self, kind: str, **rec):
        self.f.write(json.dumps({"kind": kind, **rec}, ensure_ascii=False, default=str) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


class RssThread:
    """--sampler off: VmRSS / VmHWM of this process every second (rss.jsonl)."""

    def __init__(self, path: str, interval: float):
        self.path, self.interval, self.stop_ev = path, interval, threading.Event()
        self.th = threading.Thread(target=self.run, name="rss_sampler", daemon=True)

    def run(self):
        with open(self.path, "a", encoding="utf-8") as f:
            while not self.stop_ev.is_set():
                f.write(json.dumps({"t_ns": time.time_ns(), "perf_ns": pc(), **proc_mem()}) + "\n")
                f.flush()
                self.stop_ev.wait(self.interval)

    def start(self):
        self.th.start()

    def stop(self):
        self.stop_ev.set()
        self.th.join(5)


def start_sampler(a) -> tuple[subprocess.Popen, object]:
    path = os.path.join(a.out_dir, "sampler.jsonl")
    cmd = [sys.executable, os.path.join(HERE, "smi_sampler.py"), "--out", path, "--devices", a.sampler_devices, "--interval", str(a.sampler_interval),
           "--watch-pid", str(os.getpid())] + (["--fake"] if a.dry_schedule else [])
    err = open(os.path.join(a.out_dir, "sampler.stderr"), "a", encoding="utf-8")
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err)
    t_end = time.monotonic() + 60
    while time.monotonic() < t_end:  # first sample written before the idle window opens
        if p.poll() is not None:
            raise SetupError(f"sampler exited rc={p.returncode} (see sampler.stderr)")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                if any('"kind": "sample"' in ln for ln in f):
                    return p, err
        time.sleep(0.1)
    raise SetupError("sampler wrote no sample within 60 s")


def stop_sampler(p: subprocess.Popen, err) -> int | None:
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(15)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(5)
    err.close()
    return p.returncode


# ------------------------------------------------------------------------------------------------------ requests and cells
class ReqTimeout(Exception):
    pass


def classify(ex: BaseException) -> str:
    if isinstance(ex, ReqTimeout):
        return "timeout"
    return "oom" if OOM_RE.search(f"{type(ex).__name__}: {ex}") else "exception"


class ConsecFailAbort(Exception):
    """--max-consec-fail reached; the abort line is already in bench.jsonl."""


class FailStreak:
    """--max-consec-fail N (FAIL-069): failed requests in a row over the whole run (every cell, warm-up included, B=1 and batch paths, soak); a successful
    request resets the count. The N-th failure in a row writes the abort line (flushed at once) and raises ConsecFailAbort (execute writes end, exit 1)."""

    def __init__(self, n: int, rec: Recorder):
        self.n, self.rec, self.last = n, rec, collections.deque(maxlen=max(n, 1))

    def note(self, cell: dict, out: dict) -> None:
        if self.n <= 0:
            return
        f = out["failure"]
        if f is None:
            self.last.clear()
            return
        self.last.append({"type": f["type"], "text": f["text"][:300], "cell_id": cell["cell_id"], "req_id": out["req_id"], "warmup": out["warmup"]})
        if len(self.last) >= self.n:
            self.rec.put("abort", reason="consecutive_failures", n=self.n, last_failures=list(self.last), cell_index=cell["cell_index"],
                         cell_id=cell["cell_id"], **stamp())
            raise ConsecFailAbort(f"{self.n} requests in a row failed (last in cell {cell['cell_id']}: {f['text'][:200]})")


fail_streak: FailStreak | None = None  # bound in execute once bench.jsonl is open


def serve(a, en, rec: Recorder, cell: dict, r: dict, step_ctr: list) -> dict:
    """One request on the B=1 engine: U22 reset -> prefill -> pick token 1 -> L_out - 1 decode steps. Token time = perf_counter_ns right after the host int."""
    inp = r["input"]
    t_start = pc()
    t_tok, toks, steps = [], [], {"step": [], "active_rows": [], "prefill_P": [], "wall_ns": [], "nonfinite": []}
    parts = {"wait": t_start - r["t_arr"], "row_wait": None, "reset_U22": None, "prefill": None, "first_pick": None, "interleaved_decode": 0, "migration": None}
    fail, nf_prefill = None, None
    try:
        if parts["wait"] / 1e9 > a.timeout_s:  # waited past the timeout in the queue: not served
            raise ReqTimeout(f"queue wait {parts['wait'] / 1e9:.1f} s > {a.timeout_s} s before the request started")
        a0 = pc()
        en.reset()
        a1 = pc()
        lg = en.prefill(inp["ids"])
        a2 = pc()
        tok = en.pick(lg)
        t = pc()
        toks.append(tok)
        t_tok.append(t)
        parts.update(reset_U22=a1 - a0, prefill=a2 - a1, first_pick=t - a2)
        nf_prefill = en.nonfinite(lg) if a.nan_check == "on" else None
        pos = len(inp["ids"])
        for _ in range(a.out_len - 1):
            s0 = pc()
            if (s0 - r["t_arr"]) / 1e9 > a.timeout_s:
                fail = {"type": "timeout", "text": f"{(s0 - r['t_arr']) / 1e9:.1f} s since t_arr > {a.timeout_s} s after {len(toks)} tokens"}
                break
            lg = en.decode(tok, pos)
            tok = en.pick(lg)
            s1 = pc()
            toks.append(tok)
            t_tok.append(s1)
            pos += 1
            step_ctr[0] += 1
            steps["step"].append(step_ctr[0])
            steps["active_rows"].append(1)
            steps["prefill_P"].append(None)
            steps["wall_ns"].append(s1 - s0)
            steps["nonfinite"].append(en.nonfinite(lg) if a.nan_check == "on" else None)
    except Exception as ex:  # noqa: BLE001 - per-request failure (DEC-089 section 6), next request resets the state
        fail = {"type": classify(ex), "text": f"{type(ex).__name__}: {str(ex)[:2000]}", "traceback": traceback.format_exc()[-4000:]}
    ph = en.take_phases()
    out = {"cell_id": cell["cell_id"], "req_id": r["req_id"], "client": r["client"], "k": r["k"], "warmup": r["warmup"], "input": inp["name"],
           "prompt_len": inp["prompt_len"], "input_ids_sha256": inp["ids_sha256"], "accuracy_set": inp["accuracy_set"], "t_arr_ns": r["t_arr"],
           "t_start_ns": t_start, "t_tok_ns": t_tok, "n_tokens": len(toks), "out_len": a.out_len, "tokens": toks, "tokens_sha256": rm_ids_sha(toks),
           "ttft_parts_ns": parts, "prefill_phases": ph, "nonfinite_prefill": nf_prefill, "steps": steps, "failure": fail}
    rec.put("request", **out)
    fail_streak.note(cell, out)
    return out


rm_ids_sha = None  # run_model.ids_sha, bound in main after the engine code import


def run_cell(a, en, rec: Recorder, cell: dict, step_ctr: list) -> dict:
    inputs, C = cell["inputs"], cell["C"]
    cs0 = en.compile_state()  # outside the stamped cell interval (a cache walk can take seconds)
    st0 = stamp()
    rec.put("cell_start", **{k: v for k, v in cell.items() if k != "inputs"}, inputs=[{k: i[k] for k in ("name", "prompt_len", "ids_sha256", "accuracy_set")} for i in inputs],
            **st0, load1=os.getloadavg()[0], mem=proc_mem(), compile_state=cs0)
    attempted = failed = 0
    for w in range(cell["warmup"]):
        serve(a, en, rec, cell, {"req_id": f"w{w}", "client": -1, "k": w, "warmup": True, "t_arr": pc(), "input": inputs[w % len(inputs)]}, step_ctr)
    q = collections.deque()
    arrivals = 0
    soak_end = None

    def arrive(client: int, k: int):
        nonlocal arrivals
        q.append({"req_id": arrivals, "client": client, "k": k, "warmup": False, "t_arr": pc(), "input": inputs[arrivals % len(inputs)]})
        arrivals += 1

    for c in range(C):
        arrive(c, 0)
    if a.soak_minutes > 0:
        soak_end = pc() + int(a.soak_minutes * 60e9)
    while q:
        r = q.popleft()
        if (cell["cell_index"], r["req_id"]) in a.dry_fail_set and isinstance(en, FakeEngine):
            en.fail_next = True
        out = serve(a, en, rec, cell, r, step_ctr)
        attempted += 1
        failed += out["failure"] is not None
        more = (pc() < soak_end) if soak_end is not None else (r["k"] + 1 < cell["per_client"])
        if more:
            arrive(r["client"], r["k"] + 1)
    st1 = stamp()
    rec.put("cell_end", cell_id=cell["cell_id"], **st1, load1=os.getloadavg()[0], mem=proc_mem(), compile_state=en.compile_state(), attempted=attempted,
            failed=failed, planned=None if soak_end is not None else cell["n_req"])
    return {"attempted": attempted, "failed": failed}


def fail_rec(ex: BaseException) -> dict:
    return {"type": classify(ex), "text": f"{type(ex).__name__}: {str(ex)[:2000]}", "traceback": traceback.format_exc()[-4000:]}


def serve_cohort(a, en, rec: Recorder, cell: dict, cohort: list[dict], step_ctr: list, cohort_id, on_done) -> None:
    """--engine batchB, S1: request j of the cohort on slot j. Serial per row: U22 of its slot -> prefill -> pick token 1; then decode steps over the rows
    still running (ascending slot order, inactive slots skipped) until each row has L_out tokens. Token time = perf_counter_ns right after that row's pick.
    A failing row (exception, timeout checked before every step) is recorded and its slot released; the other rows go on."""
    t_start = pc()
    rows = [{"r": r, "slot": j, "toks": [], "t_tok": [], "tok": None, "fail": None, "nf_prefill": None, "ph": None, "mis": 0, "perr": [],
             "steps": {"step": [], "active_rows": [], "prefill_P": [], "wall_ns": [], "row_ns": [], "nonfinite": []},
             "parts": {"wait": t_start - r["t_arr"], "row_wait": None, "reset_U22": None, "prefill": None, "first_pick": None, "interleaved_decode": 0,
                       "migration": None}} for j, r in enumerate(cohort)]

    def finish(row):
        en.release(row["slot"])
        r, inp, ph = row["r"], row["r"]["input"], row["ph"]
        ph["collective_mismatch"] += row["mis"]
        ph["phase_errors"] += row["perr"]
        toks = row["toks"]
        out = {"cell_id": cell["cell_id"], "req_id": r["req_id"], "client": r["client"], "k": r["k"], "warmup": r["warmup"], "input": inp["name"],
               "prompt_len": inp["prompt_len"], "input_ids_sha256": inp["ids_sha256"], "accuracy_set": inp["accuracy_set"], "t_arr_ns": r["t_arr"],
               "t_start_ns": t_start, "t_tok_ns": row["t_tok"], "n_tokens": len(toks), "out_len": a.out_len, "tokens": toks, "tokens_sha256": rm_ids_sha(toks),
               "ttft_parts_ns": row["parts"], "prefill_phases": ph, "nonfinite_prefill": row["nf_prefill"], "steps": row["steps"], "failure": row["fail"],
               "engine": "batchB", "slot": row["slot"], "cohort": cohort_id, "cohort_size": len(rows)}
        rec.put("request", **out)
        if on_done is not None:
            on_done(r, out)
        fail_streak.note(cell, out)

    live = []
    for row in rows:
        r, s = row["r"], row["slot"]
        a0 = pc()
        row["parts"]["row_wait"] = a0 - t_start
        try:
            if (a0 - r["t_arr"]) / 1e9 > a.timeout_s:  # waited past the timeout (queue + earlier rows' prefills): not served
                raise ReqTimeout(f"wait {(a0 - r['t_arr']) / 1e9:.1f} s > {a.timeout_s} s before the request's prefill started")
            if en.dry and (cell["cell_index"], r["req_id"]) in a.dry_fail_set:
                en.fail_next = True
            en.reset(s)
            a1 = pc()
            lg = en.prefill(s, r["input"]["ids"])
            a2 = pc()
            tok = en.pick(lg)
            t = pc()
            row["toks"].append(tok)
            row["t_tok"].append(t)
            row["tok"] = tok
            row["parts"].update(reset_U22=a1 - a0, prefill=a2 - a1, first_pick=t - a2)
            row["nf_prefill"] = en.nonfinite(lg) if a.nan_check == "on" else None
        except Exception as ex:  # noqa: BLE001 - per-request failure (DEC-089 section 6); the slot is reset at its next admission
            row["fail"] = fail_rec(ex)
        row["ph"] = en.take_phases()
        if row["fail"] is not None or len(row["toks"]) >= a.out_len:
            finish(row)
        else:
            live.append(row)
    while live:
        s0 = pc()
        for row in [x for x in live if (s0 - x["r"]["t_arr"]) / 1e9 > a.timeout_s]:
            row["fail"] = {"type": "timeout", "text": f"{(s0 - row['r']['t_arr']) / 1e9:.1f} s since t_arr > {a.timeout_s} s after {len(row['toks'])} tokens"}
            live.remove(row)
            finish(row)
        if not live:
            break
        step_ctr[0] += 1
        sid, n_act, by_slot, got, prev = step_ctr[0], len(live), {x["slot"]: x for x in live}, [], [s0]

        def on_row(s, lg):
            row = by_slot[s]
            tok = en.pick(lg)
            t = pc()
            row["toks"].append(tok)
            row["t_tok"].append(t)
            row["tok"] = tok
            row["steps"]["row_ns"].append(t - prev[0])
            row["steps"]["nonfinite"].append(en.nonfinite(lg) if a.nan_check == "on" else None)
            ph = en.take_phases()  # this row's decode phase (collective check, errors)
            row["mis"] += ph["collective_mismatch"]
            row["perr"] += ph["phase_errors"]
            got.append(row)
            prev[0] = pc()

        bad = []
        try:
            en.step([x["slot"] for x in live], [x["tok"] for x in live], on_row)
        except Exception as ex:  # noqa: BLE001 - the row that raised fails; rows after it in this step did not run and continue next step
            fr = fail_rec(ex)
            bad = [by_slot[en.running]] if en.running in by_slot else [x for x in live if x not in got]
            for row in bad:
                row["fail"] = fr
        s1 = pc()
        for row in got:
            st = row["steps"]
            st["step"].append(sid)
            st["active_rows"].append(n_act)
            st["prefill_P"].append(None)  # S1: no prefill chunk inside a decode step
            st["wall_ns"].append(s1 - s0)
        if bad:
            ph = en.take_phases()
            for row in bad:
                row["mis"] += ph["collective_mismatch"]
                row["perr"] += ph["phase_errors"]
        for row in [x for x in live if x in bad or len(x["toks"]) >= a.out_len]:
            live.remove(row)
            finish(row)


def serve_cohort_a(a, en, rec: Recorder, cell: dict, cohort: list[dict], step_ctr: list, cohort_id, on_done) -> None:
    """--engine batchA, S1 (DEC-090 section 5): request j of the cohort on row j. Serial per row: staging U22 -> sealed prefill -> migration into the row's pool
    region (parts timed inside BatchEngineA.admit) -> pick token 1; then batched steps over every row (rows not running = EOS padding rows) until each row has
    L_out tokens. A failing admission fails its row; a failing batched step fails every row still running (one device step serves them all)."""
    t_start = pc()
    rows = [{"r": r, "slot": j, "toks": [], "t_tok": [], "tok": None, "fail": None, "nf_prefill": None, "ph": None, "mis": 0, "perr": [],
             "steps": {"step": [], "active_rows": [], "prefill_P": [], "wall_ns": [], "pick_ns": [], "nonfinite": [], "pad_nonfinite": []},
             "parts": {"wait": t_start - r["t_arr"], "row_wait": None, "reset_U22": None, "prefill": None, "migration": None, "first_pick": None,
                       "interleaved_decode": 0}} for j, r in enumerate(cohort)]

    def finish(row):
        en.release(row["slot"])
        r, inp, ph = row["r"], row["r"]["input"], row["ph"]
        ph["collective_mismatch"] += row["mis"]
        ph["phase_errors"] += row["perr"]
        toks, loc = row["toks"], en.bea.rows[row["slot"]]
        out = {"cell_id": cell["cell_id"], "req_id": r["req_id"], "client": r["client"], "k": r["k"], "warmup": r["warmup"], "input": inp["name"],
               "prompt_len": inp["prompt_len"], "input_ids_sha256": inp["ids_sha256"], "accuracy_set": inp["accuracy_set"], "t_arr_ns": r["t_arr"],
               "t_start_ns": t_start, "t_tok_ns": row["t_tok"], "n_tokens": len(toks), "out_len": a.out_len, "tokens": toks, "tokens_sha256": rm_ids_sha(toks),
               "ttft_parts_ns": row["parts"], "prefill_phases": ph, "nonfinite_prefill": row["nf_prefill"], "steps": row["steps"], "failure": row["fail"],
               "engine": "batchA", "slot": row["slot"], "pool": loc.pool, "region": loc.region, "cohort": cohort_id, "cohort_size": len(rows)}
        rec.put("request", **out)
        if on_done is not None:
            on_done(r, out)
        fail_streak.note(cell, out)

    live = []
    for row in rows:
        r, s = row["r"], row["slot"]
        a0 = pc()
        row["parts"]["row_wait"] = a0 - t_start
        try:
            if (a0 - r["t_arr"]) / 1e9 > a.timeout_s:
                raise ReqTimeout(f"wait {(a0 - r['t_arr']) / 1e9:.1f} s > {a.timeout_s} s before the request's prefill started")
            if en.dry and (cell["cell_index"], r["req_id"]) in a.dry_fail_set:
                en.arm_fail()
            n0 = en.bea.steps
            lg = en.admit(s, r["input"]["ids"])
            row["parts"]["interleaved_decode"] = en.bea.steps - n0  # measured: batched steps between this admission's start and token 1 (S1: none can run)
            a1 = pc()
            tok = en.pick(lg)
            t = pc()
            la = en.bea.last_admit
            row["toks"].append(tok)
            row["t_tok"].append(t)
            row["tok"] = tok
            row["parts"].update(reset_U22=la["reset_U22_ns"], prefill=la["prefill_ns"], migration=la["migration_ns"], first_pick=t - a1)
            row["nf_prefill"] = en.nonfinite(lg) if a.nan_check == "on" else None
        except Exception as ex:  # noqa: BLE001 - per-request failure (DEC-089 section 6); the row is admitted again (staging reset + migration) next cohort
            row["fail"] = fail_rec(ex)
        row["ph"] = en.take_phases()
        if row["fail"] is not None or len(row["toks"]) >= a.out_len:
            finish(row)
        else:
            live.append(row)
    while live:
        s0 = pc()
        for row in [x for x in live if (s0 - x["r"]["t_arr"]) / 1e9 > a.timeout_s]:
            row["fail"] = {"type": "timeout", "text": f"{(s0 - row['r']['t_arr']) / 1e9:.1f} s since t_arr > {a.timeout_s} s after {len(row['toks'])} tokens"}
            live.remove(row)
            finish(row)
        if not live:
            break
        step_ctr[0] += 1
        sid, n_act = step_ctr[0], len(live)
        toks, act = [None] * a.slots, [False] * a.slots
        for x in live:
            toks[x["slot"]], act[x["slot"]] = x["tok"], True
        try:
            lgs = en.decode_batch(toks, act)
        except Exception as ex:  # noqa: BLE001 - one device step for every running row: all of them fail
            fr, ph = fail_rec(ex), en.take_phases()
            for row in list(live):
                row["fail"] = fr
                row["mis"] += ph["collective_mismatch"]
                row["perr"] += ph["phase_errors"]
                live.remove(row)
                finish(row)
            break
        s1 = pc()
        ls, ph = en.bea.last_step, en.take_phases()
        pad_nf = sum(n or 0 for n, x in zip(ls["nonfinite"], act) if not x)
        for row in sorted(live, key=lambda x: x["slot"]):
            tok = en.pick(lgs[row["slot"]])
            t = pc()
            row["toks"].append(tok)
            row["t_tok"].append(t)
            row["tok"] = tok
            st = row["steps"]
            st["step"].append(sid)
            st["active_rows"].append(n_act)
            st["prefill_P"].append(None)  # S1: no prefill chunk inside a decode step
            st["wall_ns"].append(s1 - s0)
            st["pick_ns"].append(t - s1)
            st["nonfinite"].append(ls["nonfinite"][row["slot"]] if a.nan_check == "on" else None)
            st["pad_nonfinite"].append(pad_nf if a.nan_check == "on" else None)
            row["mis"] += ph["collective_mismatch"]
            row["perr"] += ph["phase_errors"]
        for row in [x for x in live if len(x["toks"]) >= a.out_len]:
            live.remove(row)
            finish(row)


def run_cell_batch(a, en, rec: Recorder, cell: dict, step_ctr: list) -> dict:
    """--engine batchB / batchA, S1 fixed cohort (DEC-090 section 5): same closed loop as run_cell (C logical clients, next request the instant the previous
    one finished), but a cohort of up to --slots queued requests starts only when every slot / row is free."""
    cohort_fn = serve_cohort_a if a.engine == "batchA" else serve_cohort
    inputs, C = cell["inputs"], cell["C"]
    width = min(a.slots, C)
    cs0 = en.compile_state()
    st0 = stamp()
    rec.put("cell_start", **{k: v for k, v in cell.items() if k != "inputs"}, inputs=[{k: i[k] for k in ("name", "prompt_len", "ids_sha256", "accuracy_set")} for i in inputs],
            **st0, load1=os.getloadavg()[0], mem=proc_mem(), compile_state=cs0, cohort_width=width)
    for w in range(cell["warmup"]):
        t = pc()
        cohort_fn(a, en, rec, cell, [{"req_id": f"w{w}_{j}", "client": -1, "k": w, "warmup": True, "t_arr": t, "input": inputs[(w * width + j) % len(inputs)]}
                                        for j in range(width)], step_ctr, f"w{w}", None)
    q = collections.deque()
    cnt = {"attempted": 0, "failed": 0, "arrivals": 0}
    soak_end = pc() + int(a.soak_minutes * 60e9) if a.soak_minutes > 0 else None

    def arrive(client: int, k: int):
        q.append({"req_id": cnt["arrivals"], "client": client, "k": k, "warmup": False, "t_arr": pc(), "input": inputs[cnt["arrivals"] % len(inputs)]})
        cnt["arrivals"] += 1

    def done(r: dict, out: dict):
        cnt["attempted"] += 1
        cnt["failed"] += out["failure"] is not None
        if (pc() < soak_end) if soak_end is not None else (r["k"] + 1 < cell["per_client"]):
            arrive(r["client"], r["k"] + 1)

    for c in range(C):
        arrive(c, 0)
    n = 0
    while q:
        cohort_fn(a, en, rec, cell, [q.popleft() for _ in range(min(a.slots, len(q)))], step_ctr, n, done)
        n += 1
    st1 = stamp()
    rec.put("cell_end", cell_id=cell["cell_id"], **st1, load1=os.getloadavg()[0], mem=proc_mem(), compile_state=en.compile_state(), attempted=cnt["attempted"],
            failed=cnt["failed"], planned=None if soak_end is not None else cell["n_req"], cohorts=n, **warm_delta(en))
    return {"attempted": cnt["attempted"], "failed": cnt["failed"]}


# ------------------------------------------------------------------------------------------------------ batchA warm-up, S2, request files (DEC-092)
warm_mod = s2_mod = samp_mod = None  # engine/warmup_a.py, s2_scheduler.py, sampling.py next to --batch-engine-a, loaded in execute
WARM: dict = {"record": None, "fill": None}


def read_jsonl_file(path: str) -> list[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]
    except (OSError, ValueError) as ex:
        raise SetupError(f"{path}: cannot read ({ex})")


def warm_delta(en) -> dict:
    """batchA: new traces / programs since the end of the warm-up (warmup_a.snapshot) -> cell_end field 'warm'; other engines: nothing."""
    w = WARM["record"]
    if w is None:
        return {}
    end = warm_mod.snapshot(en.bea)
    return {"warm": {"new_traces": end["trace_tokens"] - w["after"]["trace_tokens"], "new_programs": sorted(set(end["programs"]) - set(w["after"]["programs"])),
                     "op_order_len": end["op_order_len"], "op_counter": end["op_counter"]}}


def run_warmup(a, en, rec: Recorder) -> None:
    """warmup_a.warmup right after the pools; with --warm-ref its op order must equal the fill process's (else SetupError, rc 2)."""
    rec.put("mark", name="warmup_start", **stamp())
    w = warm_mod.warmup(en.bea)
    en.take_phases()  # the warm-up's prefill / reset phases belong to no request
    if a.schedule == "S1":
        en.bea.pre_reset = None  # S1 admissions reset the staging state themselves (serve_cohort_a records unchanged by the warm-up)
    rec.put("mark", name="warmup_end", **stamp())
    fill = ver = None
    if a.warm_ref:
        fill = next((r for r in read_jsonl_file(a.warm_ref) if r.get("kind") == "warmup"), None)
        if fill is None:
            raise SetupError(f"--warm-ref {a.warm_ref}: no warmup line")
        ver = warm_mod.verify(w, fill, end=w["after"])
    rec.put("warmup", **w, warm_ref={"file": os.path.abspath(a.warm_ref), "sha256": file_sha(a.warm_ref)} if a.warm_ref else None, verify=ver)
    WARM["record"], WARM["fill"] = w, fill
    if ver is not None and not ver["op_order_equal"]:
        raise SetupError(f"--warm-ref: warm-up op order differs from the fill process ({ver['op_order_sha256'][:12]} len {ver['op_order_len']} vs "
                         f"{ver['fill_op_order_sha256'][:12]} len {ver['fill_op_order_len']}): the compile cache keys would not match (DEC-092)")


def gen_poisson(a) -> int:
    """Poisson arrivals: inter-arrival Exp(lambda) from random.Random(seed); output lengths from random.Random(seed + 1) (fixed N or uniform LO..HI)."""
    import random

    try:
        lam_s, n_s, seed_s = a.gen_poisson.split(",")
        lam, n, seed = float(lam_s), int(n_s), int(seed_s)
        mt = [int(x) for x in a.gen_max_tokens.split(",")]
    except ValueError:
        raise SetupError(f"--gen-poisson {a.gen_poisson!r} (LAMBDA,N,SEED) / --gen-max-tokens {a.gen_max_tokens!r} (N or LO,HI)")
    if lam <= 0 or n < 1 or len(mt) not in (1, 2) or min(mt) < 1:
        raise SetupError("--gen-poisson: lambda > 0, N >= 1, max tokens >= 1")
    out = a.requests[0]
    if os.path.exists(out):
        raise SetupError(f"--requests {out} exists")
    entries = [e for e in a.gen_entries.split(",") if e]
    arr, lens, t = random.Random(seed), random.Random(seed + 1), 0.0
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "spec", "generator": "poisson", "lambda": lam, "n": n, "seed": seed, "entries": entries, "max_tokens": mt}) + "\n")
        for i in range(n):
            t += arr.expovariate(lam)
            f.write(json.dumps({"kind": "request", "t_arr_s": round(t, 6), "entry": entries[i % len(entries)],
                                "max_tokens": mt[0] if len(mt) == 1 else lens.randint(mt[0], mt[1])}) + "\n")
    print(json.dumps({"requests": out, "sha256": file_sha(out), "n": n, "lambda": lam}))
    return 0


def load_requests(rm, a, path: str, index: int, lever_config: str) -> dict:
    """One --requests file = one cell. Closed loop (spec line {"loop": "closed", "C", "entry"}; request lines carry max_tokens only): C clients as --cells,
    input = the entry's inputs round robin by arrival, warm-up as --cells (--warmup cohorts at --out-len), measured arrival i gets max_tokens[i] (variable
    output length, no stop token). Otherwise open loop (load_open_requests)."""
    lines = read_jsonl_file(path)
    spec = next((x for x in lines if x.get("kind") == "spec"), None)
    if spec and spec.get("loop") == "closed":
        mts = [int(x["max_tokens"]) for x in lines if x.get("kind", "request") == "request"]
        C = int(spec["C"])
        if not mts or min(mts) < 1 or len(mts) % C:
            raise SetupError(f"--requests {path}: closed loop needs max_tokens >= 1 on N lines, N a multiple of C={C}")
        ins = resolve_entry(rm, a.input_dirs, spec["entry"], max(mts))
        stem = re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
        return {"cell_index": index, "cell_id": f"{index:02d}_req_{stem}", "entry": f"requests:{stem}", "C": C, "n_req": len(mts), "n_req_rule": "requests file",
                "per_client": len(mts) // C, "warmup": a.warmup, "soak_minutes": 0, "out_len": None, "inputs_distinct_in_flight": len({x["name"] for x in ins}) >= C,
                "lever_config": lever_config, "inputs": ins, "max_tokens_list": mts,
                "closed_loop": {"file": os.path.abspath(path), "sha256": file_sha(path), "spec": spec, "n": len(mts),
                                "max_tokens": {"min": min(mts), "max": max(mts), "mean": sum(mts) / len(mts), "variable": min(mts) != max(mts)}}}
    return load_open_requests(rm, a, path, lines, spec, index, lever_config)


def load_open_requests(rm, a, path: str, lines: list, spec, index: int, lever_config: str) -> dict:
    """Open-loop request file: every line kind 'request' (t_arr_s offset from the cell start = scheduled arrival, entry NAME or NAME:LEN, max_tokens,
    optional stop ids, optional sampling {temperature, top_p, seed, n_valid}); an optional 'spec' line (generator, lambda) is recorded."""
    items, cache = [], {}
    for x in [x for x in lines if x.get("kind", "request") == "request"]:
        mt = int(x.get("max_tokens", a.out_len))
        if mt < 1 or float(x["t_arr_s"]) < 0:
            raise SetupError(f"--requests line {x}: max_tokens >= 1, t_arr_s >= 0")
        key = (x["entry"], mt)
        if key not in cache:
            got = resolve_entry(rm, a.input_dirs, x["entry"], mt)
            if len(got) != 1:
                raise SetupError(f"--requests entry {x['entry']!r}: one input name (NAME or NAME:LEN), got {len(got)}")
            cache[key] = got[0]
        items.append({"t_arr_s": float(x["t_arr_s"]), "input": cache[key], "max_tokens": mt, "stop": [int(s) for s in x.get("stop", [])],
                      "sampling": x.get("sampling")})
    if not items:
        raise SetupError(f"--requests {path}: no request lines")
    stem = re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
    ins = list({i["input"]["name"]: i["input"] for i in items}.values())
    mts = [i["max_tokens"] for i in items]
    return {"cell_index": index, "cell_id": f"{index:02d}_req_{stem}", "entry": f"requests:{stem}", "C": None, "n_req": len(items), "n_req_rule": "requests file",
            "per_client": None, "warmup": 0, "soak_minutes": 0, "out_len": None, "inputs_distinct_in_flight": None, "lever_config": lever_config, "inputs": ins,
            "open_loop": {"file": os.path.abspath(path), "sha256": file_sha(path), "lambda": (spec or {}).get("lambda"), "n": len(items), "spec": spec,
                          "max_tokens": {"min": min(mts), "max": max(mts), "variable": min(mts) != max(mts)}},
            "requests": items}


def run_cell_s2(a, en, rec: Recorder, cell: dict, step_ctr: list) -> dict:
    """--engine batchA: s2_scheduler.S2Scheduler over en.bea with the --schedule policy (S2, or S1 for the request-file cells of the S1 arm: the same
    admission / end order as serve_cohort_a, test_s2_scheduler test_2). Closed loop (--cells or a closed request file: C clients as run_cell_batch, warm-up
    requests first, a closed file gives measured arrival i its max_tokens[i]) or the open-loop request file (t_arr = scheduled time). Request records as
    serve_cohort_a plus finish_reason, slices, schedule, stop, sampling;
    ttft_parts_ns.interleaved_decode = the scheduler's measured count; steps per token: step id, active rows, piece run before the step (prefill_P = its
    chunk P), wall_ns of decode_batch, pick_ns, non-finite counts. Global step log: kind 's2_steps'."""
    bea, S2 = en.bea, s2_mod
    pol = S2.S1 if a.schedule == "S1" else S2.Policy("S2", a.k, a.eager_reset, a.fragments == "on", *(() if a.split == "off" else (a.split,)))
    pol_name = schedule_of(a)["policy"]
    cs0 = en.compile_state()
    st0 = stamp()
    rec.put("cell_start", **{k: v for k, v in cell.items() if k not in ("inputs", "requests")},
            inputs=[{k: i[k] for k in ("name", "prompt_len", "ids_sha256", "accuracy_set")} for i in cell["inputs"]], **st0, load1=os.getloadavg()[0], mem=proc_mem(),
            compile_state=cs0)
    cnt = {"attempted": 0, "failed": 0, "arrivals": 0, "mismatch": 0, "phase_errors": [], "post_reset_errors": 0}
    state: dict = {}
    sch = None
    soak_end = None
    closed = cell.get("open_loop") is None

    def take_ph():
        ph = en.take_phases()  # S2 phases interleave requests: summed per cell (kept small as RealEngine does per request)
        cnt["mismatch"] += ph["collective_mismatch"]
        cnt["phase_errors"] += ph["phase_errors"]

    def submit(rid, inp, t_arr, max_tokens, stop=(), sampling=None, client=-1, k=0, warmup=False):
        s = {"input": inp, "client": client, "k": k, "warmup": warmup, "sampling": sampling, "picked": False, "nf_prefill": None, "nf_ns": 0,
             "steps": {"step": [], "active_rows": [], "prefill_P": [], "piece": [], "wall_ns": [], "pick_ns": [], "nonfinite": [], "pad_nonfinite": []}}
        base = samp_mod.greedy
        if sampling and not en.dry:
            sp = samp_mod.SamplingParams(**sampling)
            if not sp.is_greedy:
                base = samp_mod.RowSampler(sp).pick

        def pk(lg):
            if not s["picked"] and a.nan_check == "on":
                t0 = pc()
                s["nf_prefill"] = en.nonfinite(lg)
                s["nf_ns"] = pc() - t0
            s["picked"] = True
            return base(lg)

        s["req"] = S2.Request(rid, inp["ids"], t_arr, max_tokens, stop, picker=pk)
        state[rid] = s
        sch.submit(s["req"])

    def on_token(rid, tok, t, reason):
        s = state[rid]
        req = s["req"]
        if tok is None or len(req.tokens) < 2:  # token 1 comes from the prefill logits
            return
        st, ls, row = sch.steps[-1], bea.last_step, req.row
        d = s["steps"]
        d["step"].append(step_ctr[0] + st["step"])
        d["active_rows"].append(st["active"])
        d["piece"].append(st["piece"])
        d["prefill_P"].append(next((x[1] for x in (st["piece"] or []) if x[0] == "chunk"), None))
        d["wall_ns"].append(st["wall_ns"])
        d["pick_ns"].append(req.pick_ns[-1])
        d["nonfinite"].append(ls["nonfinite"][row] if a.nan_check == "on" else None)
        d["pad_nonfinite"].append(sum(n or 0 for n, x in zip(ls["nonfinite"], ls["active"]) if not x) if a.nan_check == "on" else None)

    def on_done(req):
        s = state.pop(req.req_id)
        take_ph()
        inp, toks = s["input"], list(req.tokens)
        fail = None
        if req.failure is not None:
            txt = req.failure["text"]
            fail = {"type": "timeout" if req.reason == "timeout" else ("oom" if OOM_RE.search(txt) else "exception"), "text": txt, "traceback": None}
        slices = req.slices or []
        parts = {"wait": (req.t_start if req.t_start is not None else pc()) - req.t_arr, "row_wait": None,
                 "reset_U22": (req.parts or {}).get("reset_U22_ns"), "prefill": (req.parts or {}).get("prefill_ns"),
                 "migration": (req.parts or {}).get("migration_ns"), "first_pick": (req.pick_ns[0] - s["nf_ns"]) if req.pick_ns else None,
                 "interleaved_decode": req.interleaved_decode}
        ph = {"prefill_chunks": [{"chunk": x["chunk"], "P": x["P"], "n": x["n"], "seconds": x["wall_ns"] / 1e9} for x in slices if x["kind"] == "chunk"],
              "reset_U22_s": [x["wall_ns"] / 1e9 for x in slices if x["kind"] == "reset"], "collective_mismatch": None,
              "phase_errors": [], "note": "S2: from the admission slices; phase checks summed per cell (cell_end.phases)"}
        if a.split != "off":  # DEC-094 L2 / L2b pieces: kind, chunk, P, layer (or n-gram row) range, wall
            ph["prefill_pieces"] = [{"kind": x["kind"], "chunk": x["chunk"], "P": x["P"], "lo": x["lo"], "hi": x["hi"], "seconds": x["wall_ns"] / 1e9}
                                    for x in slices if x["kind"] in ("layers", "ngram")]
        out = {"cell_id": cell["cell_id"], "req_id": req.req_id, "client": s["client"], "k": s["k"], "warmup": s["warmup"], "input": inp["name"],
               "prompt_len": inp["prompt_len"], "input_ids_sha256": inp["ids_sha256"], "accuracy_set": inp["accuracy_set"], "t_arr_ns": req.t_arr,
               "t_start_ns": req.t_start, "t_tok_ns": list(req.t_tok), "n_tokens": len(toks), "out_len": req.max_tokens, "tokens": toks, "tokens_sha256": rm_ids_sha(toks),
               "ttft_parts_ns": parts, "prefill_phases": ph, "nonfinite_prefill": s["nf_prefill"], "steps": s["steps"], "failure": fail,
               "finish_reason": req.reason, "slices": slices, "engine": "batchA", "schedule": pol_name, "slot": req.row, "pool": req.pool,
               "region": req.region, "cohort": None, "cohort_size": None, "stop": sorted(req.stop), "sampling": s["sampling"]}
        if a.device_reset:  # TASK-109 DEC-094 L1: a failed device reset after this request's migration (BatchEngineA.finish; None = it ran)
            out["post_reset_error"] = (req.parts or {}).get("post_reset_error")
            cnt["post_reset_errors"] += out["post_reset_error"] is not None
        rec.put("request", **out)
        if not s["warmup"]:
            cnt["attempted"] += 1
            cnt["failed"] += fail is not None
            if closed and ((pc() < soak_end) if soak_end is not None else (s["k"] + 1 < cell["per_client"])):
                arrive(s["client"], s["k"] + 1)
        fail_streak.note(cell, out)

    def arrive(client: int, k: int):
        i = cnt["arrivals"]
        inp = cell["inputs"][i % len(cell["inputs"])]
        mtl = cell.get("max_tokens_list")
        submit(i, inp, pc(), mtl[i] if mtl else a.out_len, client=client, k=k)
        cnt["arrivals"] += 1

    sch = S2.S2Scheduler(bea, pol, on_token=on_token, on_done=on_done, timeout_s=a.timeout_s)
    orig_begin = bea.begin
    if en.dry and a.dry_fail_set:  # --dry-fail CELL:REQ: the fake prefill of that request's admission raises
        def begin(row, ids, row_cb=None):
            ev = sch.events[-1]
            if ev[0] == "admit" and (cell["cell_index"], ev[1]) in a.dry_fail_set:
                en.arm_fail()
            return orig_begin(row, ids, row_cb)
        bea.begin = begin
    try:
        if closed:
            inputs, C = cell["inputs"], cell["C"]
            width = min(a.slots, C)
            for w in range(cell["warmup"]):
                t = pc()
                for j in range(width):
                    submit(f"w{w}_{j}", inputs[(w * width + j) % len(inputs)], t, a.out_len, k=w, warmup=True)
                sch.run()
            if a.soak_minutes > 0:
                soak_end = pc() + int(a.soak_minutes * 60e9)
            for c in range(C):
                arrive(c, 0)
        else:
            t0 = pc()
            for i, it in enumerate(cell["requests"]):
                submit(i, it["input"], t0 + int(it["t_arr_s"] * 1e9), it["max_tokens"], it["stop"], it["sampling"])
        sch.run()
    finally:
        bea.begin = orig_begin
        step_ctr[0] += sch.n_steps
    take_ph()
    rec.put("s2_steps", cell_id=cell["cell_id"], policy=pol_name, n=sch.n_steps, steps=sch.steps)
    st1 = stamp()
    rec.put("cell_end", cell_id=cell["cell_id"], **st1, load1=os.getloadavg()[0], mem=proc_mem(), compile_state=en.compile_state(), attempted=cnt["attempted"],
            failed=cnt["failed"], planned=None if soak_end is not None else cell["n_req"], phases={"collective_mismatch": cnt["mismatch"],
                                                                                                   "phase_errors": cnt["phase_errors"][:20]}, **warm_delta(en),
            **({"post_reset_errors": cnt["post_reset_errors"]} if a.device_reset else {}))
    return {"attempted": cnt["attempted"], "failed": cnt["failed"]}


# ------------------------------------------------------------------------------------------------------ main
def execute(a) -> int:
    global rm_ids_sha, batch_mod, fail_streak, warm_mod, s2_mod, samp_mod
    sys.path.insert(0, os.path.join(a.code_root, "engine"))
    import run_model as rm  # noqa: E402 - engine code of --code-root (imports engine.py; no torch / furiosa at import)

    rm_ids_sha = rm.ids_sha
    batch = a.engine in ("batchB", "batchA")
    if a.engine == "batchB":
        batch_mod = load_batch_module(a.batch_engine)
    elif a.engine == "batchA":
        batch_mod = load_batch_module(a.batch_engine_a, "t107_batch_engine_a")
        d = os.path.dirname(os.path.abspath(a.batch_engine_a))  # warmup_a / s2_scheduler / sampling sit next to batch_engine_a.py
        sys.path.insert(0, d)
        warm_mod, s2_mod, samp_mod = (importlib.import_module(m) for m in ("warmup_a", "s2_scheduler", "sampling"))
        if a.split != "off":
            importlib.import_module("staging_split")  # plan sha in the header schedule (schedule_of)
    levers = read_levers(a.levers_env, rm.eng.LEVERS)
    if a.engine == "batchA" and not a.dry_schedule and levers["config"] != "on14":
        raise SetupError(f"--engine batchA runs on the on14 lever set only (DEC-090 section 4), got {levers['config']}")
    if a.long_cert_verdict:
        load_long_cert(a.long_cert_verdict)
    if a.long_smoke_uncertified:  # TASK-114 make_code_c.py SMOKE_SUBS: smoke only, no certification claim
        if a.long_cert_verdict:
            raise SetupError("--long-smoke-uncertified excludes --long-cert-verdict")
        if rm.S.NB - 1 != 98304:
            raise SetupError(f"--long-smoke-uncertified: engine state NB - 1 = {rm.S.NB - 1} != code root capacity 98304")
        LONG_CERT.update(limit=98304, verdict={"uncertified_smoke": True, "limit": 98304, "classes": None, "tol": None,
                                              "note": "TASK-114 NON-reference long-prompt smoke: rows up to the KV capacity without a certification; no accuracy claim"})
    cells = []
    for i, (entry, C) in enumerate(a.cell_list):
        n, how = n_req_for(a, C)
        inputs = resolve_entry(rm, a.input_dirs, entry, a.out_len)
        cells.append({"cell_index": i, "cell_id": f"{i:02d}_{entry.replace(':', 'p')}_C{C}", "entry": entry, "C": C, "n_req": n, "n_req_rule": how,
                      "per_client": n // C, "warmup": a.warmup, "soak_minutes": a.soak_minutes, "out_len": a.out_len,
                      "inputs_distinct_in_flight": len({x["name"] for x in inputs}) >= C, "lever_config": levers["config"], "inputs": inputs})
    for path in a.requests:
        cells.append(load_requests(rm, a, path, len(cells), levers["config"]))
    if not a.dry_schedule and not a.ensure:
        print("WARNING: --ensure not set: compile misses are allowed; bench_stats marks every cell invalid (DEC-089 section 3)", file=sys.stderr, flush=True)
    if os.path.exists(a.out_dir):
        raise SetupError(f"out dir exists: {a.out_dir} (use a new --process-tag)")
    os.makedirs(a.out_dir)
    rec = Recorder(os.path.join(a.out_dir, "bench.jsonl"))
    rec.put("header", format=FORMAT, dry=a.dry_schedule, labels=LABELS, schedule=schedule_of(a), process_tag=a.process_tag, out_len=a.out_len, long_cert=LONG_CERT["verdict"],
            timeout_s=a.timeout_s, nan_check=a.nan_check, sampler={"on": a.sampler == "on", "devices": a.sampler_devices.split(","), "interval_s": a.sampler_interval},
            idle_s=a.idle_s, post_load_s=a.post_load_s, cells=[{k: v for k, v in c.items() if k not in ("inputs", "requests")} for c in cells],
            env=environment(a, rm, levers, cells), args={k: v for k, v in vars(a).items() if k not in ("cell_list", "dry_fail_set")}, **stamp())
    fail_streak = FailStreak(a.max_consec_fail, rec)
    smp = rss = None
    rc, en, status, err = 1, None, "running", None
    try:
        if a.sampler == "on":
            smp = start_sampler(a)
            rec.put("mark", name="sampler_started", sampler_pid=smp[0].pid, **stamp())
        else:
            rss = RssThread(os.path.join(a.out_dir, "rss.jsonl"), 1.0)
            rss.start()
        rec.put("mark", name="idle_start", **stamp())
        time.sleep(a.idle_s)
        rec.put("mark", name="idle_end", **stamp())
        rec.put("mark", name="load_start", **stamp())
        if a.engine == "batchA":
            en = (FakeBatchEngineA if a.dry_schedule else RealBatchEngineA)(a, rm)
        elif batch:
            en = (FakeBatchEngine if a.dry_schedule else RealBatchEngine)(a, rm)
        else:
            en = (FakeEngine if a.dry_schedule else RealEngine)(a, rm)
        t0 = pc()
        ld = en.load()
        rec.put("mark", name="load_end", **stamp())
        rec.put("load", seconds=(pc() - t0) / 1e9, mem=proc_mem(), compile_state=en.compile_state(), **ld)
        rec.put("residents", **en.residents())
        rec.put("mark", name="post_load_start", **stamp())
        time.sleep(a.post_load_s)
        rec.put("mark", name="post_load_end", **stamp())
        if a.engine == "batchA":
            run_warmup(a, en, rec)
        step_ctr, tot_fail = [0], 0
        def cell_fn(a, en, rec, cell, step_ctr):  # batchA request-file cells (both schedules) and S2 cells run on s2_scheduler; S1 --cells stay serve_cohort_a
            if a.engine == "batchA" and (a.schedule == "S2" or "open_loop" in cell or "closed_loop" in cell):
                return run_cell_s2(a, en, rec, cell, step_ctr)
            return (run_cell_batch if batch else run_cell)(a, en, rec, cell, step_ctr)
        for cell in cells:
            tot_fail += cell_fn(a, en, rec, cell, step_ctr)["failed"]
        if WARM["record"] is not None:
            end = warm_mod.snapshot(en.bea)
            rec.put("warmup_end", **warm_mod.verify(WARM["record"], WARM["fill"] or WARM["record"], end=end), against="fill" if WARM["fill"] else "self", end=end)
        rc, status = (0, "OK") if tot_fail == 0 else (1, "REQUEST_FAILURES")
    except ConsecFailAbort as ex:  # abort line already written; end line in finally, rc 1
        status, err = "CONSECUTIVE_FAILURES", {"text": str(ex)}
        print(f"ABORT: {ex}", file=sys.stderr, flush=True)
    except SetupError:
        status = "SETUP_ERROR"
        raise
    except BaseException as ex:  # noqa: BLE001 - recorded, rc 1
        status, err = "FAILED", {"text": f"{type(ex).__name__}: {str(ex)[:2000]}", "traceback": traceback.format_exc()[-6000:]}
        print(err["text"], file=sys.stderr, flush=True)
    finally:
        if en is not None:
            try:
                en.close()
            except Exception as ex:  # noqa: BLE001
                err = (err or {}) | {"close": f"{type(ex).__name__}: {ex}"}
        src = None
        if smp is not None:
            time.sleep(2 * a.sampler_interval + 1.0)  # DEC-089 s5: the power series must extend past the last cell's window end (VER-3: B@8 energy uncovered)
            src = stop_sampler(*smp)
        if rss is not None:
            rss.stop()
        rec.put("end", run_status=status, error=err, sampler_rc=src, mem=proc_mem(), **stamp())
        rec.close()
    return rc


def main(argv=None) -> int:
    try:
        a = parse(sys.argv[1:] if argv is None else argv)
        return gen_poisson(a) if a.gen_poisson else execute(a)
    except SetupError as ex:
        print(f"SETUP ERROR: {ex}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
