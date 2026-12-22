"""fbxk command line (TASK-112).

    python -m fbxk serve --port 8000 [--host 127.0.0.1] [--model-name NAME] [--max-queue 16] [--reasoning-effort off]
                         [--record PATH] [--exit-after N] [--max-consec-fail 5] [--cert-verdict FILE] --levers-env on14.env --warm-ref FILL/bench.jsonl
                         [engine options]
    python -m fbxk serve --profile b1-98k --bench-dir CODE/bench --code-root CODE --cache-dir CACHE --levers-env on14.env [--cert-verdict V.json]
                         [server options] [engine options]          (B=1 engine, 1 request at a time; CODE e.g. task114/code_c98w5)
    python -m fbxk serve --profile dyn-b4 --bench-dir CODE/bench --code-root CODE --cache-dir CACHE --levers-env on14.env [--dyn-glue DIR]
                         [--warmup-only [--no-ensure]] [server options] [engine options]     (EXPERIMENTAL, UNCERTIFIED dynamic-KV B4 engine)
    python -m fbxk serve --package DIR | --package PKG.fbxk --extract-to NEW_DIR  [server options] [engine options that override the package's]
    python -m fbxk pack --out PKG.fbxk --engine-code DIR --fbxk-src DIR --sdk-layout DIR --cache-dir DIR --levers-env FILE
                        [--profile t109r|b1-98k|dyn-b4] [--warm-ref FILE (t109r, dyn-b4: required)] [--dyn-glue DIR (dyn-b4: required)] [--dyn-l1 (dyn-b4 release 0.2)]
                        --snapshot DIR --source-license FILE --copyright-holder NAME --release VER [--cert-verdict FILE (not dyn-b4)]
                        [--pkg-version NAME=VER ...] [--contributor NAME ...] [--summary FILE]
    python -m fbxk verify PKG.fbxk | DIR      (archive: every FXB_EX format rule + sha256 of every member + fbxk rules; DIR: extracted package, sizes)
    python -m fbxk extract PKG.fbxk NEW_DIR   (streaming, sha256 of every member checked)

--package (fbxk/package.py): the package's profile (execution_plan.json format: fbxk-t109r-v1 = t109r, fbxk-b1-v1 = b1-98k, fbxk-dyn-v1 / fbxk-dyn-v2 = dyn-b4) is the profile served; a
different --profile is a setup error (rc 2, checked before a package file is extracted). Engine options --code-root --sdk-layout --cache-dir
--levers-env --failure-dir (t109r also --batch-engine-a --warm-ref) and the bench directory come from the extracted package (runtime_config.json
layout), so the package's engine and bench code run; --snapshot = the original checkpoint files of original_checkpoint.json, fetched / found by
huggingface_hub.snapshot_download at the pinned revision (HF_HOME, HF_HUB_OFFLINE as set by the user) and checked. Any of those options given here
(spelled in full) wins. On the NPU the installed versions of manifest compatibility.packages must match (else setup error: the compile cache belongs
to that SDK). The package's ref/cert_verdict.json (pack --cert-verdict) is the verdict unless --cert-verdict is given.

--cert-verdict FILE (TASK-113 PREREG_v1 section 3; backends.cert_limit): the batch verdict (t113_judge_batch.py --out). After the warm-up the server
recomputes what it binds from the running engine; prompt + max_tokens limit = 32,768 (16K and 32K PASS), 16,384 (only 16K PASS), else and on any
missing / differing field the engine's state.CERTIFIED_MAX_TOKENS 4,608; one startup line "context limit N ...: reason". pack: the file is copied into
the package and manifest context.max_tokens is its limit against the packed engine, lever file and fill warm-up op order.

Engine configuration: T109r, fixed (backends.T109R: --engine batchA --schedule S2 --slots 4 --k 1 --eager-reset --lite-staging --device-reset
--fragments on --ensure); an option that contradicts it is a setup error. Other engine options are bench/serve_bench.py's own (--code-root --cache-dir
--levers-env --warm-ref --snapshot --sdk-layout --device --threads --timeout-s --batch-engine-a --max-consec-fail, and --dry-schedule for the CPU fake
engine), parsed by serve_bench.parse. The NPU engine needs --levers-env and --warm-ref.
Threads: the engine (Runtime, load, warm-up, scheduler loop) runs on the MAIN thread; the HTTP server runs in a helper thread and is started only after
the warm-up checks passed (a failed setup exits non-zero with the port never opened). SIGTERM / SIGINT: new requests refused, open requests cancelled,
clean exit (rc 0).
--record PATH: JSONL (new file), lines 'startup' (load / warm-up / compile_state / config), 'request' per finished request (written and flushed at once),
'end' (compile_state, warm_delta, warm-up verify at the end). --exit-after N: stop after N finished requests (rc 0; sentinel for cold + hot runs).
--max-consec-fail N (serve_bench's option, default 5, 0 = off): N requests in a row ending error / timeout -> stop admitting, rc 1.

--profile b1-98k (TASK-114 Work Plan 4; backends.build_b1; default --profile t109r = everything above, unchanged): serve_bench's B=1 engine
(--engine b1 --slots 1 --ensure, fixed) from --code-root, one request at a time in arrival order (FIFO; more wait in the queue, --max-queue), streamed
like the T109r path. --cert-verdict = the TASK-114 combined verdict (handoff/serving/task114/t114_bind_verdict.py --out): at startup the server
recomputes the engine/ + kernels/ *.py sha256 table of --code-root, <code-root>/CAPACITY.json sha256 + values and the lever file sha256 and compares
them (and the format, judge / regression tol sha256, the class -> limit rule); prompt + max_tokens limit = 98,304 (16K / 32K / 64K / 98K PASS),
65,536 (98K not PASS), else and on any missing / differing field 4,608. No --warm-ref; --package takes a b1-98k package (pack --profile b1-98k). Before the port opens, the startup warm-up
(backends.b1_warmup_plan: 9 synthetic prompts, every prefill bucket at chunk 0 / later chunks, dense + sparse decode) runs; a compile cache miss or
an enumerated (unit, shape) not reached stops the startup (rc 2) naming it. --warmup-only [--no-ensure]: warm-up then exit (run_fbxk_b1_fill.sh).
Server example:
  env FURIOSA_TORCH_PROFILE=warn python -m fbxk serve --profile b1-98k --port 8000 --bench-dir /root/ksh/handoff/serving/task114/code_c98w5/bench \
    --code-root /root/ksh/handoff/serving/task114/code_c98w5 --cache-dir /root/ksh/cache/t114/fc_c98k \
    --levers-env /root/ksh/handoff/serving/task107/on14.env --cert-verdict /root/ksh/handoff/serving/task114/out/cert/verdict_1slot_t114.json
--profile dyn-b4 (TASK-158; backends.build_dyn) -- EXPERIMENTAL, UNCERTIFIED: one engine, no mode switch, for short and long requests alike: the
dynamic-KV B4 engine on the 98K code root (code_c98w5) + serving/qwen4_port/dynamic, up to 4 rows, prompt + max_tokens <= 98,304 per request, that
sum reserved for the request in one 131,072-token KV pool (a request waits in the queue while the pool has no contiguous room). No certification run
covers this engine and the public 32K (t109r) / 98K (b1-98k) certifications are not inherited: 98,304 is the engine's physical bound, --cert-verdict
is refused, the startup lines, the default --model-name (qwen4-35b-a3b-dyn-b4-experimental: /v1/models, /health, responses) and a package's manifest
say "experimental, uncertified". Options: --dyn-glue DIR = the directory of g3_dynamic.py / warm_dynamic.py with serving/qwen4_port below it (a
TASK-158 revision bundle, a package's engine/t158) or three levels above it (default: the repository's handoff/serving/task158); --warm-plan FILE =
a package's ref/dyn_warm_plan.json; --cache-dir is required (its own compile cache); engine threads 1 (--threads, OMP / MKL / OPENBLAS). Before the
port opens warm_dynamic.warmup runs (prompts 256 / 1024 / 3072 / 4352, one migration, one B4 decode step) and is checked: all 57 planned (release 0.2 / --lite-staging --device-reset: 60)
(unit, shape) completed, none unplanned, no file added to the compile cache (--ensure: a miss fails), no compile failure entry, and with --warm-plan
the SDK op order of the process that filled the cache (FAIL-069); else rc 2 naming the first missing (unit, shape). --warmup-only: that check, then
exit 0 (also with --package: the install check); --warmup-only --no-ensure (no --package): fill --cache-dir, its --record is pack's --warm-ref.
--max-consec-fail default 5 as the other profiles. --dry-schedule: projected attention replay on the CPU (needs torch), FakeCodec.
Package: pack --profile dyn-b4 --engine-code CODE --dyn-glue DIR --cache-dir CACHE --warm-ref FILL.jsonl (serve.jsonl of the serve_dynamic.py job
that filled CACHE, or the --record of the --no-ensure fill; --dyn-l1 = release 0.2: lite staging + device reset, fill run with both) ...; serve --package takes it like the others (no --profile needed).
Exit: 0 clean stop, 1 engine death / consecutive failures / port error, 2 setup error, 130 interrupted during setup.
Environment: FURIOSA_TORCH_PROFILE=warn must be set before python starts (the engine refuses otherwise); HF_HUB_OFFLINE=1 and OMP / MKL / OPENBLAS
_NUM_THREADS=4 are set here before the engine imports torch / furiosa.
stdout: engine.Runtime prints one JSON line per phase to stdout (every decode step); as in chat.py it goes to the null device unless --verbose (then
stderr). Server messages go to stderr.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading

from . import backends
from . import package as pkg
from .engine_host import EngineHost
from .openai_api import Server

ENGINE_ENV = {"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}  # DEC-099 / REQ2b B
PROFILE_ENV = {"dyn-b4": backends.DYN_ENV}  # on top of ENGINE_ENV
MODEL_NAME = "qwen4-35b-a3b"  # --model-name default; dyn-b4: backends.DYN_MODEL_NAME (says experimental)
WARMUP_ONLY = ("b1-98k", "dyn-b4")  # profiles with --warmup-only / --no-ensure


def log(msg: str) -> None:
    print(f"[fbxk] {msg}", file=sys.__stderr__, flush=True)


def serve(argv) -> int:
    ap = argparse.ArgumentParser(prog="python -m fbxk serve", description="OpenAI-style server on the T109r batchA + S2 engine (default), the B=1 engine "
                                                                         "(--profile b1-98k) or the EXPERIMENTAL, UNCERTIFIED dynamic-KV B4 engine "
                                                                         "(--profile dyn-b4); unknown options go to serve_bench.parse",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--profile", default=None, choices=list(backends.PROFILES), help="engine profile: t109r (batchA + S2, slots 4, default), b1-98k "
                                                                                  "(B=1 engine, 1 request at a time, TASK-114 / TASK-115 verdict limit) "
                                                                                  "or dyn-b4 (EXPERIMENTAL, UNCERTIFIED: dynamic-KV B4 engine, 4 rows, "
                                                                                  "98,304 tokens per request, no certification); "
                                                                                  "with --package the package's profile (execution_plan.json format), "
                                                                                  "a different --profile is a setup error")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (no authentication: bind 0.0.0.0 only on a trusted network)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-name", default=None, help=f"id listed by /v1/models and echoed in responses (default {MODEL_NAME}; --profile dyn-b4: "
                                                       f"{backends.DYN_MODEL_NAME})")
    ap.add_argument("--max-queue", type=int, default=16, help="requests that may wait beyond the rows; more -> 429")
    ap.add_argument("--reasoning-effort", default="off", choices=list(backends.EFFORTS), help="chat template default (a request may override it)")
    ap.add_argument("--record", default=None, help="JSONL record file (must not exist): startup, one line per finished request, end")
    ap.add_argument("--exit-after", type=int, default=0, help="stop cleanly after this many finished requests (0 = never)")
    ap.add_argument("--bench-dir", default=None, help="directory of serve_bench.py (default: <package>/engine/bench with --package, else "
                                                      "serving/qwen4_port/bench)")
    ap.add_argument("--package", default=None, help="fbxk package: an extracted directory, or a .fbxk file together with --extract-to")
    ap.add_argument("--extract-to", default=None, help="with --package PKG.fbxk: extract into this NEW directory first (sha256 of every member checked)")
    ap.add_argument("--verbose", action="store_true", help="engine phase lines and the HTTP access log on stderr")
    ap.add_argument("--cert-verdict", default=None, help="TASK-113 batch verdict JSON (--profile b1-98k: the TASK-114 combined verdict): context limit from "
                                                         "it after the startup re-check (default: the package's ref/cert_verdict.json with --package, "
                                                         "else none -> 4,608); refused by --profile dyn-b4 (uncertified)")
    ap.add_argument("--warmup-only", action="store_true", help="--profile b1-98k / dyn-b4: load + warm-up (+ --record startup line), then exit 0 without "
                                                               "opening the port; with --package: a dyn-b4 package only (install check)")
    ap.add_argument("--no-ensure", action="store_true", help="with --warmup-only only, no --package (run_fbxk_b1_fill.sh; dyn-b4 fill): compile misses "
                                                             "into --cache-dir instead of failing")
    a, rest = ap.parse_known_args(argv)
    if a.max_queue < 0 or a.exit_after < 0:
        ap.error("--max-queue and --exit-after must be >= 0")
    if a.extract_to and not a.package:
        ap.error("--extract-to needs --package")
    pkg_warmup = bool(a.package and a.warmup_only and not a.no_ensure and a.profile in (None, "dyn-b4"))  # a dyn-b4 package's install check
    if (a.warmup_only or a.no_ensure) and not pkg_warmup and (a.package or a.profile not in WARMUP_ONLY):
        ap.error("--warmup-only / --no-ensure are --profile b1-98k / dyn-b4 options without --package (--warmup-only alone also with a dyn-b4 package)")
    if a.no_ensure and not a.warmup_only:
        ap.error("--no-ensure needs --warmup-only (a server always runs with --ensure)")
    if a.record and os.path.lexists(a.record):
        log(f"SETUP ERROR: --record {a.record} exists")
        return 2
    pinfo = None
    if a.package:
        try:
            rest, pinfo = pkg.serve_args(a.package, a.extract_to, rest, log, profile="dyn-b4" if pkg_warmup else a.profile)
        except (pkg.PackageError, OSError) as ex:
            log(f"SETUP ERROR: --package {a.package}: {ex}" + (" (--warmup-only with --package needs a dyn-b4 package)" if pkg_warmup else ""))
            return 2
        a.profile = pinfo["profile"]  # the package's (serve_args refused a different --profile)
    a.profile = a.profile or "t109r"
    a.model_name = a.model_name or (backends.DYN_MODEL_NAME if a.profile == "dyn-b4" else MODEL_NAME)
    sb = backends.load_bench(a.bench_dir or (pinfo["bench_dir"] if pinfo else backends.BENCH_DIR))
    try:
        ea = backends.PROFILES[a.profile][0](sb, rest, **({"ensure": False} if a.no_ensure else {}))
    except sb.SetupError as ex:
        log(f"SETUP ERROR: {ex}")
        return 2
    if not ea.dry_schedule:
        if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
            log("SETUP ERROR: FURIOSA_TORCH_PROFILE must be 'warn' before python starts (KN-013)")
            return 2
        if pinfo is not None:
            bad = pkg.version_mismatches(pinfo["compatibility"])
            if bad:
                log("SETUP ERROR: installed packages differ from the package's compatibility.packages (the compile cache belongs to them): "
                    + ", ".join(f"{k} {w} wanted, {h or 'not installed'} here" for k, (w, h) in sorted(bad.items())))
                return 2
        os.environ.update(ENGINE_ENV | PROFILE_ENV.get(a.profile, {}))
    rec = None
    if a.record:
        try:
            rec = open(a.record, "x", encoding="utf-8")  # noqa: SIM115 - closed at the end of serve
        except OSError as ex:
            log(f"SETUP ERROR: --record {a.record}: {ex}")
            return 2
    try:
        return _serve(a, sb, ea, rec, pinfo)
    finally:
        if rec is not None:
            rec.close()


def _serve(a, sb, ea, rec, pinfo=None) -> int:
    sys.stdout = sys.stderr if a.verbose else open(os.devnull, "w")  # noqa: SIM115 - Runtime.phase prints to stdout (chat.py does the same)

    def build():
        cert = a.cert_verdict or (pinfo["cert_verdict"] if pinfo else None)
        b = backends.PROFILES[a.profile][1](sb, ea, log, cert_verdict=cert)
        if pinfo is not None:
            b.startup["package"] = pinfo["record"]  # into the --record startup line
            if b.limit != pinfo["context_max_tokens"]:
                log(f"note: package manifest context.max_tokens {pinfo['context_max_tokens']}; the startup re-check gives {b.limit}, which is served")
        return b

    host = backends.HOSTS.get(a.profile, EngineHost)(build, max_queue=a.max_queue, log=log, record=rec, exit_after=a.exit_after,
                                                    max_consec_fail=ea.max_consec_fail)

    def on_signal(signum, frame):  # runs on the main thread between bytecodes: no lock here
        if host.state == "loading":
            raise KeyboardInterrupt
        host.request_stop(f"signal {signal.Signals(signum).name}")

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        host.setup()  # main thread: Runtime, load, warm-up, warm-up checks, scheduler
    except KeyboardInterrupt:
        log("interrupted before the port was opened")
        return 130
    except sb.SetupError as ex:
        log(f"SETUP ERROR (port not opened): {ex}")
        return 2
    except Exception as ex:  # noqa: BLE001
        log(f"engine setup failed (port not opened): {type(ex).__name__}: {ex}")
        return 1
    if a.warmup_only:
        log("warm-up only: done, port not opened")
        host.close_engine()
        return 0
    try:
        srv = Server((a.host, a.port), host, a.model_name, a.reasoning_effort, a.verbose)
    except OSError as ex:
        log(f"cannot open {a.host}:{a.port}: {ex}")
        host.close_engine()
        return 1
    threading.Thread(target=srv.serve_forever, name="fbxk-http", daemon=True).start()
    log(f"serving {a.model_name} on http://{a.host}:{srv.server_address[1]} (rows {ea.slots}, queue {a.max_queue}, exit after {a.exit_after or '-'})"
        + getattr(host.backend, "notice", ""))  # dyn-b4: backends.DYN_NOTICE (experimental, uncertified)
    rc = host.run()  # main thread until a stop / engine death
    log(f"stopped ({host.stop_reason}), rc {rc}")
    srv.shutdown()
    srv.drain()
    srv.server_close()
    return rc


def _new_json(path: str | None, doc: dict) -> None:
    if path:
        with open(path, "x", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, default=str)


def pack(argv) -> int:
    ap = argparse.ArgumentParser(prog="python -m fbxk pack", description="build an fbxk FXB_EX package (fbxk/package.py); never replaces --out")
    for opt, hlp in (("--out", "package file to write (.fbxk)"), ("--engine-code", "engine code root (bench/, engine/, host/, kernels/ ...)"),
                     ("--fbxk-src", "directory holding the fbxk Python package"), ("--sdk-layout", "converted 2-chip weights"),
                     ("--cache-dir", "furiosa compile cache"), ("--levers-env", "on14 lever set"),
                     ("--snapshot", "local snapshot of the original repository at --revision (read for original_checkpoint.json only)"),
                     ("--source-license", "the original model repository's LICENSE, shipped as LICENSE.Qwen4 (LICENSE = Apache 2.0 text)"),
                     ("--copyright-holder", "copyright holder of the fbxk and engine code, written in NOTICE"), ("--release", "release_version")):
        ap.add_argument(opt, required=True, help=hlp)
    ap.add_argument("--profile", default="t109r", choices=list(pkg.PROFILES), help="t109r (default: batchA + S2, slots 4), b1-98k (B=1 engine, slots 1; "
                                                                                   "execution_plan format fbxk-b1-v1, no --warm-ref) or dyn-b4 "
                                                                                   "(EXPERIMENTAL, UNCERTIFIED dynamic-KV B4 engine; format fbxk-dyn-v1, "
                                                                                   "manifest marked experimental, no certification)")
    ap.add_argument("--warm-ref", default=None, help="t109r (required): bench.jsonl of the fill process; dyn-b4 (required): the warm-up record of the "
                                                     "process that filled --cache-dir (serve.jsonl of the serve_dynamic.py job, or the --record of "
                                                     "`fbxk serve --profile dyn-b4 --warmup-only --no-ensure`)")
    ap.add_argument("--dyn-glue", default=None, help="dyn-b4 only (required there): directory of g3_dynamic.py / warm_dynamic.py with serving/qwen4_port "
                                                     "below it (a TASK-158 revision bundle) or three levels above it (handoff/serving/task158)")
    ap.add_argument("--dyn-l1", action="store_true", help="dyn-b4 only: release 0.2 (format fbxk-dyn-v2): DEC-094 L0 lite staging + L1 device reset "
                                                          "(serve gets --lite-staging --device-reset, 60-call warm-up plan; --warm-ref must come from a fill run with both)")
    ap.add_argument("--model-name", default=pkg.MODEL)
    ap.add_argument("--revision", default=pkg.REVISION)
    ap.add_argument("--pkg-version", action="append", default=[], metavar="NAME=VER", help="compatibility.packages entry (default: installed versions)")
    ap.add_argument("--contributor", action="append", default=[], metavar="NAME", help="contributor written in NOTICE and manifest (repeatable)")
    ap.add_argument("--cert-verdict", default=None, help="t109r: TASK-113 / TASK-116 batch verdict JSON; b1-98k: TASK-114 / TASK-115 1-slot verdict. "
                                                         "Packaged as ref/cert_verdict.json; context.max_tokens from it. Refused with dyn-b4 (uncertified: "
                                                         "context.max_tokens = the engine's physical 98,304)")
    ap.add_argument("--summary", default=None, help="JSON summary file (new)")
    a = ap.parse_args(argv)
    if (a.profile != "b1-98k") != bool(a.warm_ref):
        ap.error("--warm-ref is required with --profile t109r / dyn-b4 and refused with --profile b1-98k")
    if (a.profile == "dyn-b4") != bool(a.dyn_glue) or (a.profile == "dyn-b4" and a.cert_verdict):
        ap.error("--dyn-glue is required with --profile dyn-b4 only; --profile dyn-b4 takes no --cert-verdict (experimental, uncertified)")
    if a.dyn_l1 and a.profile != "dyn-b4":
        ap.error("--dyn-l1 is an option of --profile dyn-b4 only")
    try:
        over = dict(x.split("=", 1) for x in a.pkg_version)
        doc = pkg.build(a.out, engine_code=a.engine_code, fbxk_src=a.fbxk_src, sdk_layout=a.sdk_layout, cache_dir=a.cache_dir, warm_ref=a.warm_ref,
                        levers_env=a.levers_env, release=a.release, snapshot=a.snapshot, source_license_file=a.source_license,
                        copyright_holder=a.copyright_holder, contributors=a.contributor, packages=pkg.detect_packages(over), model_name=a.model_name,
                        revision=a.revision, cert_verdict=a.cert_verdict, profile=a.profile, dyn_glue=a.dyn_glue, dyn_l1=a.dyn_l1, log=log)
    except (pkg.PackageError, OSError, ValueError) as ex:
        log(f"pack failed: {type(ex).__name__}: {ex}")
        _new_json(a.summary, {"ok": False, "error": f"{type(ex).__name__}: {ex}"})
        return 1
    _new_json(a.summary, {"ok": True, **doc})
    print(json.dumps({"ok": True, **doc}, default=str))
    return 0


def verify(argv) -> int:
    ap = argparse.ArgumentParser(prog="python -m fbxk verify", description="check an fbxk package file (full) or an extracted package directory")
    ap.add_argument("package")
    ap.add_argument("--summary", default=None, help="JSON summary file (new)")
    a = ap.parse_args(argv)
    try:
        if os.path.isdir(a.package):
            m, configs, oc, receipt = pkg.check_extracted(a.package)
            doc = {"path": os.path.abspath(a.package), "ok": True, "release_version": m["release_version"], "profile": pkg.profile_of(configs),
                   "files": len(m["files"]),
                   "hashes_verified": False, "checked": "extracted directory: receipt, manifest rules, member sizes", "receipt": receipt}
        else:
            doc = pkg.verify(a.package)
    except (pkg.PackageError, OSError) as ex:
        doc = {"path": os.path.abspath(a.package), "ok": False, "error": f"{type(ex).__name__}: {ex}"}
    _new_json(a.summary, doc)
    print(json.dumps(doc, default=str))
    return 0 if doc["ok"] else 1


def extract(argv) -> int:
    ap = argparse.ArgumentParser(prog="python -m fbxk extract", description="extract an fbxk package into a NEW directory (sha256 of every member checked)")
    ap.add_argument("package")
    ap.add_argument("dest")
    a = ap.parse_args(argv)
    try:
        doc = {"ok": True, **pkg.extract(a.package, a.dest, log)}
    except (pkg.PackageError, OSError) as ex:
        doc = {"ok": False, "error": f"{type(ex).__name__}: {ex}"}
    print(json.dumps(doc, default=str))
    return 0 if doc["ok"] else 1


COMMANDS = {"serve": serve, "pack": pack, "verify": verify, "extract": extract}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in COMMANDS:
        print("usage: python -m fbxk {serve|pack|verify|extract} ...   (python -m fbxk serve --help)", file=sys.stderr)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2
    return COMMANDS[argv[0]](argv[1:])
