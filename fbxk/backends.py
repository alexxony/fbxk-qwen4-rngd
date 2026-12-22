"""fbxk backends (TASK-112): the engine + text codec one server process runs on. Stdlib only at import; nothing of the engine is re-implemented here.

Engine: bench/serve_bench.py is imported unchanged and its own functions are called in the order of serve_bench.execute (:1496-1565) for
`--engine batchA --schedule S2`: parse, run_model import from --code-root, load_batch_module, warmup_a / s2_scheduler / sampling imported next to
batch_engine_a.py, read_levers (on14 required on the NPU, :1512-1514), RealBatchEngineA(a, rm).load(), run_warmup (warmup_a.warmup, with --warm-ref the
op-order check against the fill process, :1252-1273). Left out on purpose: the bench header / environment record, the idle and post-load windows and the
samplers (measurement only). `--dry-schedule` takes serve_bench.FakeBatchEngineA (batch_engine_a.FakeBackend) through the same calls: the CPU path.
build() runs on the thread that later runs the scheduler (the main thread, cli.serve): Runtime, Engine.load, the pools and the warm-up stay on it.

Engine configuration = T109r, fixed (DEC-099 Selected Approach 2; server handoff/serving/task109/run_smoke.sh t109r arguments): T109R below. serve_bench's
own defaults are not T109r (serve_bench.py:162,166-168); an option that contradicts T109R -> SetupError. The NPU path also needs --levers-env (on14) and
--warm-ref (the fill process's bench.jsonl). After the warm-up the setup fails (port never opened) unless warmup_a.verify (warmup_a.py:144-154) against
the fill reports op_order_equal, no new trace and no new program, and classes_complete holds.

Text: HfCodec = chat.py's text path (tokenizer-compat of the snapshot, clean_up_tokenization_spaces=False, stop ids = generation_config eos ids +
<|im_end|>: chat.py:270-276; render: chat.py:202-204; <think> / </think> ids: chat.py:153-154; n_valid = len(tok): chat.py:293). transformers is imported
only after the warm-up, so after Runtime as chat.py:270-271 requires. FakeCodec = a stand-in without tokenizer files for --dry-schedule (a token id
decodes to "<id>").

Context limit (TASK-113 PREREG_v1 section 3): build(cert_verdict=FILE) re-derives what the batch verdict (handoff/serving/task113 t113_judge_batch.py
--out, out/judge_long_batch_t113.json) has to bind from the running engine after the warm-up and compares: classes 16K / 32K status, tol sha256,
addendum sha256, PREREG_v1.md sha256 (pinned constants below), sha256 of every engine/*.py and kernels/*.py of the code root, the T109R fields
(slots 4), the lever file sha256 and the warm-up op order sha256. Limit = 32,768 when both classes PASS, 16,384 when only 16K PASS, else, on any
missing or differing field, or without a verdict: the engine's state.CERTIFIED_MAX_TOKENS (4,608). One startup log line gives the limit and why.

Profile b1-98k (TASK-114 Work Plan 4; cli --profile b1-98k; the T109r path above is untouched): build_b1 drives serve_bench's own B=1 engine
(`--engine b1 --slots 1`: RealEngine / FakeEngine, serve_bench.py:404-520 on the code_c98w5 copy, built in execute's b1 order :1499-1566) through
B1Scheduler: FIFO, one request at a time, each request as serve_bench.serve (:888-936) runs it (U22 reset -> prefill -> pick token 1 -> decode steps),
with s2_scheduler's end rules (stop / length / position_cap / timeout / error) and fbxk's cancel; tokens reach EngineHost through the same on_token /
on_done callbacks. Context limit (cert_limit_b1): the TASK-114 combined verdict (handoff/serving/task114/t114_bind_verdict.py --out, format
t114_cert_verdict_v1) against values recomputed at startup: the engine/ + kernels/ *.py sha256 table of --code-root, <code-root>/CAPACITY.json
sha256 + values, the lever file sha256, plus format / judge sha256 / regression tol sha256 (pinned) and the class -> limit rule of the binder.
The TASK-115 combined verdict (handoff/serving/task115/t115_bind_verdict.py --out, format t115_cert_verdict_v1) is checked the same way against its
bind_ref.items (engine/ + kernels/ table, CAPACITY.json sha256, lever file sha256) with both judge sha256 values pinned (B1_VERDICT).
Limit = 98,304 (16K, 32K, 64K, 98K PASS), 65,536 (16K, 32K, 64K PASS), else, on any missing or differing field, or without a verdict, 4,608.

Profile dyn-b4 (TASK-158; cli --profile dyn-b4; EXPERIMENTAL, UNCERTIFIED; the two profiles above are untouched): build_dyn loads the TASK-114 98K code
root (code_c98w5) and the dynamic-KV B4 modules (serving/qwen4_port/dynamic + the TASK-158 glue g3_dynamic / warm_dynamic) in the order of
handoff/serving/task158/serve_dynamic.py _run (:728-748) with the Runtime options of g3_dynamic._runtime (:180-190): Runtime -> Engine.load ->
npu_backend.npu_scheduler(engine).e (one DynamicBatch: 4 rows, one 131,072-token KV pool, at most 98,304 tokens = prompt + max_tokens reserved per
request) -> warm_dynamic.warmup(batch) right after the load. dyn_warmup then checks the warm-up before the port opens: every planned (unit, shape)
(57: g3_dynamic._shapes over warmup_a.WARM_PROMPTS; release 0.2 with --lite-staging --device-reset: 60 = + the 3 U22D reset programs) completed, nothing else called, no file added to the compile cache under --ensure, no compile
failure entry, no exception, and, when a warm-up plan with a fill reference is given (--warm-plan; a package's ref/dyn_warm_plan.json), the same SDK
op order as the process that filled the cache (FAIL-069, DEC-092); any failure -> SetupError naming the first missing (unit, shape) (cli rc 2).
DynBackend + DynHost = handoff/serving/task158/dynamic_api.py _Backend + ValidationHost on EngineHost (HfCodec, greedy / sampling pickers, tick,
close). The limit is the engine's physical bound, never a certified length: no --cert-verdict, and the public 32K / 98K certifications do not apply.
--dry-schedule: the same DynamicBatch / KVPool / scheduler over dynamic/replay.py AttentionReplay (projected attention, torch on the CPU) + FakeCodec.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import importlib
import json
import os
import sys
import threading
import time
import types

from . import scheduler
from .engine_host import EngineHost, OverLimit

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "qwen4_port", "bench")  # serving/qwen4_port/bench
EFFORTS = ("off", "low", "high", "xhigh")  # chat.py:50 --reasoning-effort choices
T109R = ("--engine", "batchA", "--schedule", "S2", "--slots", "4", "--k", "1", "--eager-reset", "--lite-staging", "--device-reset", "--fragments", "on",
         "--ensure")  # serve_bench options of the t109r arm, prepended to the user's options
T109R_FIELDS = {"engine": "batchA", "schedule": "S2", "slots": 4, "k": 1, "eager_reset": True, "lite_staging": True, "device_reset": True,
                "fragments": "on", "ensure": True, "split": "off", "gen_poisson": None}


# ---------------------------------------------------------------------------------------------------- context limit (TASK-113 PREREG_v1 section 3)
CERT_CLASSES = ("16K", "32K")  # tol long_rule.classes keys = the verdict's classes keys (t113_judge_batch.py:142,339)
CERT_LIMIT_BOTH, CERT_LIMIT_16K = 32768, 16384
CERT_TOL_SHA256 = "0f8e364e301a031c6e101c7646e3916417a8a1e8090f9af758a8227872ac286e"  # PREREG_v1 section 0 (DEC-091 tol)
CERT_ADDENDUM_SHA256 = "9c2887bb772b634c33ab2057b32bfcf2aa681a7d8ba225ac44d2fd4e71795a40"  # PREREG_v1 section 2 (out/t113_tol_addendum.json)
CERT_PREREG_SHA256 = "752bc2510d28633fadf94d1fbed340c1e3ed84737b64152e6d6414cbeabe0b08"  # PREREG_v1.md as frozen 2026-12-11T23:00:46Z (DEC-101)
CERT_CODE_DIRS = ("engine", "kernels")
# TASK-116 combined verdict (DEC-104 8): 16K evidence = TASK-113 (the pins above + its judge output), 32K evidence = the task116 run + the combiner.
CERT_COMBINED_FORMAT = "t116_combined_v1"
CERT_T113_JUDGE_SHA256 = "8bb841318884e48700f8f84dcca1eaaba82493cc3986c1f273b7ba627b7c24e3"  # task113/out/judge_long_batch_t113.json (DEC-104 8)
CERT16_PINS = {"evidence.16K.prereg_sha256": CERT_PREREG_SHA256, "evidence.16K.addendum_sha256": CERT_ADDENDUM_SHA256,
               "evidence.16K.tol_sha256": CERT_TOL_SHA256, "evidence.16K.judge_sha256": CERT_T113_JUDGE_SHA256}
# Frozen 2026-12-13 after the TASK-116 verdict (DEC-104 8): PREREG v2 frozen 14:24:25Z, addendum, DEC-091 tol, judge output out/judge_t116_raw.json,
# combiner t116_bind_verdict.py; any pin set to None again means the 32K class is never certified (16,384 at most).
CERT32_PINS = {"evidence.32K.prereg_sha256": "bca3500c6f47f1ff2bfa9f97e67bd963ecd26fc19e6ae22167cd654d2ab3e289",
               "evidence.32K.addendum_sha256": "c1d6ab1b2b7f0e21d5560133cafa337c74371dbbb8732afdde57dd8eb7dcc164",
               "evidence.32K.tol_sha256": "0f8e364e301a031c6e101c7646e3916417a8a1e8090f9af758a8227872ac286e",
               "evidence.32K.judge_sha256": "5b642e250f75275ef8ca5518a186e0da25f99656d86bb00e428fc2217d225b71",
               "combiner_sha256": "597f2436152cd7f8fe7322c2b54b7d22b78849b653e11ec5f87805834326a2b3"}
_MISSING = object()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _hex64(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def code_sha256(code_root: str) -> dict:
    """{"engine/<f>.py" | "kernels/<f>.py": sha256} of the *.py files directly under the two directories (the enumeration of t113_batch_long.py:353-358)."""
    out = {}
    for sub in CERT_CODE_DIRS:
        d = os.path.join(code_root, sub)
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.endswith(".py") and os.path.isfile(os.path.join(d, fn)):
                out[f"{sub}/{fn}"] = _sha256(os.path.join(d, fn))
    return out


def cert_observed(code_root: str, fields: dict, levers_file_sha256, warm_op_order_sha256, foreign=()) -> dict:
    """What this engine is, in the verdict's binding fields. foreign: engine modules loaded from outside <code_root>/engine (any -> mismatch)."""
    return {"code_sha256": code_sha256(code_root), "t109r_fields": {k: fields.get(k, _MISSING) for k in T109R_FIELDS},
            "levers_file_sha256": levers_file_sha256, "warm_op_order_sha256": warm_op_order_sha256, "foreign": sorted(foreign)}


def _at(doc, path: str):
    for k in path.split("."):
        if not isinstance(doc, dict) or k not in doc:
            return _MISSING
        doc = doc[k]
    return doc


def _prereg_sha(content):
    """The PREREG_v1.md line of the PREREG sha file content (sha256sum format) the judge copies from the runner summary."""
    if not isinstance(content, str):
        return _MISSING
    shas = {p[0] for p in (ln.split() for ln in content.splitlines()) if len(p) >= 2 and os.path.basename(p[-1].lstrip("*")) == "PREREG_v1.md"}
    return shas.pop() if len(shas) == 1 else _MISSING


def cert_limit(path: str | None, observed: dict, base: int) -> dict:
    """Context limit from a batch verdict file -> {"limit", "reason", "file", "sha256", "format", "classes", "mismatch", "mismatch_32k", "base"}.
    v1 (TASK-113 judge + bindings, no "format"): a field the file lacks counts as a mismatch; any mismatch, a missing / unreadable file or classes
    without 16K PASS -> base (the engine's CERTIFIED_MAX_TOKENS). t116_combined_v1 (DEC-104 8): an engine binding or 16K evidence (CERT16_PINS)
    mismatch or 16K not PASS -> base; a 32K evidence (CERT32_PINS; a pin None = not frozen) mismatch or 32K not PASS -> 16,384; else 32,768."""
    rec = {"file": os.path.abspath(path) if path else None, "sha256": None, "format": None, "base": base, "limit": base, "classes": None,
           "mismatch": [], "mismatch_32k": []}
    if not path:
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: no --cert-verdict"}
    try:
        with open(path, "rb") as f:
            raw = f.read()
        v = json.loads(raw)
    except (OSError, ValueError) as ex:
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: --cert-verdict {path} unreadable ({type(ex).__name__}: {ex})"}
    rec["sha256"] = hashlib.sha256(raw).hexdigest()
    combined = _at(v, "format") == CERT_COMBINED_FORMAT
    rec["format"] = CERT_COMBINED_FORMAT if combined else "t113_v1"
    mis, mis32 = rec["mismatch"], rec["mismatch_32k"]

    def same(field: str, got, want, out=mis) -> None:
        if got is _MISSING:
            out.append(f"{field} missing")
        elif got != want:
            out.append(f"{field} {str(got)[:16]} != {str(want)[:16]}")

    st = {c: _at(v, f"classes.{c}.status") for c in CERT_CLASSES}
    for c, s in st.items():
        if s is _MISSING:
            (mis32 if combined and c == "32K" else mis).append(f"classes.{c}.status missing")
    rec["classes"] = {c: (None if s is _MISSING else s) for c, s in st.items()}
    if combined:
        for k, want in CERT16_PINS.items():
            same(k, _at(v, k), want)
    else:
        same("tol.sha256", _at(v, "tol.sha256"), CERT_TOL_SHA256)
        same("addendum.sha256", _at(v, "addendum.sha256"), CERT_ADDENDUM_SHA256)
        same("prereg_sha_file.content PREREG_v1.md", _prereg_sha(_at(v, "prereg_sha_file.content")), CERT_PREREG_SHA256)
    code, want = _at(v, "code_sha256"), observed["code_sha256"]
    if code is _MISSING:
        mis.append("code_sha256 missing")
    elif not isinstance(code, dict) or not want:
        mis.append("code_sha256 not a file table" if want else "code_sha256: no engine / kernels files in the running code root")
    else:
        diff = sorted(k for k in set(code) | set(want) if code.get(k) != want.get(k))
        if diff:
            mis.append(f"code_sha256 differs: {', '.join(diff[:4])}{' ...' if len(diff) > 4 else ''} ({len(diff)} files)")
    fields, want = _at(v, "t109r_fields"), observed["t109r_fields"]
    if not isinstance(fields, dict):
        mis.append("t109r_fields missing")
    else:
        for k in T109R_FIELDS:
            same(f"t109r_fields.{k}", fields.get(k, _MISSING), want[k])
        if want["slots"] != 4 or fields.get("slots") != 4:
            mis.append(f"slots: verdict {fields.get('slots')}, engine {want['slots']}, required 4")
    for k in ("levers_file_sha256", "warm_op_order_sha256"):
        if not _hex64(observed[k]):
            mis.append(f"{k}: the running engine has none")
        else:
            same(k, _at(v, k), observed[k])
    if observed["foreign"]:
        mis.append(f"engine modules outside <code_root>/engine: {', '.join(observed['foreign'])}")
    head = f"--cert-verdict {rec['file']} (sha256 {rec['sha256'][:12]})"
    if mis:
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: {head} does not match this engine: {'; '.join(mis)}"}
    cls = ", ".join(f"{c} {s}" for c, s in rec["classes"].items())
    if st["16K"] != "PASS":
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: {head}: {cls}"}
    if combined:
        unset = [k for k, want in CERT32_PINS.items() if want is None]
        if unset:
            mis32.append(f"32K pins not frozen in fbxk: {', '.join(unset)}")
        else:
            for k, want in CERT32_PINS.items():
                same(k, _at(v, k), want, mis32)
        if mis32:
            return rec | {"limit": CERT_LIMIT_16K, "reason": f"{head}: {cls}, 16K evidence equal, 32K not certified: {'; '.join(mis32)}"}
    if st["32K"] == "PASS":
        return rec | {"limit": CERT_LIMIT_BOTH, "reason": f"{head}: {cls}, every binding equal"}
    return rec | {"limit": CERT_LIMIT_16K, "reason": f"{head}: {cls}, every binding equal"}


def fill_op_order_sha256(warm_ref: str):
    """after.op_order_sha256 of the 'warmup' line of a fill bench.jsonl (the op order a server started on it must reproduce), None if absent."""
    with open(warm_ref, encoding="utf-8") as f:
        for ln in f:
            if '"kind": "warmup"' in ln:
                return (json.loads(ln).get("after") or {}).get("op_order_sha256")
    return None


def _path_first(d: str) -> None:
    d = os.path.abspath(d)
    if d in sys.path:
        sys.path.remove(d)
    sys.path.insert(0, d)


def load_bench(bench_dir: str = BENCH_DIR):
    """bench/serve_bench.py as a module (stdlib only at module level; test_s2_scheduler.py imports it the same way)."""
    if not os.path.isfile(os.path.join(bench_dir, "serve_bench.py")):
        raise FileNotFoundError(f"{bench_dir}: no serve_bench.py (--bench-dir)")
    _path_first(bench_dir)
    return importlib.import_module("serve_bench")


def engine_args(sb, argv):
    """serve_bench.parse over T109R + the engine options of `fbxk serve` (raises sb.SetupError). Bench-only options (--cells, ...) are parsed and unused."""
    a = sb.parse([*T109R, *argv])
    bad = {k: getattr(a, k) for k, v in T109R_FIELDS.items() if getattr(a, k) != v}
    if bad:
        raise sb.SetupError(f"fbxk serve runs the T109r engine configuration only ({' '.join(T109R)}); got {bad}")
    if not a.dry_schedule and not (a.warm_ref and a.levers_env):
        raise sb.SetupError("the NPU engine needs --levers-env (on14.env) and --warm-ref (bench.jsonl of the fill process)")
    return a


class WarmLog:
    """The `rec` of serve_bench.run_warmup: keeps its lines (mark / warmup) in memory."""

    def __init__(self):
        self.lines: list = []

    def put(self, kind: str, **rec) -> None:
        self.lines.append({"kind": kind, **rec})


class FakeCodec:
    """--dry-schedule text stand-in. decode: "<id>" per token; encode: one id per UTF-8 byte (1000 + byte); chat: "role: content\\n" lines, then the
    prefilled <think> (+ </think> when the effort is off), the layout chat.py:194 describes. stop ids = the real chat stop ids (the fake device never
    emits them; tests set stop_ids / think_close to tokens of the fake rule)."""
    efforts = EFFORTS

    def __init__(self, stop_ids=(248046, 248044), think_open: int = 248068, think_close: int = 248069, n_valid: int = 248077):
        self.stop_ids, self.think_open, self.think_close, self.n_valid = frozenset(stop_ids), think_open, think_close, n_valid

    def encode(self, text: str) -> list[int]:
        return [1000 + b for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return "".join(f"<{int(i)}>" for i in ids)

    def render_chat(self, messages: list, effort: str) -> list[int]:
        ids = self.encode("".join(f"{m['role']}: {m['content']}\n" for m in messages)) + [self.think_open]
        return ids + [self.think_close] if effort == "off" else ids


class HfCodec:
    """chat.py's text path over a tokenizer object (tokenizer-compat in production, a stand-in in the tests). Tokenizer calls are serialized (HTTP threads
    share it)."""
    efforts = EFFORTS

    def __init__(self, tok, eos):
        """eos: generation_config.json eos_token_id (int or list). Stop ids = eos ids + <|im_end|> (chat.py:274-276)."""
        self.tok = tok
        self.stop_ids = frozenset({int(i) for i in (eos if isinstance(eos, list) else [eos])} | {tok.convert_tokens_to_ids("<|im_end|>")})
        self.think_open, self.think_close = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")  # chat.py:153-154
        self.n_valid = len(tok)  # chat.py:293
        self._lock = threading.Lock()

    @classmethod
    def from_snapshot(cls, snapshot: str) -> HfCodec:
        from transformers import AutoTokenizer  # noqa: PLC0415 - only after engine.Runtime exists (chat.py:270-271: an earlier import trips its furiosa guard)

        tok = AutoTokenizer.from_pretrained(os.path.join(snapshot, "tokenizer-compat"), clean_up_tokenization_spaces=False)  # chat.py:273
        with open(os.path.join(snapshot, "generation_config.json"), encoding="utf-8") as f:
            eos = json.load(f)["eos_token_id"]
        return cls(tok, eos)

    def encode(self, text: str) -> list[int]:
        with self._lock:
            return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids) -> str:
        with self._lock:
            return self.tok.decode(ids)

    def render_chat(self, messages: list, effort: str) -> list[int]:
        """chat.py:202-204 Chat.render with reasoning_effort = effort."""
        with self._lock:
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, reasoning_effort=effort, preserve_thinking=True)
            return self.tok.encode(text, add_special_tokens=False)


class Backend:
    """What EngineHost (bea, S2, Scheduler, policy, timeout_s, ids_sha, startup, tick, end_info, close) and the API (codec, limit, make_picker) use."""

    def __init__(self, sb, a, en, codec, limit: int, ids_sha, startup: dict):
        self.sb, self.a, self.en, self.codec, self.limit, self.ids_sha, self.startup = sb, a, en, codec, limit, ids_sha, startup
        self.bea, self.S2, self.dry, self.timeout_s = en.bea, sb.s2_mod, bool(en.dry), a.timeout_s
        self.Scheduler = scheduler.cancellable(self.S2)
        self.policy = self.S2.Policy("S2", a.k, a.eager_reset, a.fragments == "on", *(() if a.split == "off" else (a.split,)))  # serve_bench.py:1357

    def make_picker(self, temperature: float, top_p: float, seed: int):
        """A request's token picker as serve_bench.py:1378-1382 makes it: None = the scheduler's sampling.greedy; else sampling.RowSampler(params).pick
        with n_valid = len(tokenizer) (chat.py:293). Host objects only, no engine call; ValueError on bad parameters. Dry: always greedy (int logits)."""
        samp = self.sb.samp_mod
        sp = samp.SamplingParams(float(temperature), float(top_p), int(seed), self.codec.n_valid)
        if sp.is_greedy or self.dry:
            return None
        return samp.RowSampler(sp).pick

    def tick(self) -> dict:
        """After every finished request (engine thread): take the Runtime phase records as serve_bench's take_ph does (rt.phases cleared, :436-442)."""
        return self.en.take_phases()

    def end_info(self) -> dict:
        """At shutdown: what serve_bench logs at its run end (:1573-1575 warmup_end verify against the fill, :1242-1249 warm_delta, compile_state)."""
        sb = self.sb
        end = sb.warm_mod.snapshot(self.bea)
        w = sb.WARM["record"]
        return {"compile_state": self.en.compile_state(), **sb.warm_delta(self.en),
                "warmup_end": sb.warm_mod.verify(w, sb.WARM["fill"] or w, end=end), "against": "fill" if sb.WARM["fill"] else "self"}

    def close(self) -> None:
        self.en.close()


def build(sb, a, log=lambda msg: None, cert_verdict: str | None = None) -> Backend:
    """Main thread. Engine build + load + warm-up in serve_bench.execute's order, the warm-up checks, the codec, then the context limit (cert_limit of
    cert_verdict against this engine). Raises sb.SetupError for setup problems (nothing served)."""
    _path_first(os.path.join(a.code_root, "engine"))
    rm = importlib.import_module("run_model")  # engine code of --code-root (imports engine.py; no torch / furiosa at import)
    sb.rm_ids_sha = rm.ids_sha
    sb.batch_mod = sb.load_batch_module(a.batch_engine_a, "t107_batch_engine_a")
    _path_first(os.path.dirname(os.path.abspath(a.batch_engine_a)))  # warmup_a / s2_scheduler / sampling sit next to batch_engine_a.py
    sb.warm_mod, sb.s2_mod, sb.samp_mod = (importlib.import_module(m) for m in ("warmup_a", "s2_scheduler", "sampling"))
    s2_sha = scheduler.check_sha(sb.s2_mod.__file__, sb.SetupError)
    levers = sb.read_levers(a.levers_env, rm.eng.LEVERS)
    if not a.dry_schedule:
        if levers["config"] != "on14":
            raise sb.SetupError(f"--engine batchA runs on the on14 lever set only (DEC-090 section 4), got {levers['config']}")
        for fn in ("generation_config.json", os.path.join("tokenizer-compat", "tokenizer.json")):  # fail before the load, not after it
            if not os.path.isfile(os.path.join(a.snapshot, fn)):
                raise sb.SetupError(f"--snapshot {a.snapshot}: {fn} missing")
    en = (sb.FakeBatchEngineA if a.dry_schedule else sb.RealBatchEngineA)(a, rm)  # real: Runtime + Engine objects (nothing loaded yet)
    try:
        log(f"loading the engine (slots {a.slots}{', dry' if a.dry_schedule else ''}) ...")
        t0 = time.perf_counter_ns()
        ld = en.load()
        load = {"seconds": (time.perf_counter_ns() - t0) / 1e9, "fusion": ld.get("fusion"), "pools": ld.get("pools"), "compile_state": en.compile_state()}
        rec = WarmLog()
        sb.run_warmup(a, en, rec)  # SetupError when the op order differs from --warm-ref (serve_bench.py:1268-1270)
        w = next(x for x in rec.lines if x["kind"] == "warmup")
        codec = FakeCodec() if a.dry_schedule else HfCodec.from_snapshot(a.snapshot)
        samp = sb.samp_mod
        if not a.dry_schedule and not samp.MIN_VALID <= codec.n_valid <= samp.LM_HEAD_ROWS:
            raise sb.SetupError(f"len(tokenizer) {codec.n_valid} outside [{samp.MIN_VALID}, {samp.LM_HEAD_ROWS}] (sampling.RowSampler n_valid)")
        fill = sb.WARM["fill"]
        ver = sb.warm_mod.verify(w, fill or w, end=sb.warm_mod.snapshot(en.bea))  # dry / no fill: against itself (serve_bench.py:1575)
        bad = [r for r, b in (("op order differs from the fill process", not ver["op_order_equal"]), ("new traces after warm-up", ver["new_traces"] != 0),
                              ("new programs after warm-up", bool(ver["new_programs"])), ("chunk classes incomplete", ver["classes_complete"] is not True)) if b]
        if bad:
            raise sb.SetupError(f"warm-up check failed: {', '.join(bad)}: {json.dumps({k: ver[k] for k in ('op_order_sha256', 'fill_op_order_sha256', 'new_traces', 'new_programs', 'classes_complete')})}")
        warm = {"op_order_sha256": w["after"]["op_order_sha256"], "op_order_len": w["after"]["op_order_len"], "op_counter": w["after"]["op_counter"],
                "wall_s": round(w["wall_ns"] / 1e9, 3), "classes_complete": w["classes_complete"], "pools": list(en.bea.sizes), "verify": ver,
                "against": "fill" if fill else "self", "warm_ref": None if not a.warm_ref else {"file": os.path.abspath(a.warm_ref), "sha256": sb.file_sha(a.warm_ref)},
                "compile_state": en.compile_state()}
        startup = {"dry": bool(a.dry_schedule), "s2_scheduler": {"file": os.path.abspath(sb.s2_mod.__file__), "sha256": s2_sha},
                   "config": {k: getattr(a, k) for k in (*T109R_FIELDS, "code_root", "cache_dir", "snapshot", "sdk_layout", "levers_env", "warm_ref", "timeout_s")},
                   "levers": {"config": levers["config"], "file": levers["file"], "file_sha256": levers["file_sha256"]}, "load": load, "warm": warm}
        log(f"warm-up done: op order {warm['op_order_sha256'][:12]} len {warm['op_order_len']} ({warm['against']}), {warm['wall_s']} s")
        eng_dir = os.path.realpath(os.path.join(a.code_root, "engine"))
        foreign = [m.__file__ for m in (rm, sb.batch_mod, sb.warm_mod, sb.s2_mod, sb.samp_mod) if os.path.dirname(os.path.realpath(m.__file__)) != eng_dir]
        cert = cert_limit(cert_verdict, cert_observed(a.code_root, {k: getattr(a, k) for k in T109R_FIELDS}, levers["file_sha256"], warm["op_order_sha256"],
                                                      foreign), rm.S.CERTIFIED_MAX_TOKENS)
        startup["cert"] = cert
        log(f"context limit {cert['limit']} (prompt + max_tokens): {cert['reason']}")
        return Backend(sb, a, en, codec, cert["limit"], rm.ids_sha, startup)
    except BaseException:
        en.close()
        raise


# ---------------------------------------------------------------------------------------------------- profile b1-98k (TASK-114 Work Plan 4)
B1 = ("--engine", "b1", "--slots", "1", "--ensure")  # serve_bench options of the B=1 engine (serve_bench.py:161-162,225), prepended to the user's options
B1_FIELDS = {"engine": "b1", "slots": 1, "ensure": True, "gen_poisson": None}
T114_FORMAT = "t114_cert_verdict_v1"  # t114_bind_verdict.py:111
T114_CLASSES = ("16K", "32K", "64K", "98K")  # t114_bind_verdict.py:40
T114_LIMIT_ALL, T114_LIMIT_64K = 98304, 65536  # t114_bind_verdict.py:41
T114_JUDGE_SHA256 = "969b8348cca2f88158946d7dbecf8cf404ca12881c2e28f07782d5d90c0460e9"  # t114_bind_verdict.py:37 (golden/judge_long.py, unmodified)
# regression tol (16K / 32K) = CERT_TOL_SHA256 (t114_bind_verdict.py:38). The new 64K / 98K tol and the TASK-114 PREREG are not frozen in fbxk:
# the verdict must carry both as sha256 values (checked for form only; t114_bind_verdict.py refuses judge outputs / runs bound to other values).
# TASK-115 combined verdict (handoff/serving/task115/t115_bind_verdict.py --out): same classes and limit rule (limit_of :98-103), two judges, the
# binding values under bind_ref.items (:181, bound_items :89-91; CAPACITY.json sha only, no values).
T115_FORMAT = "t115_cert_verdict_v1"  # t115_bind_verdict.py:172
T115_NEW_JUDGE_SHA256 = "f13418ea20638d5841ccf596e3ffcb1a8383be940b80ca88918976ffc4b57178"  # t115_judge.py (tol kl_rule.judge_script, :124, :176)
T115_REG_PREREG_SHA256 = "96da41102eaa1b19b16ad2d9f8d3e796dbe0cf2214c6ae8a02875f2a3f8b6724"  # task114/PREREG_v1.md (t115_bind_verdict.py:41, :178)
# per format: pinned fields, sha256-form fields, binding field paths (code table, CAPACITY.json sha, CAPACITY.json values or None, lever file sha)
B1_VERDICT = {T114_FORMAT: {"pins": {"judge_sha256": T114_JUDGE_SHA256, "tol.reg.sha256": CERT_TOL_SHA256}, "forms": ("tol.new.sha256", "prereg.sha256"),
                            "bind": ("code_sha256", "capacity_json.sha256", "capacity_json.values", "levers_file_sha256")},
              T115_FORMAT: {"pins": {"judge_outputs.reg.judge_sha256": T114_JUDGE_SHA256, "judge_outputs.new.judge_sha256": T115_NEW_JUDGE_SHA256,
                                     "tol.reg.sha256": CERT_TOL_SHA256, "prereg.reg.sha256": T115_REG_PREREG_SHA256},
                            "forms": ("tol.new.sha256", "prereg.new.sha256", "bind_ref.sha256"),
                            "bind": ("bind_ref.items.code_sha256", "bind_ref.items.capacity_json_sha256", None, "bind_ref.items.levers_file_sha256")}}


def t114_limit_rule(status: dict):
    """t114_bind_verdict.limit_of (:53-58) written out: 16K, 32K, 64K, 98K PASS -> 98,304; 16K, 32K, 64K PASS -> 65,536; else None (no 1-slot profile)."""
    if all(status.get(c) == "PASS" for c in T114_CLASSES):
        return T114_LIMIT_ALL
    if all(status.get(c) == "PASS" for c in T114_CLASSES[:3]):
        return T114_LIMIT_64K
    return None


def capacity_of(code_root: str):
    """{"sha256", "values"} of <code_root>/CAPACITY.json (make_code_c.py; t114_long_cert.precondition records the same two), None if missing / unreadable."""
    try:
        with open(os.path.join(code_root, "CAPACITY.json"), "rb") as f:
            raw = f.read()
        doc = json.loads(raw)
    except (OSError, ValueError):
        return None
    return {"sha256": hashlib.sha256(raw).hexdigest(), "values": doc.get("values") if isinstance(doc, dict) else None}


def b1_observed(code_root: str, levers_file_sha256, capacity_rows: int, foreign=()) -> dict:
    """What this B=1 engine is, in the TASK-114 verdict's binding fields. capacity_rows: KV rows of the loaded engine (state.NB - 1)."""
    return {"code_sha256": code_sha256(code_root), "capacity_json": capacity_of(code_root), "levers_file_sha256": levers_file_sha256,
            "capacity_rows": capacity_rows, "foreign": sorted(foreign)}


def cert_limit_b1(path: str | None, observed: dict, base: int) -> dict:
    """Context limit of profile b1-98k from a TASK-114 or TASK-115 combined verdict (B1_VERDICT by its "format"; any other format is checked as TASK-114
    and fails the format check) -> {"limit", "reason", "file", "sha256", "classes", "verdict_limit", "mismatch", "base"}. A field the file lacks counts
    as a mismatch; any mismatch, a missing / unreadable file or classes without a 1-slot profile -> base."""
    rec = {"file": os.path.abspath(path) if path else None, "sha256": None, "base": base, "limit": base, "classes": None, "verdict_limit": None, "mismatch": []}
    if not path:
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: no --cert-verdict"}
    try:
        with open(path, "rb") as f:
            raw = f.read()
        v = json.loads(raw)
    except (OSError, ValueError) as ex:
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: --cert-verdict {path} unreadable ({type(ex).__name__}: {ex})"}
    rec["sha256"] = hashlib.sha256(raw).hexdigest()
    mis = rec["mismatch"]

    def same(field: str, got, want) -> None:
        if got is _MISSING:
            mis.append(f"{field} missing")
        elif got != want:
            mis.append(f"{field} {str(got)[:16]} != {str(want)[:16]}")

    spec = B1_VERDICT[T115_FORMAT if _at(v, "format") == T115_FORMAT else T114_FORMAT]
    same("format", _at(v, "format"), T114_FORMAT if spec is B1_VERDICT[T114_FORMAT] else T115_FORMAT)
    st = {c: _at(v, f"classes.{c}.status") for c in T114_CLASSES}
    for c, s in st.items():
        if s is _MISSING:
            mis.append(f"classes.{c}.status missing")
    rec["classes"] = {c: (None if s is _MISSING else s) for c, s in st.items()}
    rule = t114_limit_rule(rec["classes"])
    vl = _at(v, "limit")
    rec["verdict_limit"] = None if vl is _MISSING else vl
    same("limit (the binder's class rule)", vl, rule)
    for k, want in spec["pins"].items():
        same(k, _at(v, k), want)
    for k in spec["forms"]:
        x = _at(v, k)
        if not _hex64(x):
            mis.append(f"{k} {'missing' if x is _MISSING else 'not a sha256'}")
    f_code, f_cap, f_values, f_lev = spec["bind"]
    code, want = _at(v, f_code), observed["code_sha256"]
    if code is _MISSING:
        mis.append(f"{f_code} missing")
    elif not isinstance(code, dict) or not want:
        mis.append(f"{f_code} not a file table" if want else f"{f_code}: no engine / kernels files in the running code root")
    else:
        diff = sorted(k for k in set(code) | set(want) if code.get(k) != want.get(k))
        if diff:
            mis.append(f"{f_code} differs: {', '.join(diff[:4])}{' ...' if len(diff) > 4 else ''} ({len(diff)} files)")
    cap = observed["capacity_json"]
    if cap is None:
        mis.append("<code_root>/CAPACITY.json missing or unreadable")
    else:
        same(f_cap, _at(v, f_cap), cap["sha256"])
        if f_values:
            same(f_values, _at(v, f_values), cap["values"])
    if not _hex64(observed["levers_file_sha256"]):
        mis.append("levers_file_sha256: the running engine has none")
    else:
        same(f_lev, _at(v, f_lev), observed["levers_file_sha256"])
    if rule is not None and rule > observed["capacity_rows"]:
        mis.append(f"limit {rule} > the engine's KV rows {observed['capacity_rows']} (state.NB - 1)")
    if observed["foreign"]:
        mis.append(f"engine modules outside <code_root>/engine: {', '.join(observed['foreign'])}")
    head = f"--cert-verdict {rec['file']} (sha256 {rec['sha256'][:12]})"
    if mis:
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: {head} does not match this engine: {'; '.join(mis)}"}
    cls = ", ".join(f"{c} {s}" for c, s in st.items())
    if rule is None:
        return rec | {"reason": f"engine CERTIFIED_MAX_TOKENS {base}: {head}: {cls} (no 1-slot profile)"}
    return rec | {"limit": rule, "reason": f"{head}: {cls}, every binding equal"}


def engine_args_b1(sb, argv, ensure: bool = True):
    """serve_bench.parse over B1 + the engine options of `fbxk serve --profile b1-98k` (raises sb.SetupError; serve_bench itself refuses the batchA-only
    options --schedule S2 / --warm-ref / --requests / --lite-staging / --device-reset for --engine b1, serve_bench.py:209-219). ensure=False (cli
    --no-ensure, only with --warmup-only: run_fbxk_b1_fill.sh) leaves --ensure out so the warm-up may compile into --cache-dir."""
    a = sb.parse([*(B1 if ensure else B1[:-1]), *argv])
    bad = {k: getattr(a, k) for k, v in (B1_FIELDS | {"ensure": ensure}).items() if getattr(a, k) != v}
    if bad:
        raise sb.SetupError(f"--profile b1-98k runs the B=1 engine only ({' '.join(B1)}); got {bad}")
    if not a.dry_schedule and not a.levers_env:
        raise sb.SetupError("the NPU engine needs --levers-env (the lever file the TASK-114 verdict binds)")
    return a


class B1Request:
    """One request of B1Scheduler: the s2_scheduler.Request fields (s2_scheduler.py:49-60) EngineHost and the API read."""
    __slots__ = ("req_id", "ids", "t_arr", "max_tokens", "stop", "meta", "picker", "row", "pool", "t_start", "t_tok", "tokens", "reason", "failure",
                 "interleaved_decode", "parts")

    def __init__(self, req_id, ids, t_arr: int, max_tokens: int, stop=frozenset(), meta=None, picker=None):
        if not ids or max_tokens < 1:
            raise ValueError(f"request {req_id}: empty prompt or max_tokens < 1")
        self.req_id, self.ids, self.t_arr, self.max_tokens, self.stop, self.meta = req_id, list(ids), int(t_arr), int(max_tokens), frozenset(stop), meta
        self.picker = picker
        self.row = self.pool = self.t_start = self.reason = self.failure = self.interleaved_decode = self.parts = None
        self.t_tok, self.tokens = [], []


def _err(ex: BaseException) -> dict:
    return {"type": "exception", "text": f"{type(ex).__name__}: {str(ex)[:2000]}"}  # s2_scheduler._err


class B1Scheduler:
    """FIFO, one request at a time on the B=1 engine. A request runs as serve_bench.serve (:888-936) runs it: U22 reset -> prefill -> pick token 1 ->
    decode steps (token time = perf_counter_ns right after the picker returned the host int). End rules as s2_scheduler: token in the stop set 'stop',
    max_tokens 'length', next decode position past the engine's KV rows 'position_cap', timeout from t_arr 'timeout' (checked when the request is taken
    and before every decode step), exception 'error' (the next request starts with its own U22 reset). Cancel as fbxk/scheduler.py: queued -> ended
    without device work before the running request's next decode step (or when taken); running -> ended before its next decode step. The prefill of
    a request runs whole (cancel / timeout seen after token 1).
    EngineHost surface of scheduler.cancellable(S2Scheduler): submit, cancel, run, steps / events / done, on_token(req_id, token, t_ns, reason) and
    on_done(request); the Runtime phase records of a request (serve_bench take_phases: prefill chunks, U22) go to request.parts['prefill_phases']."""

    def __init__(self, engine, policy=None, picker=None, on_token=None, on_done=None, timeout_s: float = 600.0, clock=time.perf_counter_ns):
        self.e, self.policy, self.picker = engine, policy, picker or engine.pick
        self.on_token, self.on_done, self.lim, self.clock = on_token, on_done, int(timeout_s * 1e9), clock
        self.queue: collections.deque = collections.deque()
        self.steps: list = []
        self.events: list = []
        self.done: list = []
        self.n_steps = 0
        self._cancel: set = set()

    def submit(self, req: B1Request) -> None:
        self.queue.append(req)

    def cancel(self, req_id) -> None:
        self._cancel.add(req_id)

    def run(self) -> list:
        """Until the queue is empty (on_token / on_done may submit more). Returns the finished requests in end order."""
        while self.queue:
            req = self.queue.popleft()
            wait = self.clock() - req.t_arr
            if req.req_id in self._cancel:
                self._end(req, scheduler.CANCELLED, {"type": scheduler.CANCELLED, "text": "cancelled before its prefill started"})
            elif wait > self.lim:
                self._end(req, "timeout", {"type": "timeout", "text": f"wait {wait / 1e9:.1f} s > {self.lim / 1e9} s before the request's prefill started"})
            else:
                try:
                    reason, failure = self._serve(req)
                except Exception as ex:  # noqa: BLE001 - per-request failure (serve_bench.serve); the next request resets the state
                    reason, failure = "error", _err(ex)
                self._end(req, reason, failure)
        return self.done

    def _serve(self, req: B1Request):
        e, clock = self.e, self.clock
        req.row, req.interleaved_decode, req.t_start = 0, 0, clock()
        self.events.append(("admit", req.req_id, 0, self.n_steps))
        e.reset()
        t1 = clock()
        lg = e.prefill(req.ids)
        t2 = clock()
        req.parts = {"wait_ns": req.t_start - req.t_arr, "reset_U22_ns": t1 - req.t_start, "prefill_ns": t2 - t1}
        reason = self._pick(req, lg)
        self.events.append(("first_token", req.req_id, 0, self.n_steps))
        while reason is None:
            if self._cancel:
                self._drop_queued()
            s0 = clock()
            if req.req_id in self._cancel:
                return scheduler.CANCELLED, {"type": scheduler.CANCELLED, "text": f"cancelled after {len(req.tokens)} tokens"}
            if s0 - req.t_arr > self.lim:
                return "timeout", {"type": "timeout", "text": f"{(s0 - req.t_arr) / 1e9:.1f} s since t_arr > {self.lim / 1e9} s after {len(req.tokens)} tokens"}
            pos = len(req.ids) + len(req.tokens) - 1
            lg = e.decode(req.tokens[-1], pos)
            self.n_steps += 1
            self.steps.append({"step": self.n_steps, "active": 1, "wall_ns": clock() - s0, "positions": [pos]})
            reason = self._pick(req, lg)
        return reason, None

    def _drop_queued(self) -> None:
        """Queued requests marked by cancel() end at once, no device work (fbxk/scheduler.py _drop_cancelled)."""
        for req in [q for q in self.queue if q.req_id in self._cancel]:
            self.queue.remove(req)  # callbacks of an earlier _end only append to the queue (submit)
            self._end(req, scheduler.CANCELLED, {"type": scheduler.CANCELLED, "text": "cancelled before its prefill started"})

    def _pick(self, req: B1Request, lg):
        tok = (req.picker or self.picker)(lg)
        t = self.clock()
        req.tokens.append(tok)
        req.t_tok.append(t)
        if tok in req.stop:
            reason = "stop"
        elif len(req.tokens) >= req.max_tokens:
            reason = "length"
        elif len(req.ids) + len(req.tokens) - 1 > self.e.max_pos:
            reason = "position_cap"
        else:
            reason = None
        if self.on_token is not None:
            self.on_token(req.req_id, tok, t, reason)
        return reason

    def _end(self, req: B1Request, reason: str, failure: dict | None = None) -> None:
        req.reason, req.failure = reason, failure
        if req.t_start is not None:  # the request ran: its Runtime phase records (a queued one takes none, they belong to the running request)
            try:
                ph = self.e.take_phases()
            except Exception as ex:  # noqa: BLE001
                ph = {"take_phases_error": f"{type(ex).__name__}: {ex}"}
            req.parts = (req.parts or {}) | {"prefill_phases": ph}
        try:
            if failure is not None and self.on_token is not None:
                self.on_token(req.req_id, None, self.clock(), reason)
            self.events.append(("end", req.req_id, req.row, reason, self.n_steps))
            self.done.append(req)
            if self.on_done is not None:
                self.on_done(req)
        finally:
            self._cancel.discard(req.req_id)


class B1Engine:
    """serve_bench's B=1 engine (RealEngine / FakeEngine) as B1Scheduler's device: slots 1, KV rows capacity_rows (state.NB - 1), the last decode
    position max_pos = capacity_rows - 1. take_phases keeps the last record for Backend.tick (EngineHost's phase check after every request)."""
    slots = 1

    def __init__(self, en, capacity_rows: int):
        self.en, self.capacity_rows, self.max_pos, self.last_phases = en, capacity_rows, capacity_rows - 1, {}
        self.reset, self.prefill, self.decode, self.pick = en.reset, en.prefill, en.decode, en.pick

    def take_phases(self) -> dict:
        self.last_phases = self.en.take_phases()
        return self.last_phases


class B1Backend(Backend):
    """Backend of profile b1-98k: the surface of Backend (make_picker and close inherited; sb.samp_mod = sampling of <code_root>/engine)."""
    Scheduler = B1Scheduler
    policy = None

    def __init__(self, sb, a, en, codec, limit: int, ids_sha, startup: dict, capacity_rows: int):
        self.sb, self.a, self.en, self.codec, self.limit, self.ids_sha, self.startup = sb, a, en, codec, limit, ids_sha, startup
        self.bea, self.dry, self.timeout_s = B1Engine(en, capacity_rows), bool(en.dry), a.timeout_s
        self.S2 = types.SimpleNamespace(Request=B1Request)  # EngineHost.submit builds jobs with backend.S2.Request

    def tick(self) -> dict:
        ph, self.bea.last_phases = self.bea.last_phases, {}
        return ph

    def end_info(self) -> dict:
        return {"compile_state": self.en.compile_state()}


B1_WARM_TOKENS = 8  # tokens per warm-up request: prompt 2048 decodes positions 2048..2054, both sides of DENSE_MAX_VISIBLE 2051


def b1_warmup_plan(S) -> list[dict]:
    """Synthetic token-id prompts that reach every program class of the B=1 engine. On code_c98w5 engine.py enumerate_shapes (:909-966) sets the prefill
    units by (bucket P, chunk 0 = dense U11c | later chunk = sparse U11b + U10 P256 / P1024 row split) and the decode units by dense (pos + 1 <=
    DENSE_MAX_VISIBLE) | sparse; state.plan_chunks (:71-80) cuts chunks of CHUNK and puts the last one in bucket_for(n). So: for p0 in (0, CHUNK,
    2 * CHUNK) and every P of BUCKETS one prompt of p0 + P tokens (its last chunk at p0 in bucket P; p0 = 2 * CHUNK is wholly past DENSE_MAX_VISIBLE,
    p0 = CHUNK is not: 2049 <= 2051), each with B1_WARM_TOKENS greedy tokens (decode dense for P < 2048 at p0 0, both for 2048, sparse after).
    MTP (U17) is not part of this engine (engine.py:20)."""
    out = []
    for p0 in (0, S.CHUNK, 2 * S.CHUNK):
        for P in S.BUCKETS:
            n = p0 + P
            out.append({"name": f"w{n}", "ids": [1000 + (i * 7919 + n) % 150000 for i in range(n)], "max_tokens": B1_WARM_TOKENS,
                        "chunks": [[c.p0, c.n, c.P] for c in S.plan_chunks(n)], "decode_positions": list(range(n, n + B1_WARM_TOKENS - 1))})
    return out


def b1_warmup(sb, a, en, rm, capacity_rows: int, log=lambda msg: None) -> dict:
    """Main thread, after the load. Runs b1_warmup_plan through B1Scheduler (one request at a time, greedy) and checks the programs: (unit, shape)
    completed = Runtime.kerns with ok > 0 (run_model.py:150 'compiled'); enumerated = engine.enumerate_shapes over the plan's prompt lengths and decode
    positions with Runtime.lev. A failed warm-up request (under --ensure: a compile cache miss) or an enumerated (unit, shape) not completed -> SetupError
    naming the (unit, shape) (registered during that request and never completed) and the cache dir. Without Runtime.kerns (dry FakeEngine) the requests
    run and are recorded; the program check needs the kerns. Returns the startup record 'warmup'."""
    plan = b1_warmup_plan(rm.S)
    rt = getattr(en, "rt", None)
    kerns = getattr(rt, "kerns", None)
    layers = getattr(getattr(en, "e", None), "layers", None) or list(range(rm.S.NUM_LAYERS))
    enumerated = rm.eng.enumerate_shapes(layers, [len(w["ids"]) for w in plan], [p for w in plan for p in w["decode_positions"]], getattr(rt, "lev", None) or {})

    def completed() -> set:
        return {k for k, v in kerns.items() if getattr(v, "ok", 0) > 0} if kerns is not None else set()

    sch, reqs, t0 = B1Scheduler(B1Engine(en, capacity_rows), timeout_s=1e9), [], time.perf_counter_ns()
    for i, w in enumerate(plan):
        before, keys = completed(), set(kerns or ())
        req = B1Request(f"warmup{i}", w["ids"], time.perf_counter_ns(), w["max_tokens"])
        sch.submit(req)
        sch.run()
        new = sorted(completed() - before)
        rec = {"name": w["name"], "prompt_len": len(w["ids"]), "chunks": w["chunks"], "decode_positions": [w["decode_positions"][0], w["decode_positions"][-1]],
               "n_tokens": len(req.tokens), "finish_reason": req.reason, "wall_s": round((time.perf_counter_ns() - req.t_start) / 1e9, 3),
               "prefill_s": round((req.parts or {}).get("prefill_ns", 0) / 1e9, 3), "new_shapes": [list(k) for k in new]}
        reqs.append(rec)
        log(f"warm-up {i + 1}/{len(plan)} {w['name']}: chunks {[c[2] for c in w['chunks']]}, {rec['n_tokens']} tokens, {rec['wall_s']} s, "
            f"{len(new)} new programs")
        if req.failure is not None or req.reason != "length":
            pending = sorted(k for k, v in (kerns or {}).items() if k not in keys and getattr(v, "ok", 0) == 0)
            raise sb.SetupError(f"b1 warm-up {w['name']} (prompt {len(w['ids'])}, chunks p0/n/P {w['chunks']}) ended {req.reason}: "
                                f"{(req.failure or {}).get('text', '')[:400]}; (unit, shape) registered in it and never completed: "
                                f"{', '.join(f'{u}:{s}' for u, s in pending) or 'none recorded'}"
                                + (f" -- the compile cache {a.cache_dir} lacks them under --ensure; fill it with handoff/serving/task114/run_fbxk_b1_fill.sh"
                                   if a.ensure else ""))
    done = completed()
    missing = sorted({(d["unit"], d["shape"]) for d in enumerated} - done) if kerns is not None else None
    out = {"plan": [{k: w[k] for k in ("name", "chunks", "max_tokens")} for w in plan], "requests": reqs, "wall_s": round((time.perf_counter_ns() - t0) / 1e9, 3),
           "enumerated": enumerated, "completed": None if kerns is None else [list(k) for k in sorted(done)], "missing": missing,
           "checked": kerns is not None, "ensure": bool(a.ensure)}
    if missing:
        raise sb.SetupError(f"b1 warm-up did not complete these enumerated (unit, shape): {', '.join(f'{u}:{s}' for u, s in missing)}")
    log(f"warm-up done: {len(plan)} requests, {out['wall_s']} s, programs {'checked: ' + str(len(enumerated)) + ' enumerated, all completed' if kerns is not None else 'not checked (no Runtime.kerns)'}")
    return out


def build_b1(sb, a, log=lambda msg: None, cert_verdict: str | None = None) -> B1Backend:
    """Main thread. serve_bench.execute's --engine b1 order (:1499-1566): run_model import from --code-root, read_levers, RealEngine(a, rm).load()
    (FakeEngine with --dry-schedule), b1_warmup (every prefill / decode program class; a failure stops the startup), then the codec and the context
    limit (cert_limit_b1 of cert_verdict against this engine). Raises sb.SetupError for setup problems (nothing served)."""
    _path_first(os.path.join(a.code_root, "engine"))
    rm = importlib.import_module("run_model")  # engine code of --code-root (imports engine.py; no torch / furiosa at import)
    sb.samp_mod = samp = importlib.import_module("sampling")  # Backend.make_picker
    levers = sb.read_levers(a.levers_env, rm.eng.LEVERS)
    if not a.dry_schedule:
        for fn in ("generation_config.json", os.path.join("tokenizer-compat", "tokenizer.json")):  # fail before the load, not after it
            if not os.path.isfile(os.path.join(a.snapshot, fn)):
                raise sb.SetupError(f"--snapshot {a.snapshot}: {fn} missing")
    en = (sb.FakeEngine if a.dry_schedule else sb.RealEngine)(a, rm)  # real: Runtime + Engine objects (nothing loaded yet)
    try:
        log(f"loading the B=1 engine (profile b1-98k{', dry' if a.dry_schedule else ''}) ...")
        t0 = time.perf_counter_ns()
        ld = en.load()
        load = {"seconds": (time.perf_counter_ns() - t0) / 1e9, "fusion": ld.get("fusion"), "compile_state": en.compile_state()}
        cap = rm.S.NB - 1  # KV rows: slot 0 reserved, slot of position p is p + 1 (state.py NB)
        warm = b1_warmup(sb, a, en, rm, cap, log)
        warm["compile_state"] = en.compile_state()
        codec = FakeCodec() if a.dry_schedule else HfCodec.from_snapshot(a.snapshot)
        if not a.dry_schedule and not samp.MIN_VALID <= codec.n_valid <= samp.LM_HEAD_ROWS:
            raise sb.SetupError(f"len(tokenizer) {codec.n_valid} outside [{samp.MIN_VALID}, {samp.LM_HEAD_ROWS}] (sampling.RowSampler n_valid)")
        eng_dir = os.path.realpath(os.path.join(a.code_root, "engine"))
        files = [getattr(m, "__file__", None) for m in (rm, rm.eng, rm.S, samp)]
        foreign = [str(f) for f in files if not f or os.path.dirname(os.path.realpath(f)) != eng_dir]
        cert = cert_limit_b1(cert_verdict, b1_observed(a.code_root, levers["file_sha256"], cap, foreign), rm.S.CERTIFIED_MAX_TOKENS)
        startup = {"profile": "b1-98k", "dry": bool(a.dry_schedule), "capacity_rows": cap,
                   "config": {k: getattr(a, k) for k in (*B1_FIELDS, "code_root", "cache_dir", "snapshot", "sdk_layout", "levers_env", "timeout_s")},
                   "levers": {"config": levers["config"], "file": levers["file"], "file_sha256": levers["file_sha256"]}, "load": load, "warmup": warm,
                   "cert": cert}
        log(f"context limit {cert['limit']} (prompt + max_tokens): {cert['reason']}")
        return B1Backend(sb, a, en, codec, cert["limit"], rm.ids_sha, startup, cap)
    except BaseException:
        en.close()
        raise


# ---------------------------------------------------------------------------------------------------- profile dyn-b4 (TASK-158; experimental, uncertified)
# serve_bench.parse gives the option names and SetupError only (the dynamic engine is not one of serve_bench's engines): the fields below describe
# dynamic/batch.py DynamicScheduler's fixed policy s2.Policy(k=1) = S2, k 1, eager reset, fragments, no split (s2_scheduler.py:38-43) on 4 rows, and
# --threads 1 = g3_dynamic._runtime's threads (check_dynamic.THREADS; a later --threads wins).
DYN = ("--engine", "batchA", "--schedule", "S2", "--slots", "4", "--k", "1", "--eager-reset", "--fragments", "on", "--threads", "1", "--ensure")
DYN_FIELDS = {"engine": "batchA", "schedule": "S2", "slots": 4, "k": 1, "eager_reset": True, "lite_staging": False, "device_reset": False,
              "fragments": "on", "ensure": True, "split": "off", "gen_poisson": None, "warm_ref": None}
# Release dyn-b4-exp-0.2 (package format fbxk-dyn-v2; serve: --lite-staging --device-reset): TASK-158 lever T158_L0L1 = DEC-094 L0 lite staging + L1 device U22
# reset, both always together (npu_scheduler(engine, lite_staging, device_reset), dynamic/npu_backend.py:264-268). 0.1 (fbxk-dyn-v1) is unchanged.
DYN_L1 = ("--lite-staging", "--device-reset")
DYN_FIELDS_L1 = DYN_FIELDS | {"lite_staging": True, "device_reset": True}
DYN_STAGING_SPLIT = "serving/qwen4_port/engine/staging_split.py"  # imported by batch_engine_a._sp only with lite staging (not in 0.1's table)
DYN_STATUS = "experimental, uncertified"
DYN_NOTICE = " [dyn-b4 experimental, uncertified; no public 32K / 98K certification applies]"  # cli startup line suffix (no colon: the port is parsed)
DYN_MODEL_NAME = "qwen4-35b-a3b-dyn-b4-experimental"  # cli --model-name default of this profile (/v1/models, /health and every response carry it)
DYN_ROWS, DYN_CONTEXT, DYN_POOL = 4, 98304, 131072  # dynamic/geometry.py:9-13 BATCH, CONTEXT, TOTAL (build_dyn refuses a tree with other values)
DYN_SHAPES = 57  # (unit, shape) the warm-up calls (handoff/serving/task158/PREREG_serve.json warmup.shape_count)
DYN_SHAPES_L1 = 60  # with the device reset: + the three U22D programs (PREREG_serve_l1.json warmup.shape_count = len(warmup.calls))
DYN_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}  # handoff/serving/task158/run_serve.sh:10-11
DYN_GLUE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "handoff", "serving", "task158")  # repository default of --dyn-glue
DYN_GLUE_FILES = ("g3_dynamic.py", "g3_golden.py", "warm_dynamic.py", "mixed_e2e.py")  # warm_dynamic.py:12-18 imports, g3_dynamic.py:18-21
# host modules dynamic/batch.py:8-13 and warm_dynamic.py:18 import from <work>/serving/qwen4_port/engine (state.py: dynamic/replay.py:17, the dry path)
DYN_ENGINE_FILES = ("batch_engine_a.py", "s2_scheduler.py", "sampling.py", "state.py", "warmup_a.py")
DYN_PLAN_FORMAT = "fbxk-dyn-warm-v1"


def _canon_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def ids_sha64(ids) -> str:
    """judge.py:109-111 ids_sha (= run_model.ids_sha): 8-byte little-endian signed per id."""
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def _dyn_work(glue: str) -> str:
    """g3_dynamic.py:15 WORK: the tree holding serving/qwen4_port = the glue directory itself (a revision bundle, a package) or the repository."""
    glue = os.path.abspath(glue)
    return glue if os.path.isdir(os.path.join(glue, "serving")) else os.path.dirname(os.path.dirname(os.path.dirname(glue)))


def dyn_source_files(glue: str, l1: bool = False) -> list:
    """[(name relative to the bundle root, path)] of what profile dyn-b4 imports besides the code root: the glue files, every non-test *.py of
    serving/qwen4_port/dynamic and the host engine modules (l1: + engine/staging_split.py, which lite staging imports). A package holds them under
    these names below its layout dyn_glue."""
    glue = os.path.abspath(glue)
    port = os.path.join(_dyn_work(glue), "serving", "qwen4_port")
    ddir = os.path.join(port, "dynamic")
    mods = sorted(f for f in os.listdir(ddir) if f.endswith(".py") and not f.startswith("test_")) if os.path.isdir(ddir) else []
    return ([(f, os.path.join(glue, f)) for f in DYN_GLUE_FILES] + [(f"serving/qwen4_port/dynamic/{f}", os.path.join(ddir, f)) for f in mods]
            + [(f"serving/qwen4_port/engine/{f}", os.path.join(port, "engine", f)) for f in DYN_ENGINE_FILES + (("staging_split.py",) if l1 else ())])


def dyn_table_sha256(table: dict) -> str:
    """One digest of a {name: sha256} table: sha256 of its sorted `<sha256>  <name>` lines (the line form of dynamic/geometry.py verify_root)."""
    return hashlib.sha256("".join(f"{table[n]}  {n}\n" for n in sorted(table)).encode()).hexdigest()


def dyn_source_table(glue: str, l1: bool = False) -> dict:
    """{name: sha256} of dyn_source_files (OSError when one is missing)."""
    return {n: _sha256(p) for n, p in dyn_source_files(glue, l1)}


def dyn_load(glue: str):
    """Import the TASK-158 modules as serve_dynamic.py does (:34-48): g3_dynamic first (it puts <work>/serving/qwen4_port/dynamic on sys.path and
    imports check_dynamic, geometry, plan -> batch -> batch_engine_a / s2_scheduler of <work>/serving/qwen4_port/engine), then warm_dynamic. No torch /
    furiosa import. ImportError when a module of those names was already loaded from another tree (one process serves one tree)."""
    glue = os.path.abspath(glue)
    port = os.path.join(_dyn_work(glue), "serving", "qwen4_port")
    lack = [p for _, p in dyn_source_files(glue) if not os.path.isfile(p)]
    if lack or not os.path.isfile(os.path.join(port, "dynamic", "batch.py")):
        raise FileNotFoundError(f"dynamic B4 files missing: {', '.join(lack[:4]) or os.path.join(port, 'dynamic', 'batch.py')}")
    _path_first(glue)
    g3, wd = importlib.import_module("g3_dynamic"), importlib.import_module("warm_dynamic")
    want = (dict.fromkeys(("g3_dynamic", "g3_golden", "warm_dynamic", "mixed_e2e"), glue)
            | dict.fromkeys(("check_dynamic", "geometry", "plan", "batch", "kv_pool", "npu_backend", "reference"), os.path.join(port, "dynamic"))
            | dict.fromkeys(("batch_engine_a", "s2_scheduler", "sampling", "warmup_a"), os.path.join(port, "engine")))
    mods = {m: sys.modules[m] for m in want}
    foreign = sorted(f"{m} from {x.__file__}" for m, x in mods.items() if os.path.dirname(os.path.realpath(x.__file__)) != os.path.realpath(want[m]))
    if foreign:
        raise ImportError(f"dynamic B4 modules loaded from another tree than {glue}: {', '.join(foreign)}")
    return types.SimpleNamespace(glue=glue, g3=g3, wd=wd, geometry=mods["geometry"], batch=mods["batch"], s2=mods["s2_scheduler"],
                                 sampling=mods["sampling"], warmup_a=mods["warmup_a"], plan=mods["plan"])


def dyn_plan_of(dm, eng, device_reset: bool = False) -> dict:
    """What warm_dynamic.warmup will do, from the code alone (no device): the host action order warmup_a.plan((BATCH,)) and the (unit, shape) calls
    g3_dynamic._shapes over its prompts (serve_dynamic.py _plan :687: staging prefill + B4 decode + migration; needs env T106_CS_SITES).
    device_reset (release 0.2, serve_dynamic.py _warm_calls :740-743): + plan.reset_calls (the U22D programs), sorted; the host actions are the same
    (warm_dynamic.py:6-7) and the document carries options {lite_staging, device_reset} (absent in 0.1's)."""
    w = dm.warmup_a
    order = json.loads(json.dumps(w.plan((dm.geometry.BATCH,))))  # tuples -> lists, as the JSON file holds them
    calls = list(dm.g3._shapes(eng, w.WARM_PROMPTS))
    if device_reset:
        calls = sorted(calls + [(c["unit"], c["shape"]) for c in dm.plan.reset_calls(eng)])
    shapes = [list(k) for k in calls]
    doc = {"format": DYN_PLAN_FORMAT, "profile": "dyn-b4", "status": DYN_STATUS, "prompts": list(w.WARM_PROMPTS), "sizes": [dm.geometry.BATCH],
           "order": order, "order_sha256": _canon_sha256(order), "shape_count": len(shapes), "shapes": shapes, "shapes_sha256": _canon_sha256(shapes)}
    return doc | {"options": {"lite_staging": True, "device_reset": True}} if device_reset else doc


def dyn_plan(glue: str, code_root: str, l1: bool = False) -> dict:
    """pack (CPU, no SDK): dyn_plan_of for the code that goes into the package. geometry.verify_root refuses a code root that is not the pinned
    code_c98w5 (ValueError); g3_golden._scoring loads its run_model / engine modules (sha-pinned run_model.py)."""
    dm = dyn_load(glue)
    root = dm.g3.verify_root(code_root)
    os.environ["T106_CS_SITES"] = dm.g3.CS_SITES  # serve_dynamic.py:812 (engine.cs_select reads it; no lever file is read in a pack process)
    return dyn_plan_of(dm, dm.g3._scoring(root).eng, l1)


def dyn_fill_ref(path: str) -> dict:
    """Warm-up evidence of the process that filled the compile cache, from its JSONL: serve_dynamic.py's serve.jsonl (line stage 'warmup', :739-740:
    record = warm_dynamic.warmup's, called, unfinished, exceptions, compile_failures) or the --record file of `fbxk serve --profile dyn-b4
    --warmup-only --no-ensure` (line kind 'startup', field warmup with the same keys). ValueError when the file has no such line."""
    h, w = hashlib.sha256(), None
    with open(path, "rb") as f:
        for raw in f:
            h.update(raw)
            if w is None and b'"warmup"' in raw:
                d = json.loads(raw)
                x = d if d.get("stage") == "warmup" else d.get("warmup") if d.get("kind") == "startup" else None
                w = x if isinstance(x, dict) and isinstance(x.get("record"), dict) else None
    if w is None:
        raise ValueError(f"{path}: no warm-up line (serve_dynamic.py stage 'warmup' or fbxk --record kind 'startup' with warmup.record)")
    rec, after = w["record"], w["record"].get("after") or {}
    order = [[c.get("op"), c.get("L"), c.get("row")] if c.get("op") in ("prefill", "admit") else [c.get("op"), c.get("rows")]
             if c.get("op") in ("step", "release") else [c.get("op")] for c in rec.get("calls") or []]
    return {"file": os.path.basename(path), "sha256": h.hexdigest(), "scope": rec.get("scope"), "classes_complete": rec.get("classes_complete"),
            "order": order, "called": [list(k) for k in w.get("called") or []], "unfinished": w.get("unfinished"), "exceptions": w.get("exceptions"),
            "compile_failures": w.get("compile_failures"), "op_order_sha256": after.get("op_order_sha256"), "op_order_len": after.get("op_order_len")}


def dyn_fill_problems(plan: dict, fill: dict) -> list:
    """Why a fill reference does not show a complete, clean fill of exactly this plan (empty = it does)."""
    bad = [r for r, b in (("not a dynamic NPU warm-up (scope)", fill["scope"] != "dynamic_b4"), ("chunk classes incomplete", fill["classes_complete"] is not True),
                          ("host action order differs from the plan", fill["order"] != plan["order"]),
                          ("(unit, shape) left unfinished", fill["unfinished"] != []), ("exceptions", fill["exceptions"] != 0),
                          ("compile failures", fill["compile_failures"] != []),
                          ("no SDK op order (after.op_order_sha256 / op_order_len)", not _hex64(fill["op_order_sha256"]) or type(fill["op_order_len"]) is not int)) if b]
    if fill["called"] != plan["shapes"]:
        have, want = {tuple(k) for k in fill["called"]}, {tuple(k) for k in plan["shapes"]}
        bad.append(f"completed (unit, shape) differ from the {len(want)} planned: missing {sorted(want - have)[:4]}, extra {sorted(have - want)[:4]}")
    return bad


def dyn_plan_diff(doc: dict, plan: dict):
    """First field in which a warm-up plan file differs from the plan of the running code, None when equal."""
    if doc.get("format") != DYN_PLAN_FORMAT:
        return f"format {doc.get('format')!r} is not {DYN_PLAN_FORMAT!r}"
    for k in ("prompts", "sizes", "order", "order_sha256", "shape_count", "shapes", "shapes_sha256", "options"):
        if doc.get(k) != plan.get(k):
            if k == "shapes" and isinstance(doc.get(k), list):
                have, want = {tuple(x) for x in doc[k]}, {tuple(x) for x in plan[k]}
                return f"shapes: only in the file {sorted(have - want)[:4]}, only in the running code {sorted(want - have)[:4]}"
            return f"{k}: {str(doc.get(k))[:80]} != {str(plan[k])[:80]}"
    return None


def dyn_warmup(sb, a, dm, rt, batch, plan: dict, fill: dict | None, log=lambda msg: None) -> dict:
    """Main thread, right after the load (nothing else ran on the device). warm_dynamic.warmup(batch), then the checks; any failure -> SetupError
    (port never opened) naming the first planned (unit, shape) not completed. Real counts only: completed = Runtime.kerns with ok > 0, unfinished =
    called and never completed (engine.py:423-424, :577, :598; under --ensure a compile cache miss raises inside that call), files in --cache-dir
    before / after (run_unit.count_files; a file added under --ensure = a compile), failure-dir entries, Runtime.exceptions, phase errors and
    static_collectives_match False over every phase so far. fill (a plan file's 'fill'): the SDK op order after the warm-up must equal the fill
    process's (warmup_a.snapshot op_order_sha256 / op_order_len; FAIL-069). The warm-up's phase records are dropped afterwards (as run_warmup)."""
    planned = [tuple(k) for k in plan["shapes"]]

    def state() -> dict:
        return {"cache_files": rt.ru.count_files(a.cache_dir), "new_failure_entries": len(rt.new_failure_entries()), "engine_exceptions": rt.exceptions}

    cs0, t0, rec, err = state(), time.perf_counter_ns(), None, None
    try:
        rec = dm.wd.warmup(batch)
    except Exception as ex:  # noqa: BLE001 - reported below with the (unit, shape) it stopped in
        err = f"{type(ex).__name__}: {str(ex)[:400]}"
    cs1, wall = state(), round((time.perf_counter_ns() - t0) / 1e9, 3)
    done = sorted(k for k, v in rt.kerns.items() if v.ok)
    unfinished = sorted(k for k, v in rt.kerns.items() if v.calls and not v.ok)
    ok, want = set(done), set(planned)
    missing, extra = [k for k in planned if k not in ok], [k for k in done if k not in want]
    added = cs1["cache_files"] - cs0["cache_files"]
    ph_err = [p["error"] for p in rt.phases if "error" in p]
    coll = sum(p.get("static_collectives_match") is False for p in rt.phases)
    after = (rec or {}).get("after") or {}
    order = {"sha256": after.get("op_order_sha256"), "len": after.get("op_order_len"), "fill_sha256": fill and fill.get("op_order_sha256"),
             "fill_len": fill and fill.get("op_order_len"), "equal": None}
    if fill:
        order["equal"] = (order["sha256"], order["len"]) == (order["fill_sha256"], order["fill_len"]) and _hex64(order["sha256"])
    out = {"record": rec, "error": err, "planned": len(planned), "called": [list(k) for k in done], "missing": [list(k) for k in missing],
           "extra": [list(k) for k in extra], "unfinished": [list(k) for k in unfinished], "exceptions": rt.exceptions,
           "compile_failures": rt.new_failure_entries(), "compile_state_before": cs0, "compile_state": cs1, "cache_files_added": added,
           "ensure": bool(a.ensure), "op_order": order, "phase_errors": ph_err, "collective_mismatch": coll, "wall_s": wall}
    name = lambda ks: ", ".join(f"{u}:{s}" for u, s in ks[:4]) + (" ..." if len(ks) > 4 else "")  # noqa: E731
    bad = [r for r, b in (
        (f"warm_dynamic.warmup stopped: {err}", err is not None),
        (f"planned (unit, shape) not completed, first {name(missing[:1])} ({len(missing)} of {len(planned)} missing)", bool(missing)),
        (f"called and never completed: {name(unfinished)}", bool(unfinished)),
        (f"(unit, shape) outside the plan completed: {name(extra)}", bool(extra)),
        (f"{added} files added to the compile cache under --ensure (compile misses)", bool(a.ensure and added)),
        (f"compile failure entries: {out['compile_failures'][:4]}", bool(out["compile_failures"])),
        (f"{rt.exceptions} engine exceptions", bool(rt.exceptions)), (f"phase errors: {ph_err[:2]}", bool(ph_err)),
        (f"{coll} phases with static_collectives_match False", bool(coll)),
        ("chunk classes incomplete", rec is not None and rec.get("classes_complete") is not True),
        (f"SDK op order {str(order['sha256'])[:12]} len {order['len']} differs from the fill process's {str(order['fill_sha256'])[:12]} len "
         f"{order['fill_len']} (the compile cache keys would not match, FAIL-069)", rec is not None and order["equal"] is False)) if b]
    if bad:
        raise sb.SetupError(f"dyn-b4 warm-up check failed (port not opened): {'; '.join(bad)} -- compile cache {a.cache_dir}"
                            + (": --ensure, a missing program is not compiled; fill it with `fbxk serve --profile dyn-b4 --warmup-only --no-ensure`"
                               if a.ensure else ""))
    del rt.phases[:]
    log(f"warm-up done: {len(done)}/{len(planned)} planned (unit, shape) completed, compile misses {added if a.ensure else 'not judged'} (cache files "
        f"{cs0['cache_files']} -> {cs1['cache_files']}, {'--ensure' if a.ensure else '--no-ensure: compiled into the cache'}), failure entries "
        f"{cs1['new_failure_entries']}, "
        f"op order {str(order['sha256'])[:12]} len {order['len']} ({'equal to the fill process' if fill else 'no fill reference'}), {wall} s")
    return out


def dyn_replay_batch(dm):
    """--dry-schedule device: dynamic/batch.py DynamicBatch + the full-size KVPool over dynamic/replay.py AttentionReplay (projected attention of one
    layer on the CPU; needs torch). A request's projected tensors are made when its reservation is bound (random, seeded by the prompt length; the
    recipe of dynamic/test_replay.py projected) and dropped at release. The output of a step is 32 attention channels, not vocabulary logits."""
    import torch  # noqa: PLC0415 - dry path only

    replay = importlib.import_module("replay")
    geo = dm.geometry

    def trace(length: int, n: int):
        gen = torch.Generator().manual_seed(length)
        total = length + n - 1

        def sample(*sizes):
            return torch.randn(*sizes, generator=gen, dtype=torch.bfloat16)

        return replay.LayerTrace(sample(total, 2, 2, 8), sample(total // 4, 16), sample(n, 4, 8), sample(n, 4, 16))

    class DryReplay(replay.AttentionReplay):
        def __init__(self, pool):
            super().__init__(pool, {None: trace(1, 1)})  # the parent reads one trace for the tensor shapes
            self.traces, self._owner = {}, {}

        def bind(self, req, lease):
            self.traces[req.req_id] = trace(len(req.ids), req.max_tokens)
            self._owner[lease] = req.req_id
            super().bind(req, lease)

        def release(self, lease):
            super().release(lease)
            self.traces.pop(self._owner.pop(lease, None), None)

    pool = sys.modules["kv_pool"].KVPool(geo.TOTAL, geo.BATCH, geo.CONTEXT)
    return dm.batch.DynamicBatch(DryReplay(pool), pool)


_DYN_SCHEDULERS: dict = {}


def _dyn_scheduler(base):
    """dynamic_api.py:23-31 _Scheduler over dynamic/batch.py DynamicScheduler: the host inbox is also drained before every piece / step (_expire), so
    a cancel or a submit is seen during a lone long prefill, which has no on_token / on_done between its chunks."""
    if base not in _DYN_SCHEDULERS:
        class DynScheduler(base):
            def __init__(self, *args, drain, **kw):
                super().__init__(*args, **kw)
                self.drain = drain

            def _expire(self):
                self.drain()
                super()._expire()

        _DYN_SCHEDULERS[base] = DynScheduler
    return _DYN_SCHEDULERS[base]


class DynBackend:
    """Backend of profile dyn-b4 = dynamic_api.py _Backend (:57-117) on fbxk's own surface (Backend above): bea = the DynamicBatch, S2 = the
    s2_scheduler module dynamic/batch.py imported, policy s2.Policy(k=1), limit = the pool's physical max_context (98,304; not a certified length).
    rt None = the dry replay (FakeCodec, tokens = the attention peak channel index)."""
    notice = DYN_NOTICE

    def __init__(self, a, dm, batch, rt, codec, startup: dict, closer, warm: dict | None = None):
        pool = batch.pool
        if (batch.backend.pool is not pool or (pool.slots, pool.max_context, pool.total_tokens) != (DYN_ROWS, DYN_CONTEXT, DYN_POOL) or batch.busy()
                or batch.staging is not None or pool.free_tokens != pool.total_tokens):
            raise ValueError("dyn-b4 needs one idle staging stream and its empty B4 pool (4 rows, 98,304 per request, 131,072 tokens)")
        self.a, self.dm, self.bea, self.rt, self.codec, self.startup, self._closer, self.warm = a, dm, batch, rt, codec, startup, closer, warm
        self.S2, self.policy, self.timeout_s, self.limit, self.ids_sha, self.dry = dm.s2, dm.s2.Policy(k=1), a.timeout_s, pool.max_context, ids_sha64, rt is None
        self.drain = lambda: None  # DynHost puts EngineHost._drain here before the scheduler is built
        self._calls = {} if rt is None else {k: v.calls for k, v in rt.kerns.items()}
        self._warmed = set() if rt is None else {k for k, v in rt.kerns.items() if v.ok}

    def Scheduler(self, bea, policy, **kw):  # noqa: N802 - EngineHost.setup calls backend.Scheduler(bea, policy, on_token=, on_done=, timeout_s=)
        if self.dry:
            kw["picker"] = lambda out: int(out.argmax())  # dynamic_api._Channels.pick: no vocabulary logits in the replay
        return _dyn_scheduler(self.dm.batch.DynamicScheduler)(bea, policy, drain=lambda: self.drain(), **kw)

    def make_picker(self, temperature: float, top_p: float, seed: int):
        """dynamic_api._Backend.make_picker: None = the scheduler's greedy pick; else sampling.RowSampler(params).pick. Dry: always greedy."""
        samp = self.dm.sampling
        sp = samp.SamplingParams(float(temperature), float(top_p), int(seed), self.codec.n_valid)
        if sp.is_greedy or self.dry:
            return None
        return samp.RowSampler(sp).pick

    def compile_state(self) -> dict:
        rt = self.rt
        if rt is None:
            return {"cache_files": None, "new_failure_entries": 0, "engine_exceptions": 0}
        return {"cache_files": rt.ru.count_files(self.a.cache_dir), "new_failure_entries": len(rt.new_failure_entries()), "engine_exceptions": rt.exceptions}

    def tick(self) -> dict:
        """After every finished request (engine thread): the Runtime phase records since the last call, then dropped (serve_bench.py take_phases)."""
        if self.rt is None:
            return {}
        ph = self.rt.phases
        out = {"phase_errors": [p["error"] for p in ph if "error" in p], "collective_mismatch": sum(p.get("static_collectives_match") is False for p in ph)}
        del ph[:]
        return out

    def end_info(self) -> dict:
        """At shutdown: the pool, the compile state and what ran after the warm-up that the warm-up had not completed (serve_dynamic.py
        _device_evidence new_shapes :709-711; warm_dynamic.verify: new traces / programs since the warm-up)."""
        out = {"free_tokens": self.bea.pool.free_tokens, "busy_rows": self.bea.busy(), "compile_state": self.compile_state()}
        if self.rt is not None:
            out["new_shapes_after_warmup"] = sorted(f"{u}:{s}" for (u, s), k in self.rt.kerns.items()
                                                    if (u, s) not in self._warmed and (k.ok or k.calls > self._calls.get((u, s), 0)))
            rec = self.warm["record"]
            out["warm_verify"] = self.dm.wd.verify(self.bea, rec, rec)
        return out

    def close(self) -> None:
        """Rows left reserved after a scheduler death are released (dynamic_api._Backend.close), then the engine and the Runtime are closed."""
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(self._closer)
            for row in range(self.bea.slots):
                if self.bea.pool.lease(row) is not None:
                    cleanup.callback(self.bea.release, row)


class DynHost(EngineHost):
    """EngineHost of profile dyn-b4 (dynamic_api.py ValidationHost :120-133): the backend's scheduler drains this host's inbox, and an oversize
    request is refused with the engine's physical bound, not with EngineHost's 'certified length' text."""

    def __init__(self, build, **options):
        def bound():
            b = build()
            b.drain = self._drain
            return b

        super().__init__(bound, **options)

    def submit(self, ids, max_tokens: int | None = None, stop=(), picker=None, t_arr: int | None = None):
        ids = list(ids)
        try:
            return super().submit(ids, max_tokens, stop, picker, t_arr)
        except OverLimit as ex:
            if "certified length" not in str(ex):
                raise
            raise OverLimit(f"prompt {len(ids)} tokens + max_tokens {'(default)' if max_tokens is None else max_tokens} exceed the physical context "
                            f"{self.backend.limit} of the dyn-b4 engine ({DYN_STATUS}; nothing is truncated)") from None


HOSTS = {"dyn-b4": DynHost}  # cli serve: EngineHost subclass of a profile (default EngineHost)


def _opt_given(argv, opt: str) -> bool:
    return any(x == opt or x.startswith(opt + "=") for x in argv)


def engine_args_dyn(sb, argv, ensure: bool = True):
    """serve_bench.parse over DYN + the engine options of `fbxk serve --profile dyn-b4` (raises sb.SetupError), after taking the two options of this
    profile out: --dyn-glue DIR (the directory of g3_dynamic.py / warm_dynamic.py with serving/qwen4_port below it or three levels above it; default
    the repository's handoff/serving/task158) and --warm-plan FILE (a package's ref/dyn_warm_plan.json: must equal the plan of the running code).
    The NPU engine needs --levers-env (on14) and its own --cache-dir (serve_bench's default is another engine's cache). ensure=False (cli
    --no-ensure with --warmup-only): the warm-up may compile into --cache-dir (the fill)."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--dyn-glue", default=DYN_GLUE)
    ap.add_argument("--warm-plan", default=None)
    d, rest = ap.parse_known_args(list(argv))
    a = sb.parse([*(DYN if ensure else DYN[:-1]), *rest])
    want = DYN_FIELDS_L1 if a.lite_staging or a.device_reset else DYN_FIELDS  # release 0.2 = both options together; one of them alone is refused
    bad = {k: getattr(a, k) for k, v in (want | {"ensure": ensure}).items() if getattr(a, k) != v}
    if bad or _opt_given(rest, "--batch-engine-a") or a.requests:
        raise sb.SetupError(f"--profile dyn-b4 runs the dynamic B4 engine only ({' '.join(DYN)} [{' '.join(DYN_L1)}]; no --batch-engine-a / --requests); got {bad}")
    if not a.dry_schedule and not (a.levers_env and _opt_given(rest, "--cache-dir")):
        raise sb.SetupError("the NPU engine of --profile dyn-b4 needs --levers-env (on14.env) and --cache-dir (the compile cache its warm-up filled)")
    a.dyn_glue, a.warm_plan = os.path.abspath(d.dyn_glue), d.warm_plan
    return a


def build_dyn(sb, a, log=lambda msg: None, cert_verdict: str | None = None) -> DynBackend:
    """Main thread. serve_dynamic.py _run's order (:728-748) with g3_dynamic._runtime's Runtime options (:180-190) and g3_dynamic._model (:194-206)
    on the given --code-root / --cache-dir / --sdk-layout / --snapshot: dyn_load, geometry.verify_root + g3_golden._scoring (the pinned 98K code
    root), the lever file (on14), Runtime, Engine.load, npu_scheduler(engine).e, dyn_warmup, then the tokenizer (after the warm-up, as there).
    Raises sb.SetupError for setup problems and failed warm-up checks (nothing served)."""
    if cert_verdict:
        raise sb.SetupError(f"--profile dyn-b4 is {DYN_STATUS}: it takes no --cert-verdict (the public 32K / 98K certifications are not inherited)")
    try:
        dm = dyn_load(a.dyn_glue)
        source = dyn_source_table(a.dyn_glue, a.lite_staging)
    except (OSError, ImportError, ValueError) as ex:
        raise sb.SetupError(f"--dyn-glue {a.dyn_glue}: {type(ex).__name__}: {ex}") from ex
    geo = dm.geometry
    if (geo.BATCH, geo.CONTEXT, geo.TOTAL) != (DYN_ROWS, DYN_CONTEXT, DYN_POOL):
        raise sb.SetupError(f"--dyn-glue {a.dyn_glue}: geometry {(geo.BATCH, geo.CONTEXT, geo.TOTAL)} != {(DYN_ROWS, DYN_CONTEXT, DYN_POOL)}")
    s2_sha = scheduler.check_sha(dm.s2.__file__, sb.SetupError)  # DynamicScheduler checks it again when EngineHost builds the scheduler
    src_sha = dyn_table_sha256(source)
    doc = None
    if a.warm_plan:
        try:
            with open(a.warm_plan, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as ex:
            raise sb.SetupError(f"--warm-plan {a.warm_plan}: {type(ex).__name__}: {ex}") from ex
        want = doc.get("source", {}).get("sha256") if isinstance(doc, dict) else None
        if want != src_sha:
            raise sb.SetupError(f"--warm-plan {a.warm_plan}: written for dynamic sources {str(want)[:12]}, --dyn-glue {a.dyn_glue} holds {src_sha[:12]}")
    startup = {"profile": "dyn-b4", "status": DYN_STATUS, "certified": False, "dry": bool(a.dry_schedule), "rows": DYN_ROWS,
               "physical_context": DYN_CONTEXT, "kv_pool_tokens": DYN_POOL, "policy": dm.s2.Policy(k=1)._asdict(),
               "config": {k: getattr(a, k) for k in (*DYN_FIELDS, "code_root", "cache_dir", "snapshot", "sdk_layout", "levers_env", "timeout_s", "threads",
                                                     "device", "dyn_glue", "warm_plan")},
               "s2_scheduler": {"file": os.path.abspath(dm.s2.__file__), "sha256": s2_sha}, "dynamic_source": {"files": len(source), "sha256": src_sha}}
    limit_line = (f"context limit {DYN_CONTEXT} (prompt + max_tokens): physical KV bound per request of the dynamic B4 engine ({DYN_ROWS} rows, one "
                  f"{DYN_POOL}-token pool reserved per request); {DYN_STATUS.upper()}: no certification, the public 32K / 98K certifications do not apply")
    if a.dry_schedule:
        try:
            batch = dyn_replay_batch(dm)
        except ImportError as ex:
            raise sb.SetupError(f"--dry-schedule of --profile dyn-b4 needs torch (dynamic/replay.py on the CPU): {ex}") from ex
        log(f"loading the dynamic B4 engine (profile dyn-b4, {DYN_STATUS}, dry: projected attention replay) ...")
        rec = dm.wd.warmup(batch)
        if rec["classes_complete"] is not True:
            raise sb.SetupError(f"dyn-b4 dry warm-up: chunk classes incomplete {rec['chunk_classes']}")
        startup |= {"levers": None, "load": None, "warmup": {"record": rec, "checked": False, "ensure": bool(a.ensure)}}
        log(f"warm-up done: prompts {rec['prompts']} on the replay, programs not checked (no Runtime)")
        log(limit_line)
        return DynBackend(a, dm, batch, None, FakeCodec(), startup, lambda: None)
    try:
        root = dm.g3.verify_root(a.code_root)
        rm = dm.g3._scoring(root)
    except (OSError, ValueError, ImportError) as ex:
        raise sb.SetupError(f"--code-root {a.code_root}: {type(ex).__name__}: {ex}") from ex
    eng, samp = rm.eng, dm.sampling
    levers = sb.read_levers(a.levers_env, eng.LEVERS)  # sets the T105_* / T106_* environment the Runtime reads (g3_dynamic.py:262, serve_dynamic.py:812)
    if levers["config"] != "on14" or levers["T106_CS_SITES"] != dm.g3.CS_SITES:
        raise sb.SetupError(f"--profile dyn-b4 runs on the on14 lever set with T106_CS_SITES={dm.g3.CS_SITES} only, got {levers['config']} / "
                            f"{levers['T106_CS_SITES']!r}")
    for fn in ("generation_config.json", os.path.join("tokenizer-compat", "tokenizer.json")):  # fail before the load, not after it
        if not os.path.isfile(os.path.join(a.snapshot, fn)):
            raise sb.SetupError(f"--snapshot {a.snapshot}: {fn} missing")
    shapes = DYN_SHAPES_L1 if a.device_reset else DYN_SHAPES
    plan = dyn_plan_of(dm, eng, a.device_reset)
    diff = dyn_plan_diff(doc, plan) if doc is not None else None
    if diff or plan["shape_count"] != shapes:
        raise sb.SetupError(f"warm-up plan of the running code ({plan['shape_count']} (unit, shape)) is not the expected one: "
                            f"{'--warm-plan ' + a.warm_plan + ': ' + diff if diff else f'{shapes} planned (fbxk/backends.py DYN_SHAPES / DYN_SHAPES_L1)'}")
    log(f"loading the dynamic B4 engine (profile dyn-b4, {DYN_STATUS}; rows {DYN_ROWS}, pool {DYN_POOL} tokens) ...")
    t0 = time.perf_counter_ns()
    rt = eng.Runtime(False, code_root=str(root), device=a.device, cache_dir=a.cache_dir, ensure=a.ensure, failure_dir=a.failure_dir, threads=a.threads,
                     log_path=None)
    stack = contextlib.ExitStack()
    stack.callback(rt.close)
    try:
        layers = list(range(eng.S.NUM_LAYERS))
        engine = eng.Engine(rt, layers, a.sdk_layout, a.snapshot)
        stack.callback(engine.close)
        engine.load()
        if set(engine.w) != set(layers):
            raise sb.SetupError("incomplete decoder layer load")
        batch = importlib.import_module("npu_backend").npu_scheduler(engine, lite_staging=a.lite_staging, device_reset=a.device_reset).e
        load = {"seconds": (time.perf_counter_ns() - t0) / 1e9, "fusion": str(rt.fusion), "layers": len(engine.w), "pool_bytes": batch.pool_bytes(),
                "rss_gib": rt.rss_gib()}
        warm = dyn_warmup(sb, a, dm, rt, batch, plan, (doc or {}).get("fill"), log)
        codec = HfCodec.from_snapshot(a.snapshot)
        if not samp.MIN_VALID <= codec.n_valid <= samp.LM_HEAD_ROWS:
            raise sb.SetupError(f"len(tokenizer) {codec.n_valid} outside [{samp.MIN_VALID}, {samp.LM_HEAD_ROWS}] (sampling.RowSampler n_valid)")
        startup |= {"levers": {"config": levers["config"], "file": levers["file"], "file_sha256": levers["file_sha256"]}, "load": load, "warmup": warm,
                    "plan": {k: plan[k] for k in ("prompts", "order_sha256", "shape_count", "shapes_sha256")}}
        log(limit_line)
        return DynBackend(a, dm, batch, rt, codec, startup, stack.close, warm)
    except BaseException:
        stack.close()
        raise


# cli serve --profile: (engine options, engine build)
PROFILES = {"t109r": (engine_args, build), "b1-98k": (engine_args_b1, build_b1), "dyn-b4": (engine_args_dyn, build_dyn)}
