# Run (server, submitted by the conductor; one unit and one shape per job, KN-022):
#   /root/ksh/tools/job run -n t103_p3_U2_decode --npu npu4,npu5 --rss-cap 24G --task TASK-103 -- bash /root/ksh/handoff/serving/task103/run_p3_unit.sh --unit U2 --shape decode --module hc --layer 0 --golden --input-set S0 --record-json '{"type":"numeric","gold":{"kind":"layer","layer":0,"input":"S0","key":"hc_out"},"tol":{"table":"p3_op","block":"rmsnorm_linear_bf16_small_ops","layer_type":"linear_attention","tensor":"hc_out"}}'
"""TASK-103 P3 isolated unit runner: ONE unit, ONE shape, in ONE process, on 2 RNGD chips (design P1_DESIGN_DRAFT.md v2.1 section 3 cache rules, KN-022).

Contract: serving/qwen4_port/kernels/spec.py only. `--module hc` loads `<code-root>/kernels/hc.py` (code-root default: the directory above this file) BY FILE PATH
(importlib.util.spec_from_file_location, module name `t103_kernel_hc`; kernels/spec.py is loaded the same way as the top-level module `spec` that the kernel modules
import), so no `kernels` package name is involved and a foreign `kernels`/`spec` package on sys.path cannot shadow them. This file never reads kernel code.
It takes `UNITS[--unit]` (a UnitSpec) and the Shape named `--shape`.

Order (each stage is appended to <out-dir>/run_log.jsonl and npu_meta.json is rewritten atomically right away):
  1. FURIOSA_TORCH_PROFILE must already be `warn` in the environment, before furiosa/torch is imported (KN-013; run_p3_unit.sh sets it) else rc 2.
  2. pinned sha check of the tolerance file (and of the golden manifest with --golden); env freeze sha; furiosa-smi version text.
  3. furiosa.torch.set_multi_chip(2) once, before any allocation/compile (torch/_C/device/__init__.pyi:185-201).
  4. cache_context(root_dir=/root/ksh/cache/t103/fc/iso/<unit>__<shape>/ (or .../shared/ with --cache shared), ensure=--ensure,
     failure_link_dir=/root/ksh/handoff/serving/task103/out/compile_failures/<unit>/) (torch/config/_cache.py:31-61).
  5. inputs = spec.make_inputs(shape, layer_state, golden) (host tensors). With --layer, layer_state = {out_key: SDK global array} from
     sdk_layout (chip files concatenated along the manifest shard_axis, replicated tensors taken from chip 0, per-tensor sha256 checked against
     layout_manifest.json). With --golden, golden = tensors of golden_v1 <kind>/<input> (+ `embed_out`, + `prev_hc_out` for layer >= 1).
  6. every tensor input is placed on furiosa:0 in the layout the built kernel asks for: Dfg.input_dram_shapes of the TCL kernel
     (torch/_module/kernel.py TclFunction.module(...).dfg), a chip-sharded input is allocated with furiosa.torch.empty(FlatDramShape) and filled
     with copy_() exactly like furiosa/tcl/examples/tensor_parallel_mlp.py:213-250; broadcast inputs use .to(device).
  7. cold call (= first call after compile; includes compile+load), copy to CPU; hot call with the same host inputs (fresh device copies), copy to CPU.
  8. cold.pt / hot.pt (torch.save of {out0, out1, ..., mut__<name> for MutTensor inputs}), runner-side CPU check against spec.reference(shape, inputs)
     (HF call; --no-reference to skip) with rel_l2/rel_max from the tol_keys thresholds. The final verdict is judge.py's, not this check.

Counters (all real, none fixed to 0): calls_attempted / calls_ok, compile_fail = new entries in failure_link_dir + exceptions in a call, cold/hot wall seconds,
RSS peak VmHWM from /proc/self/status after every stage. The collective count is NOT an execution count: it is the static design value
UnitSpec.collectives_by_shape[--shape] if the unit has an entry for that shape, else UnitSpec.collectives_per_call (the record's `per_call_source` says which),
times calls_ok, and is marked execution_count_verified=false (design 5.3 "실행 계수 미확인"). For TCL kernels the number of
collective call sites in the built kernel text (kernel.dsl: all_reduce/all_gather/reduce_scatter/all_to_all/chip_shuffle) is recorded next to it as
dsl_sites_per_call, and a mismatch with the spec is written to warnings.

Output (judge format "qwen4_npu_result_v1", judge/judge.py docstring lines 17-51; judge.py exists, format compared against it on 2026-12-08):
  <out-dir>/npu_meta.json  {"format","gate":"p3","env_freeze_sha256","records":[1 record],"run_status","run":{...}}
  record: id, type, cold_file, hot_file, tensors, compile_fail, collective, input_source ("golden" only with --golden, else "synthetic" -> the judge fails it
          by design), key ("out0"), + whatever --record-json supplies (type, gold, tol, injected_*, design_key ...), + spec_tol_keys/values.
  `--record-json` (inline JSON or a file path) is merged over the record: the unit/gold/tol mapping is a judge input the UnitSpec does not carry.
  Without gold/tol the record is written with type "numeric" and no gold: judge.py then FAILs the item (it never passes silently).
  The collective `design_key` defaults to "<unit>_<shape>_calls<calls_ok>": pass --collective-design '{"<key>": <per-call value of that shape * calls_ok>}' to judge.py
  (the record's `collective.per_call` is that per-call value; a unit with 0 collectives is written as applicable=false and needs no design value).
Runner CPU check (reference only, the final verdict is judge.py's): the rel_l2 threshold comes from the UnitSpec.tol_keys of ONE layer type (--layer-type, or derived from
  a numeric --layer: idx 1 -> linear_attention_ple, (idx+1)%4==0 -> indexed_attention, else linear_attention); keys of the other layer types are ignored. If the
  layer type is unknown (e.g. --layer shared) or the remaining keys give different thresholds, no threshold is used: check.pass is null and a warning is written.
Exit code: 0 ran and runner checks passed, 1 run/exception/check failure (npu_meta.json written, run_status FAILED), 2 setup or input error (nothing run).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import time
import traceback

TASK_DIR = "/root/ksh/handoff/serving/task103"
TOL_SHA256_EXPECTED = "6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931"
FORMAT = "qwen4_npu_result_v1"
LAST_LAYER = 39  # the mixer (U15) reads the stream after this layer
LAYER_TYPES = ("indexed_attention", "linear_attention", "linear_attention_ple")  # keys of tol["p4_layer"]
NUM_CHIPS = 2
COLLECTIVE_RE = re.compile(r"\b(all_reduce|all_gather|reduce_scatter|all_to_all|chip_shuffle)\s*\(")
HASH_LIMIT_BYTES = 1 << 30
GIB = float(1 << 30)


class SetupError(Exception):
    """rc 2: nothing was run."""


# ---------------------------------------------------------------------------------------------- small helpers
def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def vm_hwm_gib() -> float:
    """Peak resident set of this process (VmHWM, /proc/self/status)."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / (1 << 20)
    raise RuntimeError("VmHWM not found in /proc/self/status")


def lineno() -> int:
    return inspect.currentframe().f_back.f_lineno


def contiguous_strides(sizes) -> list[int]:
    strides = [1] * len(sizes)
    for axis in range(len(sizes) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * sizes[axis + 1]
    return strides


def write_json_atomic(path: str, doc: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
        f.write("\n")
    os.replace(tmp, path)


def tensor_sha256(t) -> str:
    import torch

    flat = t.detach().contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy()).hexdigest()


def count_files(root: str) -> int:
    return sum(len(fs) for _, _, fs in os.walk(root)) if os.path.isdir(root) else 0


def dir_names(root: str) -> set[str]:
    return set(os.listdir(root)) if os.path.isdir(root) else set()


# ---------------------------------------------------------------------------------------------- environment facts
def read_freeze_sha(path: str) -> str:
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as e:
        raise SetupError(f"cannot read env freeze sha file {path}: {e}")
    m = re.search(r"\b[0-9a-f]{64}\b", text)
    if not m:
        raise SetupError(f"no 64-hex sha in {path}")
    return m.group(0)


def smi_versions() -> dict:
    """Raw `furiosa-smi` text; which subcommand prints the firmware/driver version is [unconfirmed], so both are captured and the matching lines extracted."""
    out = {}
    for name, cmd in (("info", ["furiosa-smi", "info"]), ("version", ["furiosa-smi", "--version"])):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            txt = (p.stdout or "") + (p.stderr or "")
            out[name] = {"cmd": cmd, "rc": p.returncode, "text": txt[:4000],
                         "version_lines": [ln.strip() for ln in txt.splitlines() if re.search(r"(?i)firmware|driver|version|pert", ln)][:20]}
        except (OSError, subprocess.TimeoutExpired) as e:
            out[name] = {"cmd": cmd, "error": f"{type(e).__name__}: {e}"}
    return out


def package_versions() -> dict:
    from importlib import metadata

    v = {}
    for pkg in ("furiosa-torch", "furiosa-tcl", "furiosa-kernels", "torch", "transformers"):
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v[pkg] = None
    return v


# ---------------------------------------------------------------------------------------------- tolerance file, golden, layer state
def load_tol(path: str, expected_sha: str) -> tuple[dict, str]:
    try:
        sha = sha256_file(path)
    except OSError as e:
        raise SetupError(f"cannot read tol file {path}: {e}")
    if sha != expected_sha:
        raise SetupError(f"tol file sha256 {sha} != pinned {expected_sha} ({path})")
    with open(path, encoding="utf-8") as f:
        return json.load(f), sha


def layer_type_of(layer) -> str | None:
    """Layer type of a numeric layer index (rule of config layer_types, P0_HF_READ.md section 1, same as sim_hc.layer_type_of): idx 1 is the PLE layer,
    full (indexed) attention iff (idx+1) % 4 == 0, else linear attention. None for `shared`/`MTP0`/None."""
    if layer is None or not str(layer).isdigit():
        return None
    idx = int(layer)
    if idx == 1:
        return "linear_attention_ple"
    return "indexed_attention" if (idx + 1) % 4 == 0 else "linear_attention"


def resolve_tol_keys(tol: dict, tol_keys, layer_type: str | None) -> tuple[dict, dict, list[str]]:
    """Walk the tol_keys tuples of ONE layer type through the tol file. A tuple that names a layer type other than `layer_type` is skipped (and so is every
    layer-typed tuple when `layer_type` is None). Returns ({rel_l2 / rel_max threshold}, {path: value, error or skip reason}, warnings). A kind (rel_l2, rel_max)
    that is reached with two different values is ambiguous: no threshold is returned for it (the caller then has no verdict) and a warning says so."""
    values: dict[str, set[float]] = {}
    detail: dict = {}
    warns: list[str] = []
    for keys in tol_keys:
        path = ".".join(str(k) for k in keys)
        typed = [k for k in keys if k in LAYER_TYPES]
        if typed and typed[0] != layer_type:
            detail[path] = f"skipped: layer type {typed[0]} != {layer_type}"
            continue
        node = tol
        try:
            for k in keys:
                node = node[k]
            detail[path] = node
            leaf = str(keys[-1])
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                if leaf.endswith("rel_l2"):
                    values.setdefault("rel_l2", set()).add(float(node))
                elif "rel_max" in leaf:
                    values.setdefault("rel_max", set()).add(float(node))
        except (KeyError, TypeError) as e:
            detail[path] = f"unresolved: {type(e).__name__}: {e}"
    found: dict = {}
    for kind, vs in values.items():
        if len(vs) == 1:
            found[kind] = next(iter(vs))
        else:
            warns.append(f"{kind} thresholds of layer type {layer_type} are ambiguous {sorted(vs)}: not used")
    return found, detail, warns


def golden_record(man: dict, kind: str, inp: str, layer):
    if kind == "layer":
        return man["layers"][str(layer)][inp]
    return man[kind][inp]


def load_golden(manifest_path: str, expected_manifest_sha: str, kind: str, inp: str, layer):
    """golden dict for make_inputs: every tensor of the golden file, plus `embed_out`, (kind layer, layer >= 1) `prev_hc_out`, and (kind final) the layer-39 `hc_out`
    that U15 (mixer) takes as its input (the final file only stores the mixer output). Every file sha256-checked."""
    import torch

    sha = sha256_file(manifest_path)
    if sha != expected_manifest_sha:
        raise SetupError(f"golden manifest sha256 {sha} != tol basis {expected_manifest_sha} ({manifest_path})")
    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    root = os.path.dirname(os.path.abspath(manifest_path))

    def load(rec: dict) -> dict:
        p = os.path.join(root, rec["file"])
        if sha256_file(p) != rec["sha256"]:
            raise SetupError(f"golden file sha256 differs from the manifest: {p}")
        return torch.load(p, weights_only=True)

    try:
        out = dict(load(golden_record(man, kind, inp, layer)))
        used = [golden_record(man, kind, inp, layer)["file"]]
        if "embed_out" not in out:
            e = man["embed"][inp]
            out["embed_out"] = load(e)["embed_out"]
            used.append(e["file"])
        if kind == "layer" and int(layer) >= 1:
            prev = golden_record(man, "layer", inp, int(layer) - 1)
            out["prev_hc_out"] = load(prev)["hc_out"]
            used.append(prev["file"])
        if kind == "final" and "hc_out" not in out:
            last = golden_record(man, "layer", inp, LAST_LAYER)
            out["hc_out"] = load(last)["hc_out"]
            used.append(last["file"])
    except KeyError as e:
        raise SetupError(f"golden record missing for kind={kind} input={inp} layer={layer}: {e!r}")
    return out, {"manifest": manifest_path, "manifest_sha256": sha, "files": used, "keys": sorted(out)}


def unit_file_key(layer: str) -> str:
    return f"L{int(layer):02d}" if layer.isdigit() else layer


def load_layer_state(sdk_dir: str, layer: str, prefixes: list[str], verify: bool):
    """{out_key: SDK global array}. Convention of convert_sdk_layout.py docstring: the chip file keeps the shard axis with size 1,
    torch.cat over chips along manifest `shard_axis` is the SDK global array; shard_axis null = replicated whole tensor (taken from chip 0, equality with chip 1 checked)."""
    import torch
    from safetensors import safe_open

    unit = unit_file_key(layer)
    with open(os.path.join(sdk_dir, "layout_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    if unit not in man["units"]:
        raise SetupError(f"unit {unit} not in layout_manifest.json (units: {sorted(man['units'])[:6]}...)")
    entries = {}
    for e in man["units"][unit]["entries"]:
        entries.setdefault(e["out_key"], {})[e["chip"]] = e
    files = {c: os.path.join(sdk_dir, man["units"][unit]["files"][str(c)]["name"]) for c in range(NUM_CHIPS)}
    handles = [safe_open(files[c], framework="pt") for c in range(NUM_CHIPS)]
    state, unverified, nbytes = {}, [], 0
    for key in sorted(entries):
        if prefixes and not any(key.startswith(p) for p in prefixes):
            continue
        pieces = []
        for c in range(NUM_CHIPS):
            t = handles[c].get_tensor(key)
            if verify and tensor_sha256(t) != entries[key][c]["sha256"]:
                raise SetupError(f"sdk_layout sha256 mismatch: {unit} chip{c} {key}")
            pieces.append(t)
        axis = entries[key][0]["shard_axis"]
        if axis is None:
            if not torch.equal(pieces[0].view(torch.uint8), pieces[1].view(torch.uint8)):
                raise SetupError(f"replicated tensor differs between chips: {unit} {key}")
            state[key] = pieces[0]
        else:
            state[key] = torch.cat(pieces, dim=axis)
        nbytes += state[key].numel() * state[key].element_size()
        if entries[key][0]["unverified"]:
            unverified.append(key)
    if not state:
        raise SetupError(f"no layer_state tensor selected for {unit} with prefixes {prefixes}")
    return state, {"unit_file_key": unit, "keys": len(state), "bytes": nbytes, "unverified_keys": unverified, "sha_verified": verify}


# ---------------------------------------------------------------------------------------------- device placement and outputs
def build_callable(ft, tcl, obj):
    """TCL Kernel/KernelFunction -> furiosa.torch.kernel(...) module; a torch Module is used as is; a plain callable (glue) is wrapped in a Module."""
    import torch

    if isinstance(obj, (tcl.Kernel, tcl.KernelFunction)):
        return ft.kernel(obj), "tcl"
    if isinstance(obj, torch.nn.Module):
        return obj, "module"
    if callable(obj):
        fn = obj

        class _Glue(torch.nn.Module):
            def forward(self, *a):
                return fn(*a)

        return _Glue(), "callable"
    raise SetupError(f"spec.build returned {type(obj).__name__}: not a tcl kernel, Module or callable")


def kernel_input_layouts(mod, inputs) -> tuple[list, list[str]]:
    """Per positional argument: required FlatDramShape (None = not a kernel tensor argument). Uses TclFunction internals read in
    furiosa/torch/_module/kernel.py (`signature`, `_tcl_signature.tensors`, `_dtypes`, `module(...).dfg.input_dram_shapes`)."""
    sig = getattr(mod, "_tcl_signature", None)
    if sig is None:
        return [None] * len(inputs), []
    bound = mod.signature.bind(*inputs).arguments
    dfg_shapes = list(mod.module(mod._dtypes(bound)).dfg.input_dram_shapes)
    if len(dfg_shapes) != len(sig.tensors):
        raise RuntimeError(f"kernel has {len(sig.tensors)} tensor arguments but its Dfg lists {len(dfg_shapes)} input layouts")
    by_name = dict(zip(sig.tensors, dfg_shapes))
    return [by_name.get(name) for name in bound], list(sig.mutated)


def place(ft, torch, t, ds, device):
    """Host tensor -> device tensor in layout ds. Returns (device tensor, description). Same construction as tensor_parallel_mlp.py:213-250
    (host sizes = the real tensor, per-chip sizes/strides and chip axes from the kernel layout)."""
    if not isinstance(t, torch.Tensor):
        return t, {"how": "passthrough"}
    if ds is None or ds.is_broadcast():
        return t.to(device), {"how": "broadcast", "shape": list(t.shape), "dtype": str(t.dtype)}
    if ds.dtype != t.dtype:
        raise ValueError(f"input dtype {t.dtype} != kernel layout dtype {ds.dtype}")
    if list(ds.host_sizes) == list(t.shape):
        target, how = ds, "dfg_layout"
    else:
        if len(ds.host_sizes) != t.dim():
            raise ValueError(f"input rank {t.dim()} != kernel layout rank {len(ds.host_sizes)}")
        target = ft.ir.FlatDramShape(list(t.shape), contiguous_strides(list(t.shape)), list(ds.intra_chip_sizes),
                                     list(ds.intra_chip_strides), list(ds.inter_chip_axes), t.dtype)
        how = "dfg_intra_with_host_shape"
    dev = ft.empty(target, device)
    dev.copy_(t)
    return dev, {"how": how, "shape": list(t.shape), "dtype": str(t.dtype), "kernel_host_sizes": list(ds.host_sizes),
                 "intra_chip_sizes": list(ds.intra_chip_sizes), "inter_chip_axes": [list(a) for a in ds.inter_chip_axes]}


def flatten_outputs(result) -> dict:
    import torch

    if isinstance(result, torch.Tensor):
        return {"out0": result}
    if isinstance(result, dict):
        return {str(k): v for k, v in result.items() if isinstance(v, torch.Tensor)}
    if isinstance(result, (tuple, list)):
        return {f"out{i}": v for i, v in enumerate(result) if isinstance(v, torch.Tensor)}
    raise TypeError(f"unsupported kernel result type {type(result).__name__}")


def bytes_equal(a, b) -> bool:
    import torch

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))


def tensor_metrics(npu, gold) -> dict:
    """Same definition as judge.py tensor_metrics (float64): rel_l2 = ||npu-gold||/||gold||, rel_max = max|npu-gold|/max|gold|."""
    import math

    import torch

    v, g = npu.double().reshape(-1), gold.double().reshape(-1)
    d = v - g
    maxg, maxd = float(g.abs().max()) if g.numel() else 0.0, float(d.abs().max()) if d.numel() else 0.0
    ng, nd = float(torch.linalg.vector_norm(g)), float(torch.linalg.vector_norm(d))
    return {"rel_l2": (nd / ng) if ng else (0.0 if nd == 0 else math.inf),
            "rel_max": (maxd / maxg) if maxg else (0.0 if maxd == 0 else math.inf),
            "max_abs_gold": maxg, "max_abs_diff": maxd}


# ---------------------------------------------------------------------------------------------- main
class Run:
    def __init__(self, a):
        self.a = a
        self.out = a.out_dir
        self.meta = {"format": FORMAT, "gate": "p3", "env_freeze_sha256": None, "run_status": "running", "records": [], "run": {"stages": []}}
        self.counters = {"calls_attempted": 0, "calls_ok": 0}
        self.warnings: list[str] = []

    def stage(self, name: str, **kw) -> None:
        rec = {"stage": name, "utc": utc(), "rss_hwm_gib": round(vm_hwm_gib(), 3), **kw}
        self.meta["run"]["stages"].append(rec)
        self.meta["run"]["counters"] = dict(self.counters)
        self.meta["run"]["warnings"] = list(self.warnings)
        with open(os.path.join(self.out, "run_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(json.dumps(rec, default=str), flush=True)
        write_json_atomic(os.path.join(self.out, "npu_meta.json"), self.meta)


def import_from_path(name: str, path: str):
    """Load the file `path` as module `name` and register it in sys.modules BEFORE executing it (TCL / dataclass introspection and the kernel modules'
    `import spec` need that). A module already registered under `name` must come from the same file, else SetupError (no silent shadowing)."""
    path = os.path.abspath(path)
    have = sys.modules.get(name)
    if have is not None:
        if os.path.abspath(getattr(have, "__file__", None) or "") != path:
            raise SetupError(f"module name {name!r} is already taken by {getattr(have, '__file__', None)}, cannot load {path}")
        return have
    sp = importlib.util.spec_from_file_location(name, path)
    if sp is None or sp.loader is None:
        raise ImportError(f"cannot build an import spec for {path}")
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    try:
        sp.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True, help="design unit id, key of the module's UNITS (e.g. U2)")
    ap.add_argument("--shape", required=True, help="Shape.name of the unit (e.g. decode, P256)")
    ap.add_argument("--module", required=True, help="kernel module name under kernels/ (e.g. hc, bf16_variants, ple, indexer)")
    ap.add_argument("--code-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), help="directory holding kernels/ (server: <task>/code)")
    ap.add_argument("--layer", default=None, help="layer number (or `shared`/`MTP0`): load layer_state from sdk_layout; needed with --golden")
    ap.add_argument("--golden", action="store_true", help="pass golden_v1 tensors of --golden-kind/--input-set/--layer to make_inputs; record input_source=golden")
    ap.add_argument("--golden-kind", default="layer", choices=["layer", "embed", "final", "mtp"])
    ap.add_argument("--input-set", default="S0", help="golden input name (S0..S7, L0..L2, M0)")
    ap.add_argument("--state-prefix", default="", help="comma separated out_key prefixes to load into layer_state (default all keys of the unit)")
    ap.add_argument("--no-verify-sha", action="store_true", help="skip per-tensor sha256 check of sdk_layout tensors")
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--golden-manifest", default="/root/.cache/huggingface/ksh/t103/golden_v1/golden_manifest.json")
    ap.add_argument("--tol", default=f"{TASK_DIR}/out/tol_qwen4_35b_a3b_fp8.json")
    ap.add_argument("--expect-tol-sha", default=TOL_SHA256_EXPECTED)
    ap.add_argument("--freeze-sha-file", default="/root/ksh/env/conda_torch2606b0.freeze.sha256")
    ap.add_argument("--cache", choices=["iso", "shared"], default="iso")
    ap.add_argument("--cache-root", default="/root/ksh/cache/t103/fc")
    ap.add_argument("--ensure", action="store_true", help="cache_context(ensure=True): a cache miss fails instead of compiling")
    ap.add_argument("--failure-dir", default=None, help=f"default {TASK_DIR}/out/compile_failures/<unit>/")
    ap.add_argument("--out-dir", default=None, help=f"default {TASK_DIR}/out/p3_runs/<unit>__<shape>__<UTC>/ (must not already hold an npu_meta.json)")
    ap.add_argument("--record-json", default=None, help="inline JSON or file path merged over the judge record (type, gold, tol, injected_*, design_key, id)")
    ap.add_argument("--no-reference", action="store_true", help="skip the runner-side CPU check against spec.reference")
    ap.add_argument("--num-chips", type=int, default=NUM_CHIPS)
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--layer-type", default=None, choices=list(LAYER_TYPES),
                    help="layer type whose tol_keys the runner CPU check uses (default: derived from a numeric --layer; unknown for `shared`/`MTP0` -> no verdict)")
    ap.add_argument("--real-rows", type=int, default=None,
                    help="prefill bucket padded with zero rows: the runner CPU check compares only the first N rows of every tensor whose dim 0 == shape T (both NPU and reference side)")
    a = ap.parse_args(argv)
    if a.golden and a.layer is None and a.golden_kind == "layer":
        raise SetupError("--golden with --golden-kind layer needs --layer")
    if a.layer is not None and a.layer.isdigit():
        a.layer = str(int(a.layer))
    if a.layer_type is None:
        a.layer_type = layer_type_of(a.layer)
    if a.num_chips != NUM_CHIPS:
        raise SetupError(f"design is 2-chip TP; --num-chips {a.num_chips} not supported")
    a.out_dir = a.out_dir or f"{TASK_DIR}/out/p3_runs/{a.unit}__{a.shape}__{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    a.failure_dir = a.failure_dir or f"{TASK_DIR}/out/compile_failures/{a.unit}"
    sub = f"{a.unit}__{a.shape}"
    a.cache_dir = os.path.join(a.cache_root, "iso", sub) if a.cache == "iso" else os.path.join(a.cache_root, "shared")
    record_extra = {}
    if a.record_json:
        raw = open(a.record_json, encoding="utf-8").read() if os.path.isfile(a.record_json) else a.record_json
        try:
            record_extra = json.loads(raw)
        except ValueError as e:
            raise SetupError(f"--record-json is not JSON: {e}")
        if not isinstance(record_extra, dict):
            raise SetupError("--record-json must be a JSON object")
    a.record_extra = record_extra
    return a


def execute(a) -> int:
    # 1. profile env must be warn BEFORE furiosa is imported (KN-013)
    if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        raise SetupError(f"FURIOSA_TORCH_PROFILE={os.environ.get('FURIOSA_TORCH_PROFILE')!r}, must be 'warn' before import (KN-013); use run_p3_unit.sh")
    if any(m == "furiosa" or m.startswith("furiosa.") for m in sys.modules):
        raise SetupError("furiosa was imported before the profile check")
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    if os.path.exists(os.path.join(a.out_dir, "npu_meta.json")):
        raise SetupError(f"out dir already holds an npu_meta.json, not reused: {a.out_dir}")
    os.makedirs(a.out_dir, exist_ok=True)

    run = Run(a)
    freeze = read_freeze_sha(a.freeze_sha_file)
    tol, tol_sha = load_tol(a.tol, a.expect_tol_sha)
    run.meta["env_freeze_sha256"] = freeze
    run.meta["run"].update({
        "unit": a.unit, "shape": a.shape, "module": a.module, "layer": a.layer, "args": vars(a) | {"record_extra": "see record"},
        "tol": {"file": os.path.abspath(a.tol), "sha256": tol_sha}, "start_utc": utc(), "host": os.uname().nodename, "pid": os.getpid(),
        "cache": {"mode": a.cache, "dir": a.cache_dir, "ensure": a.ensure, "files_before": count_files(a.cache_dir)},
        "env": {"FURIOSA_TORCH_PROFILE": os.environ.get("FURIOSA_TORCH_PROFILE"), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "NPU_ENV": {k: v for k, v in os.environ.items() if k.startswith(("NPU", "FURIOSA"))}, "packages": package_versions(),
                "furiosa_smi": smi_versions(), "freeze_sha256": freeze, "freeze_sha_file": a.freeze_sha_file},
    })
    run.stage("setup")

    status = {"rc": 1}
    try:
        status["rc"] = run_body(a, run, tol)
    except SetupError as e:
        run.meta["run_status"] = "SETUP_ERROR"
        run.meta["run"]["error"] = str(e)
        run.stage("setup_error", error=str(e))
        raise
    except BaseException as e:  # noqa: BLE001 - recorded, then rc 1
        run.meta["run_status"] = "FAILED"
        run.meta["run"]["error"] = f"{type(e).__name__}: {str(e)[:2000]}"
        run.meta["run"]["traceback"] = traceback.format_exc()[-6000:]
        run.stage("failed", error=run.meta["run"]["error"])
        status["rc"] = 1
    run.meta["run"]["end_utc"] = utc()
    run.stage("done", rc=status["rc"], run_status=run.meta["run_status"])
    return status["rc"]


def run_body(a, run: Run, tol: dict) -> int:
    import torch

    torch.set_num_threads(a.threads)
    kdir = os.path.join(a.code_root, "kernels")
    try:
        import_from_path("spec", os.path.join(kdir, "spec.py"))  # top-level module `spec`, imported by every kernel module
        mod_py = import_from_path(f"t103_kernel_{a.module}", os.path.join(kdir, f"{a.module}.py"))
        units = mod_py.UNITS
        spec = units[a.unit]
    except (ImportError, AttributeError, KeyError, OSError, SyntaxError, ValueError) as e:
        raise SetupError(f"cannot load {os.path.join(kdir, a.module + '.py')} UNITS[{a.unit!r}]: {type(e).__name__}: {e}")
    shapes = {s.name: s for s in spec.shapes}
    if a.shape not in shapes:
        raise SetupError(f"unit {a.unit} has no shape {a.shape!r}; shapes: {sorted(shapes)}")
    shape = shapes[a.shape]
    cpc, cpc_source = spec.collectives_for(a.shape)
    run.stage("unit_loaded", kind=spec.kind, shape_params=shape.params, collectives_per_call=spec.collectives_per_call,
              collectives_by_shape=dict(spec.collectives_by_shape), collectives_used=cpc, collectives_used_source=cpc_source, layer_type=a.layer_type,
              tol_keys=[list(k) for k in spec.tol_keys], sources=list(spec.sources), weight_layout_notes=spec.weight_layout_notes)

    # 5. host inputs
    torch.manual_seed(a.seed)
    layer_state = golden = None
    if a.layer is not None:
        layer_state, ls_info = load_layer_state(a.sdk_layout, a.layer, [p for p in a.state_prefix.split(",") if p], not a.no_verify_sha)
        run.stage("layer_state", **ls_info)
    if a.golden:
        golden, g_info = load_golden(a.golden_manifest, tol["basis"]["golden_manifest_sha256"], a.golden_kind, a.input_set, a.layer)
        run.stage("golden", **g_info)
    t0 = time.perf_counter()
    inputs = spec.make_inputs(shape, layer_state, golden)
    if not isinstance(inputs, tuple):
        inputs = tuple(inputs)  # a spec.KernelInputs is a tuple already and is kept as is: reference() reads its reference_extra
    layer_state = None  # the weights now live in `inputs`
    in_meta = []
    for i, t in enumerate(inputs):
        if isinstance(t, torch.Tensor):
            nb = t.numel() * t.element_size()
            in_meta.append({"i": i, "shape": list(t.shape), "dtype": str(t.dtype), "bytes": nb, "sha256": tensor_sha256(t) if nb <= HASH_LIMIT_BYTES else "skipped_gt_1GiB"})
        else:
            in_meta.append({"i": i, "value": repr(t)})
    run.stage("inputs", seconds=round(time.perf_counter() - t0, 3), inputs=in_meta, input_source="golden" if a.golden else "synthetic")

    # 3. multi chip before anything else touches the device (torch/_C/device/__init__.pyi:185-201)
    from furiosa import tcl
    import furiosa.torch as ft

    fusion = ft.set_multi_chip(a.num_chips)
    run.stage("set_multi_chip", num_chips=a.num_chips, fusion=str(fusion), available_devices=str(ft.get_available_devices()))
    device = torch.device(a.device)

    built = spec.build(shape)
    dsl_sites = None
    if isinstance(built, tcl.Kernel):
        dsl_sites = len(COLLECTIVE_RE.findall(built.dsl))
    mod, mod_kind = build_callable(ft, tcl, built)
    layouts, mutated_names = kernel_input_layouts(mod, inputs)
    if dsl_sites is not None and dsl_sites != cpc:
        run.warnings.append(f"collective call sites in kernel text {dsl_sites} != UnitSpec.{cpc_source} {cpc} "
                            "(a tcl.range body counts once in the text)")
    run.stage("built", build_kind=mod_kind, dsl_sites_per_call=dsl_sites, mutated_inputs=mutated_names,
              input_layouts=[None if d is None else {"host_sizes": list(d.host_sizes), "intra_chip_sizes": list(d.intra_chip_sizes),
                                                      "inter_chip_axes": [list(x) for x in d.inter_chip_axes], "is_broadcast": d.is_broadcast()} for d in layouts])

    # 4. cache and failure links
    os.makedirs(a.cache_dir, exist_ok=True)
    os.makedirs(a.failure_dir, exist_ok=True)
    fail_before = dir_names(a.failure_dir)
    mutated_idx = []
    if mutated_names and getattr(mod, "signature", None) is not None:
        names = list(mod.signature.parameters)
        mutated_idx = [(names.index(n), n) for n in mutated_names if n in names]

    walls: dict[str, dict] = {}
    files: dict[str, dict] = {}
    placements: list = []
    exceptions = 0

    def one_call(tag: str):
        """fresh device copies of the host inputs -> call -> CPU copy; the tag is cold or hot."""
        nonlocal exceptions
        dev_args, desc = [], []
        t = time.perf_counter()
        for x, ds in zip(inputs, layouts):
            d, info = place(ft, torch, x, ds, device)
            dev_args.append(d)
            desc.append(info)
        t_h2d = time.perf_counter() - t
        if not placements:
            placements.extend(desc)
        run.counters["calls_attempted"] += 1
        t = time.perf_counter()
        try:
            result = compiled(*dev_args)
            t_call = time.perf_counter() - t
            t = time.perf_counter()
            outs = {k: v.cpu().contiguous() for k, v in flatten_outputs(result).items()}
            for i, n in mutated_idx:
                outs[f"mut__{n}"] = dev_args[i].cpu().contiguous()
            t_cpu = time.perf_counter() - t
        except BaseException:
            exceptions += 1
            raise
        run.counters["calls_ok"] += 1
        walls[tag] = {"h2d_s": round(t_h2d, 4), "call_s": round(t_call, 4), "to_cpu_s": round(t_cpu, 4), "call_plus_cpu_s": round(t_call + t_cpu, 4)}
        path = os.path.join(a.out_dir, f"{tag}.pt")
        torch.save(outs, path)
        files[tag] = {"file": f"{tag}.pt", "sha256": sha256_file(path), "bytes": os.path.getsize(path)}
        return outs

    with ft.config.cache_context(root_dir=a.cache_dir, ensure=a.ensure, failure_link_dir=a.failure_dir):
        compiled = ft.compile(mod).to(device)
        run.stage("compile_wrapped")
        try:
            cold = one_call("cold")
        finally:
            new_fail = sorted(dir_names(a.failure_dir) - fail_before)
            run.meta["run"]["compile_fail"] = {"new_failure_entries": new_fail, "exceptions": exceptions, "total": len(new_fail) + exceptions,
                                               "failure_dir": a.failure_dir}
            run.stage("cold", ok="cold" in walls, wall=walls.get("cold"), new_failure_entries=new_fail, exceptions=exceptions,
                      cache_files_after=count_files(a.cache_dir))
        hot = one_call("hot")
    new_fail = sorted(dir_names(a.failure_dir) - fail_before)
    compile_fail = len(new_fail) + exceptions
    run.stage("hot", ok=True, wall=walls["hot"], new_failure_entries=new_fail, exceptions=exceptions, cache_files_after=count_files(a.cache_dir))

    cache_before = run.meta["run"]["cache"]["files_before"]
    if a.cache == "iso" and cache_before > 0 and not a.ensure:
        run.warnings.append(f"iso cache dir was not empty ({cache_before} files): the cold call may not have compiled")

    # 8. cold/hot comparison and outputs
    nonfinite = {k: int((~torch.isfinite(v)).sum()) for k, v in cold.items() if v.is_floating_point()}
    cold_hot_same = set(cold) == set(hot) and all(bytes_equal(cold[k], hot[k]) for k in cold)
    tensors = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in cold.items()}

    calls_ok = run.counters["calls_ok"]
    if cpc > 0:
        collective = {"measured": cpc * calls_ok, "design_key": f"{a.unit}_{a.shape}_calls{calls_ok}",
                      "counter_source": f"STATIC design value UnitSpec.{cpc_source}({cpc}) x runner calls_ok({calls_ok}), {os.path.abspath(__file__)}:{lineno()}; "
                                        "execution count unverified (design 5.3)",
                      "counter_kind": "static_design", "execution_count_verified": False, "per_call": cpc, "per_call_source": cpc_source, "calls": calls_ok,
                      "dsl_sites_per_call": dsl_sites}
    else:
        collective = {"applicable": False, "reason": f"UnitSpec.{cpc_source} == 0 for {a.unit} shape {a.shape} (static design value; no execution count)",
                      "counter_kind": "static_design", "execution_count_verified": False, "per_call": 0, "per_call_source": cpc_source,
                      "dsl_sites_per_call": dsl_sites}

    thresholds, tol_detail, tol_warns = resolve_tol_keys(tol, spec.tol_keys, a.layer_type)
    run.warnings.extend(tol_warns)
    check = {"enabled": not a.no_reference, "layer_type": a.layer_type, "thresholds": thresholds, "tol_values": tol_detail, "pass": None, "tensors": {}}
    rc = 0
    if not a.no_reference:
        t0 = time.perf_counter()
        ref = spec.reference(shape, inputs)
        refs = flatten_outputs(ref)
        ok_all = True
        T_shape = int(shape.params["T"]) if "T" in shape.params else int(shape.params.get("B", 1)) * int(shape.params.get("I", 1))  # attention shapes carry B and I (T = B*I)
        N_real = a.real_rows
        if N_real is not None and not (0 < N_real <= T_shape):
            raise SetupError(f"--real-rows {N_real} outside (0, T={T_shape}]")

        def real(t):
            return t[:N_real] if N_real is not None and t.dim() > 0 and t.shape[0] == T_shape else t

        check["real_rows"] = N_real
        for k, g in refs.items():
            n = cold.get(k)
            if n is None:
                check["tensors"][k] = {"error": "missing in NPU output"}
                ok_all = False
                continue
            n_full_shape = tuple(n.shape)
            n, g = real(n), real(g)
            if tuple(n.shape) != tuple(g.shape):
                check["tensors"][k] = {"error": f"shape {tuple(n.shape)} (NPU full {n_full_shape}) != reference {tuple(g.shape)}"}
                ok_all = False
                continue
            m = tensor_metrics(n, g)
            m["finite"] = bool(torch.isfinite(n).all()) if n.is_floating_point() else True
            m["rel_l2_pass"] = None if "rel_l2" not in thresholds else bool(m["rel_l2"] <= thresholds["rel_l2"])
            m["rel_max_pass"] = None if "rel_max" not in thresholds else bool(m["rel_max"] <= thresholds["rel_max"])
            m["rows_compared"] = int(n.shape[0]) if n.dim() > 0 else None
            check["tensors"][k] = m
            ok_all = ok_all and m["finite"] and m["rel_l2_pass"] is not False and m["rel_max_pass"] is not False
        check["pass"] = bool(ok_all) if thresholds.get("rel_l2") is not None else None
        check["seconds"] = round(time.perf_counter() - t0, 3)
        if check["pass"] is None:
            run.warnings.append("no rel_l2 threshold resolved from tol_keys: runner check has no verdict")
        if check["pass"] is False:
            rc = 1
    if not cold_hot_same:
        rc = 1
    if compile_fail:
        rc = 1

    rid = a.record_extra.get("id") or f"p3_{a.unit}_{a.shape}" + (f"_L{unit_file_key(a.layer)}" if a.layer is not None else "")
    record = {"id": rid, "type": "numeric", "unit": a.unit, "shape": a.shape, "key": "out0",
              "cold_file": files["cold"]["file"], "hot_file": files["hot"]["file"], "tensors": tensors,
              "compile_fail": compile_fail, "collective": collective, "input_source": "golden" if a.golden else "synthetic",
              "spec_tol_keys": [list(k) for k in spec.tol_keys], "spec_tol_values": tol_detail}
    record.update(a.record_extra)
    run.meta["records"] = [record]
    run.meta["run_status"] = "OK" if rc == 0 else "CHECK_FAILED"
    run.meta["run"].update({
        "compile_fail": {"new_failure_entries": new_fail, "exceptions": exceptions, "total": compile_fail, "failure_dir": a.failure_dir},
        "wall": walls, "files": files, "placements": placements, "rss_peak_gib": round(vm_hwm_gib(), 3),
        "cold_hot_bit_identical": cold_hot_same, "nonfinite": nonfinite, "runner_check": check, "collective_dsl_sites_per_call": dsl_sites,
        "calls": dict(run.counters),
    })
    run.stage("finished", rc=rc, cold_hot_bit_identical=cold_hot_same, runner_check_pass=check["pass"], compile_fail=compile_fail,
              rss_peak_gib=run.meta["run"]["rss_peak_gib"])
    return rc


def main(argv=None) -> int:
    try:
        a = parse(sys.argv[1:] if argv is None else argv)
        return execute(a)
    except SetupError as e:
        print(f"SETUP ERROR: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
