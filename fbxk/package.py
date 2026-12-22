"""fbxk package (TASK-112; DEC-099 Selected Approach 3, DEC-100 Selected Approach 1): FXB_EX archive builder, verifier, extractor, and the package ->
engine option resolution of `python -m fbxk serve --package`.

Format: the FXB_EX schema 1 rules of the public fxbX (https://github.com/smallstep-zzz/fxbX, Apache-2.0, release 0.10.21, commit 5fd88706; package.py:10-143,
bundled.py:9-25, optimization.py:7-22) re-implemented here (fxbX is not imported); run_pack.sh checks every package again with `fxbx validate
--integrity-only` and `fxbx inspect`. One zip64 archive, every member ZIP_STORED, member set = manifest.json + manifest.files keys, each {sha256, size}.
No fxbX bundled adapter (runtime.bundled_python absent) and compatibility.fusion = "multi_chip_2" (not 8): public `fxbx run` stops at its fusion check
(fxbex/runtime.py:75-76) instead of loading a 2-chip engine (set_multi_chip(2), engine.py:213) under its one-chip policy. Runner = `python -m fbxk serve
--package DIR` with DIR as the working directory (DIR/fbxk is this code).

Layout (member prefixes; runtime_config.json "layout" is the one place serve reads them from):
  engine/              engine code root (bench/serve_bench.py, engine/, host/, kernels/, ...; __pycache__, .pytest_cache, *.pyc left out)
  fbxk/                the fbxk Python package
  weights/sdk_layout/  converted 2-chip weights (serve_bench --sdk-layout)
  cache/               furiosa compile cache (--cache-dir; opened with ensure=True, a miss fails); empty directories: runtime_config.json "empty_dirs"
  ref/fill.jsonl       bench.jsonl of the fill process (--warm-ref: warm-up op order check); ref/on14.env lever set (--levers-env)
  ref/cert_verdict.json  with pack --cert-verdict: the TASK-113 batch verdict; manifest context.max_tokens = backends.cert_limit of it at pack time,
                       and serve --package re-checks it against the running engine at startup (runtime_config.json "cert_verdict")
  LICENSE (Apache License 2.0 text, fbxk/LICENSE-APACHE-2.0.txt), LICENSE.Qwen4 (license file of the original model repository), NOTICE,
  original_checkpoint.json, execution_plan.json, weights_index.json, memory_plan.json, runtime_config.json, manifest.json (written last)
Profiles (execution_plan.json "format" names the profile; verify / extract / serve read it from there): fbxk-t109r-v1 = t109r (batchA + S2, slots 4,
everything above); fbxk-b1-v1 = b1-98k (TASK-116, DEC-100 2026-12-16: serve_bench's B=1 engine, slots 1, backends.build_b1): no ref/fill.jsonl (its
startup warm-up is backends.b1_warmup_plan), ref/cert_verdict.json = the TASK-114 / TASK-115 1-slot verdict and context.max_tokens =
backends.cert_limit_b1 of it against the packed engine/ + kernels/ table, CAPACITY.json, lever file and KV rows (state.NB - 1).
fbxk-dyn-v1 = dyn-b4 (TASK-158; EXPERIMENTAL, UNCERTIFIED: the dynamic-KV B4 engine, 4 rows, at most 98,304 tokens = prompt + max_tokens per request
reserved in one 131,072-token pool; backends.build_dyn): engine/ = the pinned 98K code root code_c98w5 (DYN_CODE_SEAL), engine/t158/ = the TASK-158
glue + serving/qwen4_port/dynamic/*.py (no tests) + the host engine modules in the layout of a TASK-158 revision bundle (backends.dyn_source_files),
cache/ = the compile cache the warm-up filled, ref/dyn_warm_plan.json = the warm-up plan (host action order, the 57 (unit, shape), the dynamic
source table, the fill process's SDK op order), no ref/fill.jsonl and no ref/cert_verdict.json. manifest "experimental" + context.status mark it;
context.max_tokens = the engine's physical bound, not a certified length (the public 32K / 98K certifications are not inherited). The rules refuse
a package whose code root seal, dynamic file sha256 table, warm-up plan sha256 or warm-up pins (DYN_WARM) differ.
fbxk-dyn-v2 = release dyn-b4-exp-0.2 (TASK-158 lever T158_L0L1, same profile dyn-b4, same experimental / uncertified marks): as v1 with DEC-094 L0 lite
staging + L1 device U22 reset: serve_bench_options + --lite-staging --device-reset (serve_args adds both), the warm-up plan has 60 (unit, shape) (+ the
3 U22D reset programs; DYN_WARM_L1), engine/staging_split.py joins the dynamic file table, and kernels/zero_staging.py of the code root is required with
its pinned sha256 (DYN_ZERO_STAGING_SHA256 = npu_backend._ZERO_STAGING). Pack: --dyn-l1 (build dyn_l1=True). v1 packages verify as before.
Not packaged (standalone false): the files the engine reads from the original snapshot (config.json, generation_config.json, the safetensors index,
tokenizer-compat/, the shards holding the n-gram table: engine.py:1025-1028, ngram_host.py:120-158, chat.py:273-274). original_checkpoint.json lists
them with size and content sha256 (hashed at pack); serve fetches them with huggingface_hub.snapshot_download at the pinned revision into HF_HOME
(HF_HUB_OFFLINE honoured) and checks size + content sha256 of every file (HF cache blob names are not content hashes and are never trusted).

Streaming: no file is read whole. build copies each source file with readinto() into one reused CHUNK buffer, hashing (sha256) and writing (zipfile
computes the CRC) the same bytes; verify and extract read members in CHUNK pieces. Memory = one buffer + the member list, whatever the package size.
The archive is written to OUT.partial (created exclusively) and linked to OUT at the end: an existing OUT is never replaced.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import stat
import time
import zipfile
from pathlib import PurePosixPath

from . import __version__, backends, scheduler

REQUIRED = ("execution_plan.json", "weights_index.json", "memory_plan.json", "runtime_config.json")  # fxbex/package.py:10
MAX_TOTAL = 64 * 1024**3  # fxbex/package.py:11 DEFAULT_MAX_TOTAL_SIZE
MAX_JSON = 16 * 1024**2  # :12 DEFAULT_MAX_JSON_SIZE
CHUNK = 1024**2  # :13
ADAPTER = "fbxk_qwen4_2chip"
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
FUSION = "multi_chip_2"
PACKAGES = ("furiosa-torch", "furiosa-tcl", "torch", "transformers")  # required in compatibility.packages (engine imports furiosa.tcl)
OPTIONAL_PACKAGES = ("furiosa-kernels",)  # recorded when installed
SDK_PACKAGES = ("furiosa-torch", "furiosa-kernels", "furiosa-tcl")  # FuriosaAI SDK packages named in NOTICE (versions from compatibility.packages)
PACKAGE_LICENSE = "apache-2.0"  # manifest model.package_license (FuryAwesome catalog: separate source and package licenses)
APACHE_LICENSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "LICENSE-APACHE-2.0.txt")
APACHE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"  # https://www.apache.org/licenses/LICENSE-2.0.txt
SOURCE_LICENSE = "LICENSE.Qwen4"  # the original model repository's LICENSE, kept as shipped (Apache-2.0 section 4)
LAYOUT = {"code_root": "engine", "fbxk": "fbxk", "sdk_layout": "weights/sdk_layout", "cache_dir": "cache", "warm_ref": "ref/fill.jsonl",
          "levers_env": "ref/on14.env"}
PROFILES = ("t109r", "b1-98k", "dyn-b4")  # cli pack / serve --profile (backends.PROFILES keys)
PLAN_FORMATS = {"fbxk-t109r-v1": "t109r", "fbxk-b1-v1": "b1-98k", "fbxk-dyn-v1": "dyn-b4", "fbxk-dyn-v2": "dyn-b4"}  # execution_plan.json "format" -> profile
# dyn-b4: the TASK-158 bundle tree (glue + serving/qwen4_port/{dynamic,engine}) below the code root, the warm-up plan instead of a fill reference
LAYOUT_DYN = {**{k: v for k, v in LAYOUT.items() if k != "warm_ref"}, "dyn_glue": "engine/t158", "warm_plan": "ref/dyn_warm_plan.json"}
LAYOUTS = {"t109r": LAYOUT, "b1-98k": {k: v for k, v in LAYOUT.items() if k != "warm_ref"},  # b1: no fill reference (backends.b1_warmup_plan)
           "dyn-b4": LAYOUT_DYN}
FAILURE_DIR = "run/compile_failures"  # serve_bench --failure-dir inside the extracted package (created at run time; not a member)
CERT_MEMBER = "ref/cert_verdict.json"  # fbxk pack --cert-verdict copy (runtime_config.json "cert_verdict"; serve --package re-checks it at startup)
ENGINE_FILES = ("bench/serve_bench.py", "engine/batch_engine_a.py", "engine/s2_scheduler.py", "engine/run_model.py", "engine/state.py",
                "engine/warmup_a.py", "engine/sampling.py", "host/ngram_host.py")
# b1-98k: what build_b1 + serve_bench --engine b1 load from the code root (code_c98w5): serve_bench.py (load_bench), run_model.py -> engine.py
# (run_model.py:43-44 also p4_layer.py; engine.py:116 state.py), sampling.py (build_b1), runner/run_unit.py + kernels/spec.py and the eight kernel
# modules (engine.py:204-208), host/ngram_host.py (engine.py:1022-1025), CAPACITY.json (cert_limit_b1 binding). No s2_scheduler / batch_engine_a / warmup_a.
ENGINE_FILES_B1 = ("bench/serve_bench.py", "engine/run_model.py", "engine/engine.py", "engine/p4_layer.py", "engine/state.py", "engine/sampling.py",
                   "runner/run_unit.py", "kernels/spec.py", "kernels/hc.py", "kernels/bf16_variants.py", "kernels/indexer.py", "kernels/indexer_wide.py",
                   "kernels/ple.py", "kernels/attention.py", "kernels/sdk_units.py", "kernels/relayout.py", "host/ngram_host.py", "CAPACITY.json")
# dyn-b4 (EXPERIMENTAL, UNCERTIFIED). DYN_SEAL_FILES / DYN_CODE_SEAL = serving/qwen4_port/dynamic/geometry.py:55-58 _FILES / _SEAL (the pinned
# code_c98w5 runtime files; written out here because verify runs from the package's fbxk/ alone, tests/test_dyn_profile.py compares them):
# dyn_code_seal over the members' manifest sha256 must give the seal. DYN_WARM = what backends.dyn_plan gives for that code root + the repository's
# warmup_a.plan((4,)) / g3_dynamic._shapes(WARM_PROMPTS) (computed 2026-12-22): 57 (unit, shape), their sha256, the host action order sha256.
DYN_SEAL_FILES = ("CAPACITY.json", "engine/engine.py", "engine/state.py", "runner/run_unit.py", "host/ngram_host.py",
                  *(f"kernels/{n}.py" for n in ("spec", "attention", "batch_groups", "batch_units", "indexer", "indexer_batch", "indexer_wide",
                                                "bf16_variants", "sdk_units", "migrate_batch", "relayout", "ple", "hc")))
DYN_CODE_SEAL = "4d8426545c7da0bbd4974d0d0b0d5c68cf7537c76915928c1656939b8610f461"
DYN_WARM = {"shape_count": 57, "shapes_sha256": "5e65a76518c1770b1bbe9f04b45d0f3d01d6ac4f01d22fd832c4e5d411e9e63c",
            "order_sha256": "99bd85f25975df11e51ac453824ec83d14ee9709124f7a2bcd8d98c9b4d6acbe"}
# release 0.2 (fbxk-dyn-v2): the host actions are the same, the shapes are handoff/serving/task158/PREREG_serve_l1.json warmup.calls (60; the test
# recomputes shapes_sha256 from that file). kernels/zero_staging.py is outside DYN_SEAL_FILES: its bytes are pinned like dynamic/npu_backend.py:19.
DYN_WARM_L1 = {"shape_count": 60, "shapes_sha256": "47c4297217b821a06d3ab9ed59d71db4de3297b42decf836d2b8321549cd1df1",
               "order_sha256": DYN_WARM["order_sha256"]}
DYN_ZERO_STAGING = "kernels/zero_staging.py"  # relative to the code root
DYN_ZERO_STAGING_SHA256 = "7069a7bb9ed1e918b14fa1732e61caea0a80cfdb36a0dbd71c9491f5cf837223"
DYN_FORMATS = {"fbxk-dyn-v1": False, "fbxk-dyn-v2": True}  # execution_plan "format" -> release uses lite staging + device reset
ENGINE_FILES_DYN = ("bench/serve_bench.py", "engine/run_model.py", "engine/p4_layer.py", *DYN_SEAL_FILES)  # + g3_golden._scoring's run_model.py:43-44
# required below the layout's dyn_glue (the import chain of backends.dyn_load + build_dyn; the full member set is execution_plan dynamic.files)
DYN_TREE_FILES = (*backends.DYN_GLUE_FILES, *(f"serving/qwen4_port/engine/{f}" for f in backends.DYN_ENGINE_FILES),
                  *(f"serving/qwen4_port/dynamic/{n}.py" for n in ("addresses", "batch", "check_dynamic", "geometry", "indexer_tcl", "kv_pool", "migration",
                                                                   "migration_tcl", "npu_backend", "plan", "reference")))
DYN_TREE_FILES_L1 = (*DYN_TREE_FILES, backends.DYN_STAGING_SPLIT)
DYN_ENGINE = "dynamic-b4"  # execution_plan.json "engine"
DYN_CONTEXT_STATUS = "experimental-uncertified"  # manifest context.status (t109r / b1-98k: "certified")
PROFILE_ENGINE_FILES = {"t109r": ENGINE_FILES, "b1-98k": ENGINE_FILES_B1, "dyn-b4": ENGINE_FILES_DYN}
FBXK_FILES = ("__init__.py", "__main__.py", "cli.py", "package.py", "backends.py", "engine_host.py", "openai_api.py", "scheduler.py")
SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache"})
SKIP_SUFFIXES = (".pyc",)
NGRAM_PREFIX = "model.language_model.layers.1.ple.ple_embedding."  # ngram_host.py:42,124,155-158 with state.PLE_LAYER = 1 (state.py:19)
SNAPSHOT_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json")  # engine.py:1027, chat.py:274, ngram_host.py:122
TOKENIZER_DIR = "tokenizer-compat"  # chat.py:273, backends.HfCodec.from_snapshot
RECEIPT = ".fbxk_extract.json"  # written by extract() after every member checked; serve --package DIR requires it
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
FILE_ATTR = (stat.S_IFREG | 0o644) << 16
HEX64 = re.compile(r"[0-9a-f]{64}")
RELEASE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,59}")  # fxbex/hub.py:120 release version rule


class PackageError(ValueError):
    """An invalid package, or a package that cannot be built / extracted / served."""


def _req(ok, msg: str) -> None:
    if not ok:
        raise PackageError(msg)


def _open_src(path: str):
    """Source files of build: unbuffered, read with readinto only (tests wrap this to check the reads)."""
    return open(path, "rb", buffering=0)


def _max_rss_kib() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


# ---------------------------------------------------------------------------------------------------- fxbX rules (re-implemented)
def _name(name):
    """fxbex/package.py:20-25: safe relative member path."""
    if (not isinstance(name, str) or not name or "\\" in name or "\x00" in name or ":" in name or name.startswith("/")
            or any(p in ("", ".", "..") for p in name.split("/"))):
        raise PackageError(f"Unsafe member path: {name!r}")
    return name


def _json(data, label: str) -> dict:
    """fxbex/package.py:28-42: JSON object without duplicate keys."""
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise PackageError(f"Duplicate JSON key in {label}: {k}")
            out[k] = v
        return out
    try:
        value = json.loads(data, object_pairs_hook=pairs)
    except (ValueError, UnicodeError) as ex:
        raise PackageError(f"Invalid JSON in {label}: {ex}") from ex
    _req(isinstance(value, dict), f"{label} must be a JSON object")
    return value


def _optimization_rules(m: dict) -> None:
    """fxbex/optimization.py:7-22 (called from package.py:70-71): only checked when manifest.optimization is present."""
    spec = m.get("optimization")
    if spec is None:
        return
    fmt = {"torch_runnable": "sdk-runnable", "furiosa_opt_native": "native-image"}
    _req(isinstance(spec, dict) and type(spec.get("schema_version")) is int and spec["schema_version"] == 1 and spec.get("backend") in fmt
         and spec.get("artifact_format") == fmt[spec["backend"]], "Invalid optimization backend/artifact contract")
    _req(not (spec["backend"] == "furiosa_opt_native" and m["runtime"]["adapter"] in ("qwen35_replay", "runnable_dag")),
         "Native images cannot replace torch Runnable artifacts")
    for key in ("selection", "acceptance"):
        _req(isinstance(spec.get(key), str) and spec[key] in m["files"], "Optimization evidence must be in package integrity map")


def _manifest_rules(m: dict) -> None:
    """fxbex/package.py:45-71."""
    _req(type(m.get("schema_version")) is int and m["schema_version"] == 1 and m.get("format") == "FXB_EX", "Expected FXB_EX schema_version 1")
    _req(isinstance(m.get("model"), dict) and isinstance(m["model"].get("name"), str) and m["model"]["name"], "manifest.model.name is required")
    _req(isinstance(m.get("compatibility"), dict), "manifest.compatibility must be an object")
    rt = m.get("runtime")
    _req(isinstance(rt, dict) and isinstance(rt.get("adapter"), str) and rt["adapter"], "manifest.runtime.adapter is required")
    _req(isinstance(m.get("standalone"), bool), "manifest.standalone must be boolean")
    files = m.get("files")
    _req(isinstance(files, dict) and set(REQUIRED).issubset(files), "Integrity map must include every required configuration")
    for name, item in files.items():
        _name(name)
        _req(name != "manifest.json" and isinstance(item, dict), f"Invalid integrity entry: {name}")
        d = item.get("sha256")
        _req(isinstance(d, str) and len(d) == 64 and all(c in "0123456789abcdef" for c in d) and type(item.get("size")) is int and item["size"] >= 0,
             f"Invalid checksum or size: {name}")
    _optimization_rules(m)


def _bundled_rules(m: dict) -> None:
    """fxbex/bundled.py:9-25 (called from package.py:139-140): only checked when runtime.bundled_python is present."""
    spec = m["runtime"].get("bundled_python")
    if spec is None:
        return
    _req(isinstance(spec, dict) and spec.get("root") == "python", "Expected bundled_python root=python")
    entry = spec.get("entrypoint", "")
    _req(isinstance(entry, str) and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", entry), "Invalid bundled adapter entrypoint")
    pk = spec.get("packages")
    _req(isinstance(pk, list) and pk and all(isinstance(p, str) and re.fullmatch(r"[A-Za-z_]\w*", p) for p in pk), "Invalid bundled top-level packages")
    _req(len(set(pk)) == len(pk) and entry.split(".")[0].split(":")[0] in pk and "fxbex" not in pk, "Invalid bundled package ownership")
    for p in pk:
        _req(f"python/{p}/__init__.py" in m["files"], f"Missing bundled package {p}")
    _req(f"python/{entry.split(':')[0].replace('.', '/')}.py" in m["files"], "Missing bundled entrypoint source")


def _weights_rules(index: dict, m: dict) -> None:
    """fxbex/package.py:74-87."""
    weights = index.get("weights")
    _req(isinstance(weights, list), "weights_index.weights must be a list")
    for w in weights:
        _req(isinstance(w, dict) and ("path" in w) != ("external_path" in w), "Each weight needs exactly one path or external_path")
        if "path" in w:
            _req(_name(w["path"]) in m["files"], f"Missing packaged weight: {w['path']}")
        else:
            _req(not m["standalone"], "Standalone packages cannot reference external weights")
            _req(isinstance(w["external_path"], str) and w["external_path"], "external_path must be a nonempty string")


def _archive_rules(zf: zipfile.ZipFile, verify_hashes: bool = True, progress=None) -> tuple:
    """fxbex/package.py:90-143 over an open archive -> (manifest, the four required JSONs, members). progress(name, size) after each hashed member."""
    members, total = {}, 0
    for info in zf.infolist():  # :95-105
        name = _name(info.filename)
        mode = info.external_attr >> 16
        _req(name not in members and not info.is_dir() and not stat.S_ISLNK(mode) and stat.S_IFMT(mode) in (0, stat.S_IFREG),
             f"Duplicate or unsupported member: {name}")
        _req(not info.flag_bits & 1, "Encrypted members are unsupported")
        total += info.file_size
        _req(total <= MAX_TOTAL, "Package exceeds total uncompressed size limit")
        members[name] = info
    for name in members:  # :106-108
        _req(not any(str(p) in members for p in PurePosixPath(name).parents if str(p) != "."), f"Member conflicts with parent file: {name}")
    _req("manifest.json" in members, "Missing required member: manifest.json")  # :109-112
    _req(members["manifest.json"].file_size <= MAX_JSON, "JSON exceeds size limit: manifest.json")
    m = _json(zf.read("manifest.json"), "manifest.json")
    _req(not (type(m.get("format_version")) is int and m["format_version"] == 2 and m.get("format") != "FXB_EX"),
         "NATIVE_FXB_REQUIRES_EXPLICIT_LOADER: this is a native FXB, not an FXB_EX package")  # :114-120
    for name in REQUIRED:  # :121-125
        _req(name in members, f"Missing required member: {name}")
        _req(members[name].file_size <= MAX_JSON, f"JSON exceeds size limit: {name}")
    _manifest_rules(m)  # :126
    _req(set(members) == {"manifest.json", *m["files"]}, "Archive members do not match manifest integrity map")  # :127-128
    for name, entry in m["files"].items():  # :129-138
        _req(members[name].file_size == entry["size"], f"Size mismatch: {name}")
        if verify_hashes:
            h = hashlib.sha256()
            with zf.open(name) as src:
                while chunk := src.read(CHUNK):
                    h.update(chunk)
            _req(h.hexdigest() == entry["sha256"], f"Checksum mismatch: {name}")
            if progress is not None:
                progress(name, entry["size"])
    _bundled_rules(m)  # :139-140
    configs = {name: _json(zf.read(name), name) for name in REQUIRED}  # :141
    _weights_rules(configs["weights_index.json"], m)  # :142
    return m, configs, members


# ---------------------------------------------------------------------------------------------------- fbxk rules
def _oc_rules(oc: dict, m: dict) -> None:
    """original_checkpoint.json: the pinned original files serve fetches."""
    _req(oc.get("repo") == m["model"]["name"], f"original_checkpoint.repo {oc.get('repo')!r} != model.name {m['model']['name']!r}")
    _req(isinstance(oc.get("revision"), str) and re.fullmatch(r"[0-9a-f]{40}", oc["revision"]) and oc["revision"] == m["model"].get("revision"),
         "original_checkpoint.revision must be the 40-hex model.revision")
    files = oc.get("files")
    _req(isinstance(files, dict) and files, "original_checkpoint.files must be a non-empty object")
    for name, e in files.items():
        _name(name)
        _req(isinstance(e, dict) and type(e.get("size")) is int and e["size"] >= 0 and isinstance(e.get("sha256"), str) and HEX64.fullmatch(e["sha256"]),
             f"original_checkpoint.files[{name}] needs size and sha256")
        _req(e.get("sha256_source") == "content", f"original_checkpoint.files[{name}]: sha256_source must be 'content' (sha256 of the file bytes)")
    for name in SNAPSHOT_FILES + (f"{TOKENIZER_DIR}/tokenizer.json",):
        _req(name in files, f"original_checkpoint.files lacks {name}")


def profile_of(configs: dict) -> str:
    """Profile of a package = its execution_plan.json "format" (PLAN_FORMATS); any other format -> PackageError."""
    fmt = configs["execution_plan.json"].get("format")
    _req(fmt in PLAN_FORMATS, f"execution_plan.format {fmt!r} is not one of {', '.join(PLAN_FORMATS)}")
    return PLAN_FORMATS[fmt]


def dyn_options(l1: bool) -> list:
    """serve_bench_options of a dyn-b4 package: backends.DYN (release 0.1) or + --lite-staging --device-reset (release 0.2)."""
    return [*backends.DYN, *(backends.DYN_L1 if l1 else ())]


def dyn_code_seal(sha_of) -> str:
    """dynamic/geometry.py verify_root (:61-72) over sha_of(name) -> sha256 of each DYN_SEAL_FILES file: sha256 of the `<sha256>  <name>` lines."""
    return hashlib.sha256("".join(f"{sha_of(n)}  {n}\n" for n in DYN_SEAL_FILES).encode()).hexdigest()


def _dyn_rules(m: dict, configs: dict, members: set, lay: dict) -> None:
    """Profile dyn-b4: marked experimental / uncertified everywhere, the fixed engine shape, and the three bindings of the compile cache: the code
    root seal (DYN_CODE_SEAL over the manifest sha256 of DYN_SEAL_FILES), the dynamic file table (execution_plan dynamic.files = exactly the members
    below the layout's dyn_glue, each with its manifest sha256) and the warm-up plan (member sha256 = execution_plan warm_up.plan_sha256; shape
    count, shapes sha256 and host action order sha256 = DYN_WARM)."""
    plan, mp, rc, files = configs["execution_plan.json"], configs["memory_plan.json"], configs["runtime_config.json"], m["files"]
    l1 = DYN_FORMATS[plan["format"]]
    got = (plan.get("engine"), plan.get("slots"), plan.get("serve_bench_options"), mp.get("slots"), mp.get("kv_pool_tokens"))
    want = (DYN_ENGINE, backends.DYN_ROWS, dyn_options(l1), backends.DYN_ROWS, backends.DYN_POOL)
    _req(got == want, f"dyn-b4: execution_plan engine / slots / serve_bench_options and memory_plan slots / kv_pool_tokens {got} != {want}")
    exp, ctx = m.get("experimental"), m["context"]
    _req(isinstance(exp, dict) and exp.get("status") == backends.DYN_STATUS and exp.get("certified") is False and plan.get("certified") is False
         and ctx.get("status") == DYN_CONTEXT_STATUS and ctx.get("cert_verdict") is None and rc.get("cert_verdict") is None,
         f"dyn-b4: the package must be marked {backends.DYN_STATUS} (manifest experimental / context.status, execution_plan certified false) and "
         "carry no certification verdict")
    _req(ctx["max_tokens"] == backends.DYN_CONTEXT == rc.get("max_context"),
         f"dyn-b4: context.max_tokens / runtime_config.max_context must be the engine's physical bound {backends.DYN_CONTEXT}")
    seal = dyn_code_seal(lambda n: files[f"{lay['code_root']}/{n}"]["sha256"])
    _req(seal == DYN_CODE_SEAL, f"dyn-b4: engine code root seal {seal} != {DYN_CODE_SEAL} (the pinned code_c98w5 files, dynamic/geometry.py; "
                                "the compile cache belongs to them)")
    dyn = plan.get("dynamic")
    table = dyn.get("files") if isinstance(dyn, dict) else None
    pre = lay["dyn_glue"] + "/"
    _req(isinstance(table, dict) and table and all(isinstance(n, str) and n.startswith(pre) for n in table),
         f"dyn-b4: execution_plan dynamic.files must list the members below {pre}")
    under = {n for n in members if n.startswith(pre)}
    diff = sorted(under ^ set(table))
    _req(not diff, f"dyn-b4: members below {pre} differ from execution_plan dynamic.files: {', '.join(diff[:4])}")
    for f in DYN_TREE_FILES_L1 if l1 else DYN_TREE_FILES:
        _req(pre + f in table, f"missing dynamic engine file {pre}{f}")
    if l1:  # the device reset loads kernels/zero_staging.py of the engine's code root (dynamic/npu_backend.py:30-39): the pinned bytes
        zs = files.get(f"{lay['code_root']}/{DYN_ZERO_STAGING}")
        _req(zs is not None and zs["sha256"] == DYN_ZERO_STAGING_SHA256,
             f"dyn-b4 (fbxk-dyn-v2): {lay['code_root']}/{DYN_ZERO_STAGING} sha256 {zs and zs['sha256']} != {DYN_ZERO_STAGING_SHA256} (the U22D reset source)")
    for n, sha in table.items():
        _req(files[n]["sha256"] == sha, f"dyn-b4: {n} sha256 {files[n]['sha256']} != execution_plan dynamic.files {sha}")
    src = backends.dyn_table_sha256({n[len(pre):]: sha for n, sha in table.items()})
    _req(dyn.get("sha256") == src, f"dyn-b4: execution_plan dynamic.sha256 {dyn.get('sha256')} != {src} (digest of dynamic.files)")
    wu = plan.get("warm_up")
    _req(isinstance(wu, dict) and wu.get("plan") == lay["warm_plan"], f"dyn-b4: execution_plan warm_up.plan must be {lay['warm_plan']}")
    _req(files[lay["warm_plan"]]["sha256"] == wu.get("plan_sha256"),
         f"dyn-b4: warm-up plan {lay['warm_plan']} sha256 {files[lay['warm_plan']]['sha256']} != execution_plan warm_up.plan_sha256 {wu.get('plan_sha256')}")
    warm = DYN_WARM_L1 if l1 else DYN_WARM
    pins = {k: wu.get(k) for k in warm}
    _req(pins == warm, f"dyn-b4: warm-up plan {pins} != {warm} (fbxk/package.py {'DYN_WARM_L1' if l1 else 'DYN_WARM'}: the (unit, shape) and host action "
                       "order the compile cache was filled with)")
    _req(isinstance(wu.get("fill_op_order_sha256"), str) and HEX64.fullmatch(wu["fill_op_order_sha256"]) and wu.get("dynamic_sha256") == src,
         "dyn-b4: execution_plan warm_up needs fill_op_order_sha256 and dynamic_sha256 = dynamic.sha256")


def _fbxk_rules(m: dict, configs: dict, members, oc: dict) -> None:
    """What fbxk serve relies on, beyond the fxbX format; per profile (profile_of: layout, engine files, t109r s2_scheduler sha, b1 plan fields,
    dyn-b4 _dyn_rules)."""
    profile = profile_of(configs)
    rt, comp = m["runtime"], m["compatibility"]
    _req(rt["adapter"] == ADAPTER, f"runtime.adapter {rt['adapter']!r} is not {ADAPTER!r}")
    _req("bundled_python" not in rt, "an fbxk package carries no fxbX bundled adapter (runtime.bundled_python)")
    _req("optimization" not in m, "an fbxk package carries no fxbX optimization receipt")
    _req(m["standalone"] is False, "an fbxk package is standalone false (the original checkpoint files are fetched at first run)")
    _req(comp.get("hardware") == "rngd" and comp.get("chips") == 2, "compatibility must be hardware rngd, chips 2")
    _req(comp.get("fusion", 8) != 8, "compatibility.fusion must not be 8: public fxbx run has to refuse the 2-chip engine (fxbex/runtime.py:75-76)")
    pk = comp.get("packages")
    _req(isinstance(pk, dict) and set(PACKAGES) <= set(pk) and all(isinstance(k, str) and isinstance(v, str) and v for k, v in pk.items()),
         f"compatibility.packages needs versions of {', '.join(PACKAGES)}")
    _req(m["model"].get("package_license") == PACKAGE_LICENSE, f"model.package_license must be {PACKAGE_LICENSE!r}")
    _req(isinstance(m.get("release_version"), str) and RELEASE_RE.fullmatch(m["release_version"]), "release_version must match " + RELEASE_RE.pattern)
    ctx = m.get("context")
    _req(isinstance(ctx, dict) and type(ctx.get("max_tokens")) is int and ctx["max_tokens"] > 0, "context.max_tokens must be a positive integer")
    rc = configs["runtime_config.json"]
    lay = rc.get("layout")
    _req(lay == LAYOUTS[profile], f"runtime_config.layout must be {LAYOUTS[profile]}")
    members = set(members)
    for k in ("code_root", "fbxk", "sdk_layout", "cache_dir"):
        _req(any(n.startswith(lay[k] + "/") for n in members), f"no member under {lay[k]}/")
    for k in ("warm_ref", "levers_env", "warm_plan"):
        _req(k not in lay or lay[k] in members, f"missing member {lay.get(k)}")
    for f in PROFILE_ENGINE_FILES[profile]:
        _req(f"{lay['code_root']}/{f}" in members, f"missing engine file {lay['code_root']}/{f}")
    for f in FBXK_FILES:
        _req(f"{lay['fbxk']}/{f}" in members, f"missing fbxk file {lay['fbxk']}/{f}")
    if profile == "t109r":
        s2 = m["files"][f"{lay['code_root']}/engine/s2_scheduler.py"]["sha256"]
        _req(s2 == scheduler.S2_SHA256, f"engine/engine/s2_scheduler.py sha256 {s2} != {scheduler.S2_SHA256} (fbxk/scheduler.py)")
    elif profile == "b1-98k":
        plan, mp = configs["execution_plan.json"], configs["memory_plan.json"]
        got = (plan.get("engine"), plan.get("slots"), plan.get("serve_bench_options"), mp.get("slots"))
        _req(got == ("b1", 1, list(backends.B1), 1), f"{profile}: execution_plan engine / slots / serve_bench_options and memory_plan slots {got} != "
                                                     f"('b1', 1, {list(backends.B1)}, 1)")
    else:
        _dyn_rules(m, configs, members, lay)
    for name in ("LICENSE", SOURCE_LICENSE, "NOTICE", "original_checkpoint.json"):
        _req(name in members, f"missing member {name}")
    _req(m["files"]["LICENSE"]["sha256"] == APACHE_SHA256, "LICENSE must be the Apache License 2.0 text (fbxk/LICENSE-APACHE-2.0.txt)")
    cv = rc.get("cert_verdict")
    _req(cv is None or cv == CERT_MEMBER and cv in members, f"runtime_config.cert_verdict must be null or the member {CERT_MEMBER}")
    dirs = rc.get("empty_dirs")
    _req(isinstance(dirs, list), "runtime_config.empty_dirs must be a list")
    for d in [*dirs, rc.get("failure_dir")]:
        _name(d)
        _req(d not in members and not any(n.startswith(d + "/") for n in members), f"{d}: a directory name that collides with a member")
    _req(all(d.startswith(lay["cache_dir"] + "/") for d in dirs), "runtime_config.empty_dirs must lie under the cache")
    _oc_rules(oc, m)
    wi = configs["weights_index.json"]["weights"]
    packed = {w["path"] for w in wi if "path" in w}
    _req(packed == {n for n in members if n.startswith(lay["sdk_layout"] + "/") and n.endswith(".safetensors")},
         "weights_index paths must be exactly the sdk_layout safetensors members")
    ext = {w["external_path"] for w in wi if "external_path" in w}
    _req(ext == {f"hf://{oc['repo']}@{oc['revision']}/{n}" for n in oc["files"] if n.endswith(".safetensors")},
         "weights_index external_path entries must be exactly the original checkpoint safetensors files")


# ---------------------------------------------------------------------------------------------------- verify / extract
def _zip_oc(zf: zipfile.ZipFile, members: dict) -> dict:
    _req("original_checkpoint.json" in members, "missing member original_checkpoint.json")
    _req(members["original_checkpoint.json"].file_size <= MAX_JSON, "JSON exceeds size limit: original_checkpoint.json")
    return _json(zf.read("original_checkpoint.json"), "original_checkpoint.json")


def verify(path: str, progress=None) -> dict:
    """Every check of fxbex/package.py _validate (sha256 of every member included) + the fbxk rules. Raises PackageError."""
    t0 = time.monotonic()
    try:
        with zipfile.ZipFile(path) as zf:
            m, configs, members = _archive_rules(zf, True, progress)
            _fbxk_rules(m, configs, members, _zip_oc(zf, members))
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError) as ex:  # fxbex/package.py:159-160
        raise PackageError(f"Unreadable archive: {ex}") from ex
    return {"path": os.path.abspath(path), "ok": True, "release_version": m["release_version"], "profile": profile_of(configs), "files": len(m["files"]),
            "bytes": sum(e["size"] for e in m["files"].values()), "hashes_verified": True, "seconds": round(time.monotonic() - t0, 3),
            "max_rss_kib": _max_rss_kib()}


def package_profile(path: str) -> str:
    """Profile of a package file from its execution_plan.json alone (serve --package checks it before a long extract)."""
    try:
        with zipfile.ZipFile(path) as zf:
            info = zf.getinfo("execution_plan.json")
            _req(info.file_size <= MAX_JSON, "JSON exceeds size limit: execution_plan.json")
            return profile_of({"execution_plan.json": _json(zf.read(info), "execution_plan.json")})
    except KeyError as ex:
        raise PackageError("missing member execution_plan.json") from ex
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError) as ex:
        raise PackageError(f"Unreadable archive: {ex}") from ex


def extract(path: str, dest: str, log=lambda msg: None) -> dict:
    """Extract into the NEW directory dest (refused if it exists), streaming; every member's sha256 checked while written. The receipt file is
    written last: a directory without it (an extraction that stopped) is refused by serve. Nothing is deleted on failure."""
    dest = os.path.abspath(dest)
    _req(not os.path.lexists(dest), f"{dest} exists (extract needs a new directory)")
    t0 = time.monotonic()
    try:
        with zipfile.ZipFile(path) as zf:
            m, configs, members = _archive_rules(zf, verify_hashes=False)  # structure + manifest first (fxbex/package.py:176); hashes below
            _fbxk_rules(m, configs, members, _zip_oc(zf, members))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            os.mkdir(dest)
            done, total, step = 0, sum(i.file_size for i in members.values()), 1 << 33
            for info in zf.infolist():
                target = os.path.join(dest, *info.filename.split("/"))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                h, n = hashlib.sha256(), 0
                with zf.open(info) as src, open(target, "xb") as out:
                    while chunk := src.read(CHUNK):
                        out.write(chunk)
                        h.update(chunk)
                        n += len(chunk)
                _req(n == info.file_size, f"Size mismatch: {info.filename}")
                if info.filename != "manifest.json":
                    _req(h.hexdigest() == m["files"][info.filename]["sha256"], f"Checksum mismatch: {info.filename}")
                if (done + n) // step != done // step:
                    log(f"extract {(done + n) / 1e9:.1f}/{total / 1e9:.1f} GB {time.monotonic() - t0:.0f} s")
                done += n
            for d in configs["runtime_config.json"]["empty_dirs"]:
                os.makedirs(os.path.join(dest, *d.split("/")), exist_ok=False)
            man = zf.read("manifest.json")
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as ex:
        raise PackageError(f"Unreadable archive: {ex}") from ex
    receipt = {"format": "fbxk_extract_v1", "package": os.path.abspath(path), "package_bytes": os.path.getsize(path),
               "manifest_sha256": hashlib.sha256(man).hexdigest(), "release_version": m["release_version"], "files": len(m["files"]), "bytes": done,
               "empty_dirs": len(configs["runtime_config.json"]["empty_dirs"]), "seconds": round(time.monotonic() - t0, 3),
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "max_rss_kib": _max_rss_kib()}
    with open(os.path.join(dest, RECEIPT), "x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1)
    log(f"extracted {receipt['files']} files, {done / 1e9:.2f} GB into {dest} in {receipt['seconds']:.0f} s (sha256 of every member checked)")
    return receipt


def _read_small(root: str, name: str) -> bytes:
    p = os.path.join(root, *name.split("/"))
    _req(os.path.getsize(p) <= MAX_JSON, f"JSON exceeds size limit: {name}")
    with open(p, "rb") as f:
        return f.read()


def check_extracted(root: str) -> tuple:
    """An extracted package directory: receipt present and naming this manifest, the fxbX manifest / weights rules, every member present as a regular
    file of its manifest size (sha256 was checked by extract; not re-read here), the fbxk rules. -> (manifest, configs, original_checkpoint, receipt)."""
    root = os.path.abspath(root)
    try:
        man = _read_small(root, "manifest.json")
        with open(os.path.join(root, RECEIPT), encoding="utf-8") as f:
            receipt = json.load(f)
    except OSError as ex:
        raise PackageError(f"{root}: not an extracted fbxk package ({ex}); extract a .fbxk with `python -m fbxk extract` or --extract-to") from ex
    _req(receipt.get("manifest_sha256") == hashlib.sha256(man).hexdigest(), f"{root}: manifest.json differs from the one extracted ({RECEIPT})")
    m = _json(man, "manifest.json")
    _manifest_rules(m)
    _bundled_rules(m)
    for name, e in m["files"].items():
        try:
            st = os.stat(os.path.join(root, *name.split("/")), follow_symlinks=False)
        except OSError as ex:
            raise PackageError(f"{root}: member {name} missing ({ex})") from ex
        _req(stat.S_ISREG(st.st_mode) and st.st_size == e["size"], f"{root}: member {name} is not a regular file of {e['size']} bytes")
    configs = {n: _json(_read_small(root, n), n) for n in REQUIRED}
    _weights_rules(configs["weights_index.json"], m)
    _req("original_checkpoint.json" in m["files"], "missing member original_checkpoint.json")
    oc = _json(_read_small(root, "original_checkpoint.json"), "original_checkpoint.json")
    _fbxk_rules(m, configs, {"manifest.json", *m["files"]}, oc)
    for d in configs["runtime_config.json"]["empty_dirs"]:
        _req(os.path.isdir(os.path.join(root, *d.split("/"))), f"{root}: directory {d} missing")
    return m, configs, oc, receipt


# ---------------------------------------------------------------------------------------------------- original checkpoint
def _sha256_file(path: str) -> str:
    h, buf = hashlib.sha256(), bytearray(CHUNK)
    mv = memoryview(buf)
    with _open_src(path) as f:
        while n := f.readinto(buf):
            h.update(mv[:n])
    return h.hexdigest()


def _file_entry(path: str) -> dict:
    """size + content sha256 of a snapshot file (always hashed); hf_blob_name = the HF cache blob the snapshot entry links to, kept for reference only
    (huggingface_hub blob names are not content hashes)."""
    real = os.path.realpath(path)
    _req(os.path.isfile(real), f"{path}: not a file")
    e = {"size": os.path.getsize(real), "sha256": _sha256_file(real), "sha256_source": "content"}
    if real != os.path.abspath(path):
        e["hf_blob_name"] = os.path.basename(real)
    return e


def snapshot_files(snapshot: str) -> dict:
    """The original files the engine reads (module docstring), from a local snapshot of the pinned revision -> {name: {size, sha256, sha256_source}}."""
    with open(os.path.join(snapshot, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    shards = sorted({wm[k] for k in wm if k.startswith(NGRAM_PREFIX)})
    _req(shards, f"{snapshot}: no {NGRAM_PREFIX}* tensor in model.safetensors.index.json")
    tok = []
    for dp, dn, fn in os.walk(os.path.join(snapshot, TOKENIZER_DIR)):
        dn.sort()
        tok += [os.path.relpath(os.path.join(dp, x), snapshot).replace(os.sep, "/") for x in sorted(fn)]
    _req(f"{TOKENIZER_DIR}/tokenizer.json" in tok, f"{snapshot}: {TOKENIZER_DIR}/tokenizer.json missing")
    return {n: _file_entry(os.path.join(snapshot, *n.split("/"))) for n in (*SNAPSHOT_FILES, *tok, *shards)}


def check_snapshot(snap: str, oc: dict) -> dict:
    """Every original_checkpoint file under snap: size, then content sha256 (every file hashed; a mismatch refuses)."""
    t0, hashed, nbytes = time.monotonic(), 0, 0
    for name, e in sorted(oc["files"].items()):
        p = os.path.join(snap, *name.split("/"))
        real = os.path.realpath(p)
        _req(os.path.isfile(real), f"original checkpoint file {name} missing under {snap}")
        size = os.path.getsize(real)
        _req(size == e["size"], f"original checkpoint file {name}: {size} bytes, expected {e['size']}")
        _req(_sha256_file(real) == e["sha256"], f"original checkpoint file {name}: sha256 differs from original_checkpoint.json")
        nbytes += size
        hashed += 1
    return {"dir": snap, "files": len(oc["files"]), "bytes": nbytes, "sha256_hashed": hashed, "seconds": round(time.monotonic() - t0, 3)}


def resolve_snapshot(oc: dict, download=None, log=lambda msg: None) -> tuple:
    """huggingface_hub.snapshot_download(repo, revision, allow_patterns = the listed files): HF_HOME / HF_HUB_CACHE and HF_HUB_OFFLINE as the user set
    them (read by huggingface_hub at import, before cli.serve sets HF_HUB_OFFLINE=1 for the engine). -> (snapshot dir, check record)."""
    names = sorted(oc["files"])
    if download is None:
        from huggingface_hub import snapshot_download as download  # noqa: PLC0415 - only for --package; imports neither torch nor furiosa
    log(f"original checkpoint {oc['repo']}@{oc['revision'][:12]}: {len(names)} files, {sum(e['size'] for e in oc['files'].values()) / 1e9:.1f} GB "
        f"(HF_HOME={os.environ.get('HF_HOME', '~/.cache/huggingface')}, HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE', '0')})")
    try:
        snap = download(oc["repo"], revision=oc["revision"], allow_patterns=names)
    except Exception as ex:  # noqa: BLE001 - network / cache errors of huggingface_hub: a setup error
        raise PackageError(f"original checkpoint {oc['repo']}@{oc['revision']}: {type(ex).__name__}: {ex}") from ex
    rec = check_snapshot(snap, oc)
    log(f"original checkpoint at {snap}: {rec['files']} files, {rec['bytes'] / 1e9:.1f} GB, size + content sha256 checked in {rec['seconds']} s")
    return snap, rec


def version_mismatches(comp: dict) -> dict:
    """{package: (manifest version, installed version or None)} for every compatibility.packages entry that differs here."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    out = {}
    for name, want in comp.get("packages", {}).items():
        try:
            have = version(name)
        except PackageNotFoundError:
            have = None
        if have != want:
            out[name] = (want, have)
    return out


def detect_packages(overrides: dict | None = None) -> dict:
    """Installed versions of PACKAGES (+ OPTIONAL_PACKAGES when installed); overrides win. A required one missing -> PackageError."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    out = {}
    for name in (*PACKAGES, *OPTIONAL_PACKAGES):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    out.update(overrides or {})
    missing = [p for p in PACKAGES if p not in out]
    _req(not missing, f"versions unknown for {', '.join(missing)} (install them or pass NAME=VERSION)")
    return out


def _given(argv, opt: str) -> bool:
    return any(x == opt or x.startswith(opt + "=") for x in argv)


def serve_args(package: str, extract_to: str | None, argv, log=lambda msg: None, download=None, profile: str | None = None) -> tuple:
    """`fbxk serve --package`: package file + extract_to (a new directory, extracted first) or an extracted directory. -> (argv with the package's
    engine options in front of the user's, info). An option the user gives (spelled in full: --code-root X or --code-root=X) is not filled; the
    snapshot is resolved only when --snapshot is not given. info["profile"] = the package's profile (profile_of); profile (the user's --profile, None =
    not given) different from it -> PackageError, for a package file before the extract. t109r fills --code-root --batch-engine-a --sdk-layout
    --cache-dir --warm-ref --levers-env --failure-dir; b1-98k the same without --batch-engine-a and --warm-ref (serve_bench refuses them for b1);
    dyn-b4 as b1-98k plus --dyn-glue --warm-plan (backends.engine_args_dyn)."""

    def same_profile(have: str) -> None:
        _req(profile is None or profile == have, f"--profile {profile}: the package {package} holds profile {have} (execution_plan.json format)")

    extracted_now = None
    if os.path.isfile(package):
        _req(extract_to, f"--package {package} is a file: give --extract-to NEW_DIR (the extracted package needs about "
                         f"{os.path.getsize(package) / 1e9:.0f} GB)")
        same_profile(package_profile(package))
        extracted_now = extract(package, extract_to, log)
        root = extract_to
    else:
        _req(os.path.isdir(package), f"--package {package}: no such file or directory")
        _req(not extract_to, "--extract-to is only for a package file")
        root = package
    root = os.path.abspath(root)
    m, configs, oc, receipt = check_extracted(root)
    prof = profile_of(configs)
    same_profile(prof)
    rc = configs["runtime_config.json"]
    lay = rc["layout"]

    def p(rel):
        return os.path.join(root, *rel.split("/"))

    code = p(lay["code_root"])
    t109r = prof == "t109r"
    opts = {"--code-root": code, "--batch-engine-a": os.path.join(code, "engine", "batch_engine_a.py") if t109r else None, "--sdk-layout": p(lay["sdk_layout"]),
            "--cache-dir": p(lay["cache_dir"]), "--warm-ref": p(lay["warm_ref"]) if t109r else None, "--levers-env": p(lay["levers_env"]),
            "--failure-dir": p(rc["failure_dir"]), "--dyn-glue": p(lay["dyn_glue"]) if "dyn_glue" in lay else None,
            "--warm-plan": p(lay["warm_plan"]) if "warm_plan" in lay else None}
    opts = {o: v for o, v in opts.items() if v is not None}
    flags = [o for o in backends.DYN_L1 if DYN_FORMATS.get(configs["execution_plan.json"].get("format"))]  # release 0.2: both engine options
    given = sorted(o for o in (*opts, "--snapshot") if _given(argv, o))
    snap_rec = None
    if "--snapshot" not in given:
        opts["--snapshot"], snap_rec = resolve_snapshot(oc, download, log)
    filled = {o: v for o, v in opts.items() if o not in given}
    log(f"package {root}: release {m['release_version']}, profile {prof}, fbxk {os.path.dirname(os.path.abspath(__file__))}; options from the package: "
        f"{' '.join(filled)}; given by the user: {' '.join(given) or '-'}")
    cert = p(rc["cert_verdict"]) if rc.get("cert_verdict") else None
    info = {"profile": prof, "bench_dir": os.path.join(code, "bench"), "compatibility": m["compatibility"], "cert_verdict": cert,
            "context_max_tokens": m["context"]["max_tokens"],
            "record": {"root": root, "release_version": m["release_version"], "profile": prof, "manifest_sha256": receipt["manifest_sha256"],
                       "fbxk": os.path.dirname(os.path.abspath(__file__)), "filled": filled, "given": given, "snapshot_check": snap_rec,
                       "extracted_now": extracted_now, "cert_verdict": cert, "context": m["context"]}}
    return [x for o, v in filled.items() for x in (o, v)] + [f for f in flags if not _given(argv, f)] + list(argv), info


# ---------------------------------------------------------------------------------------------------- build
def _tree(root: str, prefix: str, skip_code: bool = False) -> tuple:
    """Regular files under root as (member name, path), sorted; empty directories as member-style names. Symlinks / special files -> PackageError."""
    _req(os.path.isdir(root), f"{root}: not a directory")
    files, empty = [], []
    for dp, dn, fn in os.walk(root):
        if skip_code:
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            fn = [f for f in fn if not f.endswith(SKIP_SUFFIXES)]
        dn.sort()
        rel = os.path.relpath(dp, root).replace(os.sep, "/")
        base = prefix if rel == "." else f"{prefix}/{rel}"
        for d in dn:
            _req(not os.path.islink(os.path.join(dp, d)), f"{os.path.join(dp, d)}: symbolic link (not packaged)")
        for f in sorted(fn):
            path = os.path.join(dp, f)
            st = os.lstat(path)
            _req(stat.S_ISREG(st.st_mode), f"{path}: not a regular file (symlinks and special files are not packaged)")
            files.append((_name(f"{base}/{f}"), path))
        if not skip_code and not dn and not fn and rel != ".":
            empty.append(_name(base))
    return files, empty


def _state_int(engine_code: str, name: str) -> int:
    """An integer constant of the sealed <engine_code>/engine/state.py (read, not imported, not changed)."""
    with open(os.path.join(engine_code, "engine", "state.py"), encoding="utf-8") as f:
        mt = re.search(rf"^{name}\s*=\s*(\d+)", f.read(), re.M)
    _req(mt, f"{engine_code}/engine/state.py: no {name}")
    return int(mt.group(1))


def _certified(engine_code: str, cert_verdict: str | None, warm_ref: str, levers_env: str) -> dict:
    """context.max_tokens of the package: backends.cert_limit of the verdict against what the package will run (engine / kernels files of engine_code,
    the fixed T109R fields, the lever file, the fill's warm-up op order, which a server started on the package must reproduce). Base (no verdict, a
    mismatch) = the engine's CERTIFIED_MAX_TOKENS, read from the sealed state.py (not imported, not changed)."""
    obs = backends.cert_observed(engine_code, backends.T109R_FIELDS, backends._sha256(levers_env), backends.fill_op_order_sha256(warm_ref))
    return backends.cert_limit(cert_verdict, obs, _state_int(engine_code, "CERTIFIED_MAX_TOKENS"))


def _certified_b1(engine_code: str, cert_verdict: str | None, levers_env: str) -> dict:
    """context.max_tokens of a b1-98k package: backends.cert_limit_b1 (the function build_b1 runs at startup) of the verdict against what the package
    will run: engine/ + kernels/ table and CAPACITY.json of engine_code, the lever file, KV rows state.NB - 1 (build_b1 cap). Base = the engine's
    CERTIFIED_MAX_TOKENS. NB / CERTIFIED_MAX_TOKENS read from the sealed state.py (not imported)."""
    obs = backends.b1_observed(engine_code, backends._sha256(levers_env), _state_int(engine_code, "NB") - 1)
    return backends.cert_limit_b1(cert_verdict, obs, _state_int(engine_code, "CERTIFIED_MAX_TOKENS"))


def _dyn_plan(engine_code: str, dyn_glue: str, warm_ref: str, l1: bool = False) -> tuple:
    """dyn-b4, before anything is written: the code root is the pinned one (DYN_CODE_SEAL), the warm-up plan of the code to pack (backends.dyn_plan:
    the TASK-158 modules of dyn_glue + engine_code, imported here; no SDK) equals DYN_WARM, and warm_ref (the fill process's warm-up record,
    backends.dyn_fill_ref) shows a complete, clean fill of exactly that plan. l1 (release 0.2): the plan has the reset programs (DYN_WARM_L1) and the
    code root holds the pinned kernels/zero_staging.py. -> (plan document without its source table, code seal)."""
    lack = [f for f in ENGINE_FILES_DYN if not os.path.isfile(os.path.join(engine_code, *f.split("/")))]
    _req(not lack, f"{engine_code}: engine files of profile dyn-b4 missing: {', '.join(lack)}")
    seal = dyn_code_seal(lambda n: _sha256_file(os.path.join(engine_code, *n.split("/"))))
    _req(seal == DYN_CODE_SEAL, f"{engine_code}: code root seal {seal} != {DYN_CODE_SEAL} (profile dyn-b4 packs the pinned code_c98w5 only)")
    if l1:
        zs = os.path.join(engine_code, *DYN_ZERO_STAGING.split("/"))
        _req(os.path.isfile(zs) and _sha256_file(zs) == DYN_ZERO_STAGING_SHA256,
             f"{engine_code}: {DYN_ZERO_STAGING} missing or not the pinned U22D source {DYN_ZERO_STAGING_SHA256} (release 0.2 device reset)")
    try:
        doc = backends.dyn_plan(dyn_glue, engine_code, l1)
        fill = backends.dyn_fill_ref(warm_ref)
    except (OSError, ValueError, ImportError) as ex:
        raise PackageError(f"profile dyn-b4 warm-up plan ({dyn_glue}, {warm_ref}): {type(ex).__name__}: {ex}") from ex
    warm = DYN_WARM_L1 if l1 else DYN_WARM
    pins = {k: doc[k] for k in warm}
    _req(pins == warm, f"warm-up plan of {dyn_glue} + {engine_code} {pins} != {warm} (fbxk/package.py {'DYN_WARM_L1' if l1 else 'DYN_WARM'})")
    bad = backends.dyn_fill_problems(doc, fill)
    _req(not bad, f"{warm_ref}: not a complete fill of the warm-up plan: {'; '.join(bad)}")
    doc["fill"] = {k: fill[k] for k in ("file", "sha256", "op_order_sha256", "op_order_len")} | {
        "called": len(fill["called"]), "rule": "a server on this package must show the same SDK op order after its warm-up (FAIL-069, DEC-092)"}
    return doc, seal


def _notice(release: str, model: str, revision: str, holder: str, contributors: list, packages: dict) -> str:
    sdk = ", ".join(f"{p} {packages[p]}" for p in SDK_PACKAGES if p in packages)
    return (f"fbxk package {release}: {model} served on 2 FuriosaAI RNGD chips by fbxk.\n\n"
            f"Copyright {time.gmtime().tm_year} {holder}\n" + (f"Contributors: {', '.join(contributors)}\n" if contributors else "") +
            "The fbxk server code (fbxk/) and the engine code (engine/) are licensed under the Apache License, Version 2.0 (LICENSE), "
            "except four SDK-derived kernel files at engine/kernels/{bf16_variants,attention,sdk_units,hc}.py, which are original or "
            "derivative code of the FuriosaAI SDK and are NOT covered by the Apache License of this package.\n\n"
            f"Model: derived from {model} (Apache-2.0), revision {revision}, https://huggingface.co/{model}. The license file of that repository, "
            f"with its copyright notice, is shipped unchanged as {SOURCE_LICENSE}.\n"
            "Changes: the checkpoint tensors were re-laid out for the two-chip RNGD kernels (weights/sdk_layout: per layer and per chip safetensors; "
            "chip split and reshape of the stored values, FP8 block scales F32 -> BF16 checked exact, vision tensors and n-gram shards left out; "
            "engine/layout/convert_sdk_layout.py).\n"
            "Not included: the n-gram embedding table, config, generation config and tokenizer-compat files; they are downloaded from the original "
            "repository at the pinned revision on first use (original_checkpoint.json).\n\n"
            f"Compiled programs: cache/ is a furiosa compile cache, the output of compiling the engine code with the FuriosaAI SDK ({sdk}). "
            "The FuriosaAI SDK is under a proprietary (non open source) FuriosaAI license; it is not included in this package, must be installed "
            "separately to run it, and is not covered by the Apache License of this package. The four SDK-derived kernel files named above are "
            "likewise FuriosaAI SDK code and are not covered by the Apache License of this package.\n\n"
            "Package format: FXB_EX schema 1 as defined by fxbX (https://github.com/smallstep-zzz/fxbX, Apache-2.0, commit "
            "5fd88706b5c4522b8664729548c52e94f1ddf80c). fbxk/package.py re-implements its archive rules (fxbex/package.py, bundled.py, "
            "optimization.py); no fxbX code is shipped or run by this package.\n\n"
            f"LICENSE: the Apache License 2.0 text. {SOURCE_LICENSE}: the license of the original model repository.\n")


def _zinfo(name: str, size: int) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(_name(name), ZIP_DATE)
    zi.compress_type = zipfile.ZIP_STORED
    zi.create_system = 3
    zi.external_attr = FILE_ATTR
    zi.file_size = size  # zip64 header when size * 1.05 > ZIP64_LIMIT (zipfile._open_to_write)
    return zi


class _Writer:
    """Members into one open archive; files[name] = {sha256, size} of what was written."""

    def __init__(self, zf: zipfile.ZipFile, total: int, log):
        self.zf, self.total, self.log = zf, total, log
        self.files: dict = {}
        self.done, self.t0, self.step = 0, time.monotonic(), 1 << 33
        self.buf = bytearray(CHUNK)
        self.mv = memoryview(self.buf)

    def file(self, name: str, path: str) -> None:
        h, n = hashlib.sha256(), 0
        with _open_src(path) as f:
            size = os.fstat(f.fileno()).st_size
            with self.zf.open(_zinfo(name, size), "w") as w:
                while k := f.readinto(self.buf):
                    piece = self.mv[:k]
                    h.update(piece)
                    w.write(piece)
                    n += k
            _req(n == size == os.fstat(f.fileno()).st_size, f"{path} changed while it was packed")
        self.files[name] = {"sha256": h.hexdigest(), "size": n}
        if (self.done + n) // self.step != self.done // self.step:
            self.log(f"pack {(self.done + n) / 1e9:.1f}/{self.total / 1e9:.1f} GB {len(self.files)} members {time.monotonic() - self.t0:.0f} s")
        self.done += n

    def data(self, name: str, data: bytes) -> None:
        self.zf.writestr(_zinfo(name, len(data)), data)
        self.files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def _dump(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def build(out_path: str, *, engine_code: str, fbxk_src: str, sdk_layout: str, cache_dir: str, levers_env: str, release: str, snapshot: str,
          source_license_file: str, copyright_holder: str, packages: dict, warm_ref: str | None = None, profile: str = "t109r", contributors: tuple = (),
          model_name: str = MODEL, revision: str = REVISION, cert_verdict: str | None = None, dyn_glue: str | None = None,
          dyn_l1: bool = False, log=lambda msg: None) -> dict:
    """Write the package OUT (never replaces an existing file). snapshot = a local copy of the original repository at `revision` (HF cache snapshot
    dir), read for original_checkpoint.json only. fbxk_src = the directory holding the fbxk Python package. packages = compatibility.packages.
    source_license_file = the original model repository's LICENSE (shipped as LICENSE.Qwen4); copyright_holder = NOTICE copyright of fbxk / engine code;
    contributors = names written as given on a NOTICE "Contributors:" line and in manifest model.contributors (optional). profile t109r (default)
    needs warm_ref (the fill's bench.jsonl); b1-98k takes none (module docstring, Profiles). dyn-b4 (experimental, uncertified): engine_code = the
    pinned code_c98w5, dyn_glue = the directory of g3_dynamic.py / warm_dynamic.py (a TASK-158 revision bundle, or the repository's
    handoff/serving/task158), warm_ref = the warm-up record of the process that filled cache_dir (backends.dyn_fill_ref), no cert_verdict.
    dyn_l1 (dyn-b4 only): release 0.2 = format fbxk-dyn-v2, lite staging + device reset (module docstring); its fill must have run with both."""
    t0 = time.monotonic()
    out_path = os.path.abspath(out_path)
    partial = out_path + ".partial"
    _req(not os.path.lexists(out_path), f"{out_path} exists (a package is never replaced)")
    _req(not os.path.lexists(partial), f"{partial} exists (left by an earlier build; remove it first)")
    _req(RELEASE_RE.fullmatch(release or ""), f"release {release!r} must match {RELEASE_RE.pattern}")
    _req(re.fullmatch(r"[0-9a-f]{40}", revision), "revision must be a 40-hex commit")
    _req(set(PACKAGES) <= set(packages), f"packages needs {', '.join(PACKAGES)}")
    _req(isinstance(copyright_holder, str) and copyright_holder.strip(), "copyright_holder is required (NOTICE copyright of the fbxk and engine code)")
    contributors = list(contributors)
    _req(all(isinstance(c, str) and c.strip() for c in contributors), "contributors: every name must be a non-blank string")
    _req(_sha256_file(APACHE_LICENSE) == APACHE_SHA256, f"{APACHE_LICENSE}: not the Apache License 2.0 text")
    _req(profile in PROFILES, f"profile {profile!r} is not one of {', '.join(PROFILES)}")
    b1, dyn = profile == "b1-98k", profile == "dyn-b4"
    lay = LAYOUTS[profile]
    _req(dyn or dyn_glue is None, f"dyn_glue is an option of profile dyn-b4, not of {profile}")
    _req(dyn or not dyn_l1, f"dyn_l1 is an option of profile dyn-b4, not of {profile}")
    dyn_files = []
    if dyn:
        _req(warm_ref and dyn_glue, "profile dyn-b4 needs dyn_glue (the directory of g3_dynamic.py / warm_dynamic.py) and warm_ref (the warm-up record "
                                    "of the process that filled the compile cache)")
        _req(cert_verdict is None, f"profile dyn-b4 is {backends.DYN_STATUS}: it takes no cert_verdict")
        dyn_doc, dyn_seal = _dyn_plan(engine_code, dyn_glue, warm_ref, dyn_l1)
        dyn_files = [(f"{lay['dyn_glue']}/{n}", p) for n, p in backends.dyn_source_files(dyn_glue, dyn_l1)]
    elif b1:
        _req(warm_ref is None, "profile b1-98k has no warm-up reference (warm_ref): its startup warm-up is backends.b1_warmup_plan")
        lack = [f for f in ENGINE_FILES_B1 if not os.path.isfile(os.path.join(engine_code, *f.split("/")))]
        _req(not lack, f"{engine_code}: engine files of profile b1-98k missing: {', '.join(lack)}")
    else:
        _req(warm_ref, "profile t109r needs warm_ref (bench.jsonl of the fill process)")
        scheduler.check_sha(os.path.join(engine_code, "engine", "s2_scheduler.py"), PackageError)
    groups = [_tree(engine_code, lay["code_root"], skip_code=True), _tree(os.path.join(fbxk_src, "fbxk"), lay["fbxk"], skip_code=True),
              _tree(sdk_layout, lay["sdk_layout"]), _tree(cache_dir, lay["cache_dir"])]
    singles = [("LICENSE", APACHE_LICENSE), (SOURCE_LICENSE, source_license_file)] + ([] if b1 or dyn else [(lay["warm_ref"], warm_ref)]) + [
        (lay["levers_env"], levers_env)] + ([(CERT_MEMBER, cert_verdict)] if cert_verdict else [])
    for _, p in singles:
        _req(os.path.isfile(p), f"{p}: not a file")
    files = [x for g in groups for x in g[0]] + dyn_files + [(n, os.path.realpath(p)) for n, p in singles]
    empty = groups[3][1]
    for g in groups[2:3]:
        _req(not g[1], f"empty directories {g[1][:3]} in the sdk layout: not representable in the archive")
    names = [n for n, _ in files]
    _req(len(set(names)) == len(names), "duplicate member names")
    total = sum(os.path.getsize(p) for _, p in files)
    _req(total + MAX_JSON <= MAX_TOTAL, f"{total / 1e9:.1f} GB of files: over the {MAX_TOTAL / 2**30:.0f} GiB FXB_EX total (fxbex/package.py:11)")
    oc_files = snapshot_files(snapshot)
    oc = {"repo": model_name, "revision": revision, "files": oc_files, "bytes": sum(e["size"] for e in oc_files.values()),
          "source": "local snapshot of the pinned revision; sha256 = content sha256 of every file, hashed at build (hf_blob_name: the HF cache blob "
                    "the snapshot entry links to, not a content hash)",
          "used_by": {"config.json": "engine.py:1027 Qwen4MoeConfig", "generation_config.json": "stop ids (chat.py:274)",
                      "model.safetensors.index.json": "ngram_host.py:122", TOKENIZER_DIR + "/": "tokenizer (chat.py:273)",
                      "model-*.safetensors": f"n-gram table and PLE buffers ({NGRAM_PREFIX}*, ngram_host.py:122-158)"}}
    if dyn:
        cert = {"limit": backends.DYN_CONTEXT, "sha256": None, "classes": None, "mismatch": [],
                "reason": f"physical KV bound per request of the dynamic B4 engine; {backends.DYN_STATUS}: no certification"}
    else:
        cert = _certified_b1(engine_code, cert_verdict, levers_env) if b1 else _certified(engine_code, cert_verdict, warm_ref, levers_env)
    max_tokens = cert["limit"]
    log(f"context limit {max_tokens} (prompt + max_tokens): {cert['reason']}")
    if dyn:
        plan = {"format": "fbxk-dyn-v2" if dyn_l1 else "fbxk-dyn-v1", "engine": DYN_ENGINE, "status": backends.DYN_STATUS, "certified": False,
                "schedule": "S2 continuous batching, FIFO admission, k 1 (dynamic/batch.py DynamicScheduler); the queue head waits while the pool has "
                            "no contiguous room for its prompt + max_tokens",
                "slots": backends.DYN_ROWS, "serve_bench_options": dyn_options(dyn_l1), "code_root": lay["code_root"],
                "bench": f"{lay['code_root']}/bench/serve_bench.py",
                "kv": {"rows": backends.DYN_ROWS, "per_request_tokens": backends.DYN_CONTEXT, "pool_tokens": backends.DYN_POOL,
                       "reservation": "prompt + max_tokens per request, contiguous, first fit (dynamic/kv_pool.py)"},
                "code_seal": {"files": list(DYN_SEAL_FILES), "sha256": dyn_seal},
                "programs": f"furiosa compile cache {lay['cache_dir']}/ opened with ensure=True: a cache miss fails, nothing is compiled at run time"}
    elif b1:
        plan = {"format": "fbxk-b1-v1", "engine": "b1", "schedule": "FIFO, one request at a time (fbxk backends.B1Scheduler)", "slots": 1,
                "serve_bench_options": list(backends.B1), "code_root": lay["code_root"], "bench": f"{lay['code_root']}/bench/serve_bench.py",
                "capacity": {"path": f"{lay['code_root']}/CAPACITY.json", "kv_rows": _state_int(engine_code, "NB") - 1},
                "programs": f"furiosa compile cache {lay['cache_dir']}/ opened with ensure=True: a cache miss fails, nothing is compiled at run time",
                "warm_up": "backends.b1_warmup_plan (every prefill bucket at chunk 0 / later chunks, dense + sparse decode); a cache miss or an enumerated "
                           "(unit, shape) not completed stops the startup"}
    else:
        plan = {"format": "fbxk-t109r-v1", "engine": "batchA", "schedule": "S2", "slots": 4, "k": 1, "serve_bench_options": list(backends.T109R),
                "code_root": LAYOUT["code_root"], "bench": f"{LAYOUT['code_root']}/bench/serve_bench.py",
                "batch_engine_a": f"{LAYOUT['code_root']}/engine/batch_engine_a.py",
                "s2_scheduler": {"path": f"{LAYOUT['code_root']}/engine/s2_scheduler.py", "sha256": scheduler.S2_SHA256},
                "programs": f"furiosa compile cache {LAYOUT['cache_dir']}/ opened with ensure=True: a cache miss fails, nothing is compiled at run time",
                "warm_up": f"warmup_a.warmup; op order must equal {LAYOUT['warm_ref']} (serve_bench.py:1252-1270)"}
    weights = [{"path": n} for n, _ in files if n.startswith(lay["sdk_layout"] + "/") and n.endswith(".safetensors")]
    weights += [{"external_path": f"hf://{model_name}@{revision}/{n}", "role": "original checkpoint file, fetched at first run"}
                for n in sorted(oc_files) if n.endswith(".safetensors")]
    log(f"pack {len(files)} files {total / 1e9:.2f} GB -> {out_path} (original checkpoint: {len(oc_files)} files {oc['bytes'] / 1e9:.1f} GB, not packaged)")
    try:
        with open(partial, "xb") as f:
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                w = _Writer(zf, total, log)
                for n, p in files:
                    w.file(n, p)
                notice = _notice(release, model_name, revision, copyright_holder.strip(), contributors, packages)
                memory = {"allocator": "SDK", "chips": 2, "mesh": "set_multi_chip(2) (engine.py:213)", "slots": plan["slots"],
                          "device_state": "allocated by the engine at load", "kv_positions_certified": max_tokens}
                runtime = {
                    "format": "fbxk-runtime-v1", "task": "chat", "max_context": max_tokens, "compiler_policy": "compile-cache-ensure (a miss fails)",
                    "layout": lay, "empty_dirs": empty, "failure_dir": FAILURE_DIR, "cert_verdict": CERT_MEMBER if cert_verdict else None,
                    "environment": {"FURIOSA_TORCH_PROFILE": "warn, set before python starts", "HF_HUB_OFFLINE": "1 for the engine (set by fbxk serve)",
                                    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}}
                if dyn:  # the files just written: the dynamic table (member sha256), then the warm-up plan that names it
                    pre = lay["dyn_glue"] + "/"
                    table = {n: w.files[n]["sha256"] for n, _ in dyn_files}
                    src = backends.dyn_table_sha256({n[len(pre):]: s for n, s in table.items()})
                    dyn_doc["source"] = {"root": lay["dyn_glue"], "files": {n[len(pre):]: s for n, s in table.items()}, "sha256": src}
                    w.data(lay["warm_plan"], _dump(dyn_doc))
                    plan["dynamic"] = {"root": lay["dyn_glue"], "files": table, "sha256": src}
                    plan["warm_up"] = {"plan": lay["warm_plan"], "plan_sha256": w.files[lay["warm_plan"]]["sha256"], **{k: dyn_doc[k] for k in (DYN_WARM_L1 if dyn_l1 else DYN_WARM)},
                                       "fill_op_order_sha256": dyn_doc["fill"]["op_order_sha256"], "dynamic_sha256": src,
                                       "rule": "warm_dynamic.warmup right after the load; a compile cache miss, a planned (unit, shape) not completed "
                                               "or an SDK op order other than the fill process's stops the startup (backends.dyn_warmup)"}
                    notice += (f"\n{backends.DYN_STATUS.upper()}: this package runs the dynamic-KV B4 engine of TASK-158 ({lay['dyn_glue']}/). It carries no "
                               "certification; the public 32K (t109r) and 98K (b1-98k) certifications do not apply to it.\n")
                    del memory["kv_positions_certified"]
                    memory |= {"certified": False, "kv_positions_per_request": backends.DYN_CONTEXT, "kv_pool_tokens": backends.DYN_POOL,
                               "kv_reservation": "prompt + max_tokens of every open request, reserved in the pool at admission"}
                    runtime |= {"experimental": True, "certified": False}
                    runtime["environment"] |= backends.DYN_ENV
                w.data("NOTICE", notice.encode("utf-8"))
                w.data("original_checkpoint.json", _dump(oc))
                w.data("execution_plan.json", _dump(plan))
                w.data("weights_index.json", _dump({"weights": weights}))
                w.data("memory_plan.json", _dump(memory))
                w.data("runtime_config.json", _dump(runtime))
                manifest = {
                    "schema_version": 1, "format": "FXB_EX", "release_version": release,
                    "model": {"name": model_name, "revision": revision, "source_license": "apache-2.0", "package_license": PACKAGE_LICENSE,
                              "contributors": contributors, "modality": "text-only", "parameters": "35B-A3B"},
                    "weights": {"mode": "packaged_with_original_checkpoint", "repo": model_name, "revision": revision},
                    "compatibility": {"hardware": "rngd", "chips": 2, "fusion": FUSION, "topology": "same_host_tensor_parallel",
                                      "packages": dict(sorted(packages.items()))},
                    "runtime": {"adapter": ADAPTER, "entry": "python -m fbxk serve --package", "working_directory": "the extracted package root",
                                "engine_config": "b1-98k: " + " ".join(backends.B1) if b1 else "T109r: " + " ".join(backends.T109R)},
                    "context": {"max_tokens": max_tokens, "status": "certified", "rule": "prompt tokens + max_tokens above it -> HTTP 400, never truncated",
                                "cert_verdict": {"member": CERT_MEMBER if cert_verdict else None, "sha256": cert["sha256"], "classes": cert["classes"],
                                                 "mismatch": cert["mismatch"], "reason": cert["reason"],
                                                 "recheck": "fbxk serve --package recomputes the bindings at startup and serves its own result"}},
                    "io_contract": {
                        "schema_version": 1, "method": "chat", "api": "OpenAI-style HTTP + SSE (fbxk/openai_api.py)",
                        "endpoints": {"chat": "POST /v1/chat/completions", "completions": "POST /v1/completions", "models": "GET /v1/models",
                                      "health": "GET /health"},
                        "inputs": {"messages": {"type": "array", "description": "role/content messages (chat)"},
                                   "prompt": {"type": "string|array", "description": "text or token ids (completions)"},
                                   "max_tokens": {"type": "integer", "description": f"default min(512, {max_tokens} - prompt tokens)"},
                                   "temperature": {"type": "number", "description": "0 = greedy (default); > 0 samples on the host"},
                                   "top_p": {"type": "number"}, "seed": {"type": "integer"}, "stop": {"type": "string|array"},
                                   "stream": {"type": "boolean", "description": "SSE chunks, then [DONE]"},
                                   "reasoning_effort": {"type": "string", "description": "off | low | high | xhigh"}},
                        "outputs": {"choices": {"type": "array", "description": "OpenAI chat.completion / text_completion choices"},
                                    "usage": {"type": "object"}},
                        "example_input": {"messages": [{"role": "user", "content": "What is 2+2? Reply briefly."}]},
                        "expected_result": "A short answer containing 4; wording varies. This description is not a measured output."},
                    "delivery": {
                        "includes": ["engine code", "fbxk server", "converted 2-chip weights", "compile cache"] + ([] if b1 else ["warm-up reference"])
                                    + ["lever set"],
                        "first_run_download": f"{oc['bytes'] / 1e9:.1f} GB of original {model_name} files (n-gram table shards, config, generation "
                                              "config, tokenizer-compat) at the pinned revision into the Hugging Face cache (HF_HOME)",
                        "requires_host": ["2 RNGD on one host", "RNGD driver", "the Python packages of compatibility.packages",
                                          f"{(total + oc['bytes']) / 1e9:.0f} GB of disk for the extracted package and the original files"],
                        "runner": "python -m fbxk serve --package (this package)",
                        "trust": "Contains executable Python; use trusted publishers only"},
                    "provenance": {"status": "self-built", "builder": f"fbxk {__version__} (fbxk/package.py)",
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                    "standalone": False,
                    "files": w.files,
                }
                if dyn:
                    note = ("dynamic-KV B4 engine (TASK-158): no certification run covers it; the public 32K (t109r) and 98K (b1-98k) certifications "
                            "are not inherited")
                    manifest["experimental"] = {"status": backends.DYN_STATUS, "certified": False, "profile": profile, "note": note}
                    manifest["runtime"]["engine_config"] = f"dyn-b4 ({backends.DYN_STATUS}): " + " ".join(dyn_options(dyn_l1))
                    manifest["context"] = {"max_tokens": max_tokens, "status": DYN_CONTEXT_STATUS, "certified": False,
                                           "rule": "prompt tokens + max_tokens above it -> HTTP 400, never truncated; the sum is reserved in the "
                                                   f"{backends.DYN_POOL}-token pool shared by {backends.DYN_ROWS} rows (a request waits for room)",
                                           "bound": "physical KV rows per request of the engine, not a certified length", "cert_verdict": None,
                                           "kv_pool_tokens": backends.DYN_POOL, "rows": backends.DYN_ROWS}
                    manifest["delivery"]["includes"] = ["engine code", "fbxk server", "converted 2-chip weights", "compile cache",
                                                        "dynamic B4 engine modules", "warm-up plan", "lever set"]
                zf.writestr(_zinfo("manifest.json", 0), _dump(manifest))
            f.flush()
            os.fsync(f.fileno())
        os.link(partial, out_path)  # fails when out_path exists: never replaced
        os.unlink(partial)
    except BaseException:
        if os.path.exists(partial):
            os.unlink(partial)  # this build's own partial file
        raise
    with zipfile.ZipFile(out_path) as zf:  # structure + manifest + fbxk rules again on the written file (hashes: verify())
        m, configs, members = _archive_rules(zf, verify_hashes=False)
        _fbxk_rules(m, configs, members, _zip_oc(zf, members))
    return {"out": out_path, "bytes": os.path.getsize(out_path), "members": len(w.files) + 1, "member_bytes": sum(e["size"] for e in w.files.values()),
            "empty_dirs": len(empty), "original_checkpoint": {"files": len(oc_files), "bytes": oc["bytes"]}, "release_version": release,
            "packages": packages, "context_max_tokens": max_tokens, "seconds": round(time.monotonic() - t0, 3), "max_rss_kib": _max_rss_kib()}
