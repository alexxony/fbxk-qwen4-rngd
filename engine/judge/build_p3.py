"""TASK-103 p3 draft builder: judges every runner result in out/p3_runs/ and writes out/p3_draft_<UTC>.json (never out/p3_<name>.json, never overwritten).

CPU only (no NPU). Run on the server through run_p3_judge.sh (job `--npu none`). It reads
  <task>/out/p3_runs/<unit>__<shape>__<UTC>/npu_meta.json (format qwen4_npu_result_v1, written by runner/run_unit.py), cold.pt, hot.pt,
  the pinned tol file and golden_v1 manifest (through judge.py), <task>/P0_OPLIST.json, the design tables below.
For every selected run it builds judge records (one per judged output tensor / state check, see plan_for) and calls judge.judge_gate("p3", ...): the judge decides,
this file only wires runner outputs to reference values and tol entries. The runner stores only metrics of its own CPU check, no reference tensors.

Reference values per judged output (the "unit table"; every row is in `plan_for`, and in unit.plan of the draft):
  src "gold"   a golden_v1 tensor (layer / final / embed record, sha pinned by the golden manifest). Rows of the call: decode = the golden row `row0` (= last row, or the
               chunk start p0 of a chunk shape), prefill = rows [row0, row0 + real_n) with real_n = min(T, golden rows - row0) (the bucket is zero padded; only real rows are judged).
  src "ref"    spec.reference(shape, inputs): HF modules on the SAME kernel inputs, rebuilt with spec.make_inputs from the arguments the runner used. The rebuilt inputs must be
               bit-identical to the inputs the NPU got (per-input sha256 recorded by the runner); a mismatch fails the record. Cached in <task>/out/p3_refs/<run dir>/ together
               with the code shas it was made with (reference.pt, before.pt, reference.json).
  src "derived" U10 sparse rows: kv_gather_index / valid mask / count rebuilt from the NPU's OWN selected groups (out2) and the HF tail positions: checks the group -> token
               expansion and the tail exactly, independent of which boundary groups the band rule (DEC-081) allows to differ.
  preserve     state_preserve of the mutated caches: every slot the call may not write (all slots except the scatter targets) is bit-identical to the state built into the input
               (before.pt, from spec.make_inputs). Earlier-written content exists only where the input holds it (U9 compressed keys of earlier groups, U5 state slot); the other slots
               are zeros, so this is a stray-write check there.
Tolerances are the pinned tol entries named by each unit's kernels/*.py tol_keys; no tolerance is invented here. `info` items (not counted in the unit verdict) are numbers recorded
for orientation: the MoE block of the router-on-device mode (tol measured with injected routing) and router weights.

Selection: per (unit, shape, layer, golden kind, input set) the LATEST run (UTC suffix of the run dir) decides. A run is STALE when a kernel file it used (its module or spec.py) has an
mtime later than the run start: it is judged for information (stale_verdict) but never counts as covered. A latest run without a record (FAILED/SETUP_ERROR) is NO_RECORD.

Status of the draft: FAIL if a judged unit fails, a collective cross-check / env / pin check fails or a negative control is missed; INCOMPLETE if nothing fails but P0 ops / design shapes /
exact checks are uncovered, units are stale or unplanned; PASS only if everything is covered and passes. preflight accepts only status PASS of out/p3_<name>.json: a draft cannot open the gate.
Collective counts are STATIC design values (runner `collective.counter_kind == static_design`), reported as "execution count unverified" (design 5.3 step 3 not run).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge as J  # noqa: E402

NAME = "qwen4_35b_a3b_fp8"
GOLDEN_MANIFEST = "/root/.cache/huggingface/ksh/t103/golden_v1/golden_manifest.json"
FREEZE_FILE = "/root/ksh/env/conda_torch2606b0.freeze.sha256"
INDEXER_GEOMETRY = {"ratio": 4, "k": 512}  # compress ratio 4, budget 2048 // 4 (judge.py docstring; design 6.1a)
GROUP, TAIL = 4, 3  # kernels/indexer.py GROUP / TAIL
REF_VERSION = "2"  # bump when make_reference / preserve_plan change (invalidates p3_refs)
BUCKETS = ("P256", "P1024", "P2048")

# ----------------------------------------------------------------------------------------------------------------------------------------------
# Design tables (P1_DESIGN_DRAFT.md v2.3 sections 3, 4, 5), kept as data independent of kernels/spec.py.
# ----------------------------------------------------------------------------------------------------------------------------------------------
# unit -> shape names that must have a passing, non-stale p3 record (section 3 unit table x section 4 shapes). U19 has no module yet (name provisional).
REQUIRED_SHAPES = {
    "U1": ["decode", *BUCKETS], "U2": ["decode", *BUCKETS], "U3": ["decode", *BUCKETS], "U4": ["decode", *BUCKETS],
    "U5": ["decode"], "U6": [*BUCKETS], "U7": ["decode", *BUCKETS], "U8": ["decode", *BUCKETS],
    "U9": ["decode", *BUCKETS, "P256_c1"], "U10": ["decode", "decode@sparse", *BUCKETS, "P256_c1", "P256_c4352"],
    "U11a": ["decode"], "U11b": ["B256", "B256_row2048"], "U11c": [*BUCKETS],
    "U12": ["decode", *BUCKETS], "U13a": ["decode"], "U13a_inj": ["decode"], "U13b": [*BUCKETS], "U13b_inj": [*BUCKETS],
    "U13r": ["decode", *BUCKETS], "U14": ["decode", *BUCKETS], "U15": ["decode"], "U16": ["decode"], "U17": ["decode"],
    "U20": [*BUCKETS], "U21": ["dense_decode"], "U22": ["kv", "ck", "gdn", "ple"],
}
# shapes defined by the kernel specs that the design does not require (listed in the draft, never blocking)
OPTIONAL_SHAPES = {"U9": ["P256_c4352"], "U21": ["dense_decode_c2051"], "U11a": ["decode_A2112"], "U11b": ["B256_A2112", "B256_A2112_row2048"]}
# required-shape rule (lead decision 2026-12-08, KN-025): the shapes the P5 engine calls on the NPU; host operations of the engine (engine/engine.py docstring) are not NPU shapes
EXCLUDED_SHAPES = {"U19": ("P256", "P1024", "P2048", "엔진 호스트 연산 (engine.py docstring: U19 sub-chunk slice / concat are host torch slices)"),
                   "U21": ("batch256", "엔진 호스트 연산 (engine.py docstring: U21 sparse mask is host `kv_valid > 0`); the batch256 run was in fact B=1 (indexer.py:693 make_inputs_u21), recorded only, not judged")}
# P0_OPLIST.json op id -> design units that implement it (section 3 "단위" column; `moe` entries of the gdn/sparse lists are references to moe_block).
OP_UNITS = {
    "f1": ["U1"], "f5": ["U16"],
    "a2": ["U4"], "a3": ["U4"], "a4": ["U4"], "a7": ["U4"], "a5": ["U5", "U6"], "a8p": ["U6"], "a8d": ["U5"], "a9": ["U7"], "a10": ["U7"],
    "d1": ["U2"], "d2": ["U2"], "d3": ["U2"], "d4": ["U2"], "d5": ["U2"], "d7": ["U3"], "d8": ["U15"],
    "a13.3": ["U13a", "U13b", "U13r"], "a13.4": ["U13a_inj", "U13b_inj"], "a13.1-2": ["U13a_inj", "U13b_inj"],
    "e1-e6": ["U17", "U15@mtp", "U16"],
    "c1-c2": ["HOST"], "c3": ["HOST"], "c4-c10": ["U14"],
    "b2": ["U8"], "b3": ["U8"], "b5": ["U8"], "b6": ["U8"], "b7": ["U9"], "b8-b10": ["U9"], "b11": ["U10"], "b12": ["U10"],
    "b14": ["U11a", "U11b", "U11c"], "b15": ["U12"], "b16": ["U12"],
}
# ops whose units cannot cover them alone (extra evidence needed even when every listed unit passes)
# e1-e3 (enorm, e_proj, hnorm, h_proj) = U17, e5 (MTP mixer) = U15 run with MTP0 weights (--golden-kind mtp), e6 (shared lm_head) = U16, e4 (mtp block = the same decoder-layer class,
# design 3 "MTP 층은 decode 단위를 같은 형상으로 재사용") = every b* / a13* op covered with the same programs and shapes. Lead decision 2026-12-08.
MTP_OP_REQ = {"e1-e6": [("U17", "decode"), ("U15", "decode@mtp"), ("U16", "decode")]}
MTP_BLOCK_GROUPS = ("sparse_attention_layer_x10", "moe_block")
# explicit collectives per call (section 5.1 / 5.2, v2.3): int = every shape, (decode, prefill) = by T == 1 or T > 1
DESIGN_COLLECTIVES = {
    "U1": 0, "U2": 0, "U3": 0, "U4": (0, 1), "U5": 1, "U6": 1, "U7": 1, "U8": (0, 1), "U9": (0, 1), "U10": 0, "U11a": 0, "U11b": 0, "U11c": 0, "U12": 1,
    "U13a": 1, "U13a_inj": 1, "U13b": 3, "U13b_inj": 2, "U13r": (0, 1), "U14": (0, 1), "U15": 0, "U16": 0, "U17": 0, "U20": 1, "U21": 0, "U22": 0,
}
DESIGN_TOTALS = {"decode_per_token": "GDN 3 x 30 + attention 2 x 10 + 1 = 111 (section 5.1, v2.3)", "prefill_per_chunk": "about 242~243 (section 5.2, v2.3)"}
U22_EXEMPT = "U22 has no data input: the state tensors are seeded non-zero synthetic fills (a no-op kernel must fail) and the exact check compares with zeros built independently of the kernel"


class PlanError(Exception):
    pass


def design_collective(unit: str, T: int):
    v = DESIGN_COLLECTIVES.get(unit)
    if v is None:
        return None
    return v if isinstance(v, int) else (v[0] if T <= 1 else v[1])


def layer_type_of(layer):
    """Layer type of a numeric layer index (config layer_types, same rule as runner/run_unit.py layer_type_of): idx 1 PLE, (idx+1)%4==0 indexed, else linear."""
    if layer is None or not str(layer).isdigit():
        return None
    i = int(layer)
    return "linear_attention_ple" if i == 1 else ("indexed_attention" if (i + 1) % 4 == 0 else "linear_attention")


def small(lt, tensor):
    if lt is None:
        raise PlanError("layer type unknown for the small-op tol (non-numeric layer): pass --layer-type in the run")
    return {"table": "p3_op", "block": "rmsnorm_linear_bf16_small_ops", "layer_type": lt, "tensor": tensor}


def blk(name):
    return {"table": "p3_op", "block": name}


def plan_for(unit: str, c: dict, keys: list[str]) -> list[dict]:
    """Judge records of one run (the unit table). c: run context, keys: output tensor names of the cold file. Spec fields: key, type, src ('gold'|'ref'|'derived'), gold (golden record
    template for src gold), tol, inject {routing, sparse}, info (recorded, not in the verdict), rows (override of the gold rows), exempt (input_source_exempt_reason), note."""
    lt, num, L, inp = c["layer_type"], c["layer_numeric"], c["layer"], c["input_set"]
    has = lambda k: k in keys  # noqa: E731

    def S(key, typ, src, tol=None, gold=None, **kw):
        return {"key": key, "type": typ, "src": src, "tol": tol, "gold": gold, "inject": kw.pop("inject", {}), **kw}

    GL = lambda k: {"kind": "layer", "layer": int(L), "input": inp, "key": k}  # noqa: E731
    GF = lambda k: {"kind": "final", "input": inp, "key": k}  # noqa: E731
    need_layer = lambda: None if (num and c["gold_kind"] == "layer") else (_ for _ in ()).throw(PlanError(f"{unit} gold needs a numeric --layer with a layer golden"))  # noqa: E731

    if unit == "U1":  # embedding gather: rows exact vs golden embed_out (ids are recovered from the golden rows by the runner inputs), stream = rows repeated 4x (HF reference)
        return [S("out0", "exact", "gold", gold={"kind": "embed", "input": inp, "key": "embed_out"}), S("out1", "exact", "ref")]
    if unit == "U2":  # HC pre: mixed + inj have no golden tensor -> HF reference; tol = hc_out row of the layer type
        return [S(k, "numeric", "ref", small(lt, "hc_out")) for k in keys]
    if unit == "U3":  # HC post: h_new of the mlp HC == golden hc_out (kernels/hc.py comment)
        mlp = (not c["state_prefixes"]) or any(p.startswith("mlp_hyper_connection") for p in c["state_prefixes"])
        if num and mlp and c["gold_kind"] == "layer":
            return [S("out0", "numeric", "gold", small(lt, "hc_out"), gold=GL("hc_out"))]
        return [S(k, "numeric", "ref", small(lt, "hc_out")) for k in keys]
    if unit == "U4":  # lin_in: gdn_block rel_l2 0.029 + linear_attention rel_max_loose block_out 0.091 == small-op rule of (linear_attention, block_out)
        return [S(k, "numeric", "ref", small(lt, "block_out")) for k in keys]
    if unit in ("U5", "U6"):  # SDK GDN decode / prefill: core and the updated caches vs HF recurrent / chunk rule (same tol as U4)
        return [S(k, "numeric", "ref", small(lt, "block_out")) for k in keys]
    if unit == "U7":  # lin_out: block output of the GDN layer == golden block_out
        need_layer()
        return [S("out0", "numeric", "gold", small(lt, "block_out"), gold=GL("block_out"))]
    if unit == "U8":  # full_in: q, gate, k/v cache have no golden tensor
        return [S(k, "numeric", "ref", small(lt, "block_out")) for k in keys]
    if unit == "U9":  # indexer qk: q_rot, ck_cache, tail_k have no golden tensor
        return [S(k, "numeric", "ref", small(lt, "block_out")) for k in keys]
    if unit == "U10":  # selection: group ids by the DEC-081 band rule against golden indexer_scores; token expansion / tail / count exact
        need_layer()
        rest = [k for k in keys if k != "out2"]
        if c["sparse"]:
            return [S("out2", "indexer", "gold", gold=GL("indexer_scores"), note="dense rows exact, sparse rows band delta_layer")] + [S(k, "exact", "derived") for k in rest]
        return [S("out2", "indexer", "gold", gold=GL("indexer_scores"), note="dense regime exact")] + [S(k, "exact", "ref") for k in rest]
    if unit in ("U11a", "U11b", "U11c"):  # attention core vs HF eager attention with the golden selection injected (inputs built from golden indexer_idx)
        return [S("out0", "numeric", "ref", blk("sparse_attn_block"), inject={"sparse": True}, note="kv_gather_index / mask are the golden selection, so gold sparse indices are injected")]
    if unit == "U12":  # full_out: block output of the attention layer == golden block_out
        need_layer()
        return [S("out0", "numeric", "gold", small(lt, "block_out"), gold=GL("block_out"))]
    if unit in ("U13a", "U13b"):  # router-on-device mode: router ids judged by the selection rule; the MoE value is info (tol measured with routing injected -> *_inj units)
        need_layer()
        specs = [S("out2", "router", "gold", gold=GL("router_logits"), note="top-8 id set vs golden, band 8th-9th gap <= 0.0625")] if has("out2") else []
        specs.append(S("out0", "numeric", "gold", blk("moe_fp8_experts"), gold=GL("mlp_out"), info=True, note="router on device: tol precondition (injected routing) unmet, recorded only"))
        if has("out1"):
            specs.append(S("out1", "numeric", "gold", blk("moe_fp8_experts"), gold=GL("router_topk_w"), info=True, note="router weights vs golden router_topk_w, recorded only"))
        return specs
    if unit in ("U13a_inj", "U13b_inj"):  # MoE value with the golden routing injected (tol moe_fp8_experts)
        need_layer()
        return [S("out0", "numeric", "gold", blk("moe_fp8_experts"), gold=GL("mlp_out"), inject={"routing": True},
                  note="kernel input = golden router_topk_idx / router_topk_w (injected routing)")]
    if unit == "U13r":  # router alone: ids by the selection rule, scores recorded
        need_layer()
        return [S("out1", "router", "gold", gold=GL("router_logits"), note="top-8 id set vs golden, band 8th-9th gap <= 0.0625"),
                S("out0", "numeric", "ref", blk("moe_fp8_experts"), info=True, note="router weights vs HF router scores, recorded only")]
    if unit == "U14":  # PLE: ple_out == golden layer-1 ple_out; the conv state has no golden tensor
        return [S("out0", "numeric", "gold", blk("ple_block"), gold=GL("ple_out"))] + [S(k, "numeric", "ref", blk("ple_block")) for k in keys if k != "out0"]
    if unit == "U15":  # mixer ([INFERENCE]: no pinned mixer row; the hc_out row of the layer-39 type): out0 == golden `mixed` (final record, or the MTP record with --golden-kind mtp)
        if c["gold_kind"] not in ("final", "mtp"):
            raise PlanError("U15 gold needs --golden-kind final or mtp")
        return [S("out0", "numeric", "gold", small("indexed_attention", "hc_out"), gold={"kind": c["gold_kind"], "input": inp, "key": "mixed"},
                  note="mixer tol row = indexed_attention hc_out (layer 39 type) [INFERENCE]" + ("; MTP0 mixer weights, golden mtp record" if c["gold_kind"] == "mtp" else ""))]
    if unit == "U16":  # lm_head: argmax vs golden final top_val/top_idx with the p5 margin rule (spec tol_keys p5_model.margin_m)
        if c["gold_kind"] != "final":
            raise PlanError("U16 gold needs --golden-kind final")
        return [S("out0", "logits_margin", "gold", gold=GF("top_val"), note="argmax vs golden top1 with the p5 margin rule m; rel_l2 vs logits_f32 recorded only")]
    if unit == "U17":  # MTP input projection vs HF MtpLayerHC with pass-through block (tol_keys: small-op rule, indexed_attention hc_out rows)
        return [S("out0", "numeric", "ref", small("indexed_attention", "hc_out"))]
    if unit == "U20":  # last-row select: exact vs the golden layer-39 stream row real_n - 1
        return [S("out0", "exact", "gold", gold={"kind": "layer", "layer": 39, "input": inp, "key": "hc_out"}, rows=[c["real_n"] - 1, c["real_n"]])]
    if unit == "U21":  # glue: exact vs the explicit-loop reference
        return [S(k, "exact", "ref") for k in keys]
    if unit == "U22":  # state reset: mutated caches exact zeros (independent zero reference), non-zero seeded input
        return [S(k, "exact", "ref", exempt=U22_EXEMPT) for k in keys]
    raise PlanError(f"no judge plan for unit {unit}")


# ----------------------------------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return time.strftime(J.UTC_FMT, time.gmtime())


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha_of(p):
    return J.sha256_file(p) if os.path.isfile(p) else None


def find_stage(meta, name):
    for s in meta.get("run", {}).get("stages", []):
        if s.get("stage") == name:
            return s
    return None


def discover_runs(runs_dir: str):
    """[(dirname, dir, meta or None, error or None)] sorted by name."""
    out = []
    for name in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, name)
        mp = os.path.join(d, "npu_meta.json")
        if not os.path.isdir(d):
            continue
        if not os.path.isfile(mp):
            out.append((name, d, None, "npu_meta.json missing"))
            continue
        try:
            out.append((name, d, read_json(mp), None))
        except (OSError, ValueError) as e:
            out.append((name, d, None, f"npu_meta.json unreadable: {e}"))
    return out


def split_name(name: str):
    parts = name.split("__")
    return (parts[0], parts[1], parts[2]) if len(parts) == 3 else (None, None, None)


def attempt_summary(name, d, meta, err):
    run = (meta or {}).get("run", {})
    cf = run.get("compile_fail", {}) if isinstance(run.get("compile_fail"), dict) else {}
    return {"run_dir": name, "run_status": (meta or {}).get("run_status"), "error": err or (str(run.get("error"))[:240] if run.get("error") else None),
            "compile_fail_total": cf.get("total"), "cold_hot_bit_identical": run.get("cold_hot_bit_identical"), "records": len((meta or {}).get("records") or []),
            "start_utc": run.get("start_utc")}


def shape_params(meta) -> dict:
    return (find_stage(meta, "unit_loaded") or {}).get("shape_params") or {}



def excluded_reason(unit: str, shape: str):
    v = EXCLUDED_SHAPES.get(unit)
    return v[-1] if v and shape in v[:-1] else None

def stale_files(meta, code_root) -> list[dict]:
    """Kernel files this run used (its module and spec.py) whose mtime is later than the run start."""
    run = meta.get("run", {})
    out = []
    try:
        t0 = J._parse_utc(run.get("start_utc")).timestamp()
        for f in (os.path.join(code_root, "kernels", f"{run.get('module')}.py"), os.path.join(code_root, "kernels", "spec.py")):
            if os.path.getmtime(f) > t0:
                out.append({"file": f, "mtime_utc": time.strftime(J.UTC_FMT, time.gmtime(os.path.getmtime(f))), "run_start_utc": run.get("start_utc")})
    except (OSError, ValueError, TypeError) as e:
        out.append({"error": f"{type(e).__name__}: {e}"})
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------
# CPU reference values (src "ref" / "derived" / preserve), cached per run
# ----------------------------------------------------------------------------------------------------------------------------------------------
def load_runner(code_root: str):
    """runner/run_unit.py loaded by file path: its loaders (layer_state, golden), import_from_path, tensor_sha256, flatten_outputs are the ones the runner used."""
    import importlib.util

    path = os.path.join(code_root, "runner", "run_unit.py")
    sp = importlib.util.spec_from_file_location("t103_run_unit_for_judge", path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules["t103_run_unit_for_judge"] = mod
    sp.loader.exec_module(mod)
    for n in ("import_from_path", "load_layer_state", "load_golden", "tensor_sha256", "flatten_outputs"):
        if not hasattr(mod, n):
            raise RuntimeError(f"{path} has no {n}")
    return mod


def preserve_plan(unit: str, inputs) -> list[tuple[str, int, list[int]]]:
    """(cold key, input index of the state tensor, slots the call may write along dim 0). Every other slot must be unchanged."""
    ints = lambda t: sorted({int(x) for x in t.reshape(-1).tolist()})  # noqa: E731
    if unit == "U5":
        s = ints(inputs[7])  # scatter_index
        return [("mut__ssm_cache", 4, s), ("mut__conv_cache", 5, s)]
    if unit == "U6":
        s = ints(inputs[8])  # scatter_index: snapshot slots + the layer slot
        return [("mut__ssm_cache", 5, s), ("mut__conv_cache", 6, s)]
    if unit == "U8":
        s = ints(inputs[8])  # kv_scatter_index
        return [("mut__k_cache", 6, s), ("mut__v_cache", 7, s)]
    if unit == "U9":
        ex = getattr(inputs, "reference_extra", None) or {}
        if "p0" not in ex or "n" not in ex:
            return []
        g0, done, nrows = ex["p0"] // GROUP, (ex["p0"] + ex["n"]) // GROUP, int(inputs[10].shape[0])
        return [("mut__ck_cache", 10, list(range(g0, done)) + [nrows - 1])]  # last row = trash row of padded groups
    return []


def make_reference(meta: dict, run_dir: str, name: str, refs_root: str, code_root: str, tol: dict) -> dict:
    """Rebuild the kernel inputs of a run, verify them against the runner's recorded input sha256 / shape / dtype, compute spec.reference on them and save the tensors.
    Returns {file, sha256, keys, inputs_verified, input_checks, preserve, before_file, before_sha256} or {error, inputs_verified: False, input_checks}."""
    import torch

    a = meta["run"]["args"]
    d = os.path.join(refs_root, name)
    ident = {"ref_version": REF_VERSION, "module_sha": sha_of(os.path.join(code_root, "kernels", f"{a['module']}.py")), "spec_sha": sha_of(os.path.join(code_root, "kernels", "spec.py")),
             "runner_sha": sha_of(os.path.join(code_root, "runner", "run_unit.py")), "meta_sha256": sha_of(os.path.join(run_dir, "npu_meta.json"))}
    side, rpath, bpath = os.path.join(d, "reference.json"), os.path.join(d, "reference.pt"), os.path.join(d, "before.pt")
    if os.path.isfile(side) and os.path.isfile(rpath):
        try:
            old = read_json(side)
        except (OSError, ValueError):
            old = {}
        if old.get("identity") == ident and old.get("info", {}).get("inputs_verified") is True:
            info = dict(old["info"])
            info.update(file=rpath, sha256=J.sha256_file(rpath), cached=True)
            if info.get("preserve"):
                info.update(before_file=bpath, before_sha256=J.sha256_file(bpath))
            return info
    ru = load_runner(code_root)
    torch.set_num_threads(int(a.get("threads", 4)))
    kdir = os.path.join(code_root, "kernels")
    ru.import_from_path("spec", os.path.join(kdir, "spec.py"))
    mod = ru.import_from_path(f"t103_kernel_{a['module']}", os.path.join(kdir, f"{a['module']}.py"))
    spec = mod.UNITS[a["unit"]]
    shape = {s.name: s for s in spec.shapes}[a["shape"]]
    layer_state = golden = None
    if a.get("layer") is not None:
        prefixes = [p for p in (a.get("state_prefix") or "").split(",") if p]
        layer_state, _ = ru.load_layer_state(a["sdk_layout"], str(a["layer"]), prefixes, not a.get("no_verify_sha"))
    if a.get("golden"):
        golden, _ = ru.load_golden(a["golden_manifest"], tol["basis"]["golden_manifest_sha256"], a["golden_kind"], a["input_set"], a.get("layer"))
    torch.manual_seed(int(a.get("seed", 0)))
    inputs = spec.make_inputs(shape, layer_state, golden)  # a spec.KernelInputs is kept as is: reference() reads its reference_extra (as the runner does)
    if not isinstance(inputs, tuple):
        inputs = tuple(inputs)
    layer_state = golden = None
    recorded = {e["i"]: e for e in (find_stage(meta, "inputs") or {}).get("inputs", [])}
    checks, ok = [], True
    for i, t in enumerate(inputs):
        e = recorded.get(i)
        if e is None:
            checks.append({"i": i, "error": "input not recorded by the runner"})
            ok = False
        elif isinstance(t, torch.Tensor):
            same_meta = list(t.shape) == e.get("shape") and str(t.dtype) == e.get("dtype")
            if e.get("sha256") == "skipped_gt_1GiB":
                checks.append({"i": i, "shape_dtype_equal": same_meta, "sha": "not compared (runner did not hash tensors > 1 GiB)"})
                ok = ok and same_meta
            else:
                same_sha = ru.tensor_sha256(t) == e.get("sha256")
                checks.append({"i": i, "shape_dtype_equal": same_meta, "sha_equal": same_sha})
                ok = ok and same_meta and same_sha
    info = {"inputs_verified": bool(ok), "input_checks": checks}
    if not ok:
        info["error"] = "rebuilt inputs differ from the inputs the NPU got (sha256/shape/dtype): a reference on them would not correspond to the NPU call"
        return info
    plan = preserve_plan(a["unit"], inputs)
    before = {k: inputs[i].detach().clone().contiguous() for k, i, _ in plan}  # copies taken before spec.reference touches the inputs
    extra = getattr(inputs, "reference_extra", None) or {}
    complete = inputs[2].detach().clone() if a["unit"] == "U10" else None
    refs = {k: v.detach().contiguous().cpu().clone() for k, v in ru.flatten_outputs(spec.reference(shape, inputs)).items()}
    if a["unit"] == "U10" and "indices" in extra:
        refs["hf_indices"] = extra["indices"].reshape(-1, extra["indices"].shape[-1]).to(torch.int32).contiguous()
        refs["complete"] = complete.to(torch.int32)
    os.makedirs(d, exist_ok=True)
    torch.save(refs, rpath)
    info.update(file=rpath, sha256=J.sha256_file(rpath), keys=sorted(refs), source="spec.reference (HF modules) on inputs rebuilt by spec.make_inputs", cached=False,
                preserve=[{"key": k, "dim": 0, "except": s} for k, _, s in plan])
    if plan:
        torch.save(before, bpath)
        info.update(before_file=bpath, before_sha256=J.sha256_file(bpath))
    with open(side, "w", encoding="utf-8") as f:
        json.dump({"identity": ident, "info": {k: v for k, v in info.items() if k not in ("file", "sha256", "before_file", "before_sha256", "cached")}}, f, default=str)
    return info


def derive_u10_expansion(cold: dict, refs: dict) -> dict:
    """kv_gather_index / valid mask / count from the NPU's own selected groups (out2, positional order) and the HF tail positions (>= 4 * complete groups)."""
    import torch

    hf, complete, sel = refs["hf_indices"], refs["complete"], cold["out2"]
    n, k, a = hf.shape[0], sel.shape[1], cold["out0"].shape[1]
    kv = torch.zeros(n, a, dtype=torch.int32)
    for t in range(n):
        groups = sel[t][sel[t] >= 0].long()
        kv[t, : GROUP * len(groups)] = (groups[:, None] * GROUP + torch.arange(GROUP)[None, :] + 1).reshape(-1).to(torch.int32)
        tail = hf[t][hf[t] >= GROUP * int(complete[t])].long()
        for q in tail.tolist():
            j = q - GROUP * int(complete[t])
            if 0 <= j < TAIL:
                kv[t, GROUP * k + j] = q + 1
    valid = (kv > 0).to(torch.int32)
    return {"out0": kv, "out1": valid, "out3": valid.sum(-1).to(torch.int32)}


# ----------------------------------------------------------------------------------------------------------------------------------------------
# one run -> judged unit entry
# ----------------------------------------------------------------------------------------------------------------------------------------------
PRECONDITION_CHECKS = {"injected_gold_routing", "injected_gold_sparse_indices"}
JUDGE_CTX: dict[str, dict] = {}  # run dir -> inputs of its judge call (used by the negative controls)


def failed_item(rid: str, typ: str, msg: str) -> dict:
    return {"id": rid, "type": typ, "pass": False, "checks": [J.check("reference_available", None, "reference tensors", False, reason=msg)], "record": {}, "error": msg}


def item_kind(it: dict) -> str:
    if it["pass"]:
        return "PASS"
    bad = {c["name"] for c in it["checks"] if not c["pass"]}
    return "PRECONDITION" if (not it.get("error") and bad and bad <= PRECONDITION_CHECKS) else "FAIL"


def record_only_info(unit: str, c: dict, golden: "J.Golden", tol: dict, run_dir: str, base: dict) -> dict:
    """Numbers recorded next to the verdict (no pass/fail): router gap of the judged gold rows and router weights vs golden (U13), gold top1-top2 margin (U16)."""
    rows = [c["row0"], c["row0"] + c["real_n"]]
    try:
        if unit in ("U13a", "U13b", "U13r") and c["layer_numeric"]:
            import torch

            ref = {"kind": "layer", "layer": int(c["layer"]), "input": c["input_set"]}
            lg = J._select_rows(golden.tensor(ref, "router_logits"), rows).double()
            top = lg.topk(9, dim=-1).values
            gap = top[:, 7] - top[:, 8]
            info = {"router_gold_rows": int(lg.shape[0]), "router_gold_gap_8_9_min": float(gap.min()), "router_band": J.ROUTER_GAP_BAND,
                    "rows_inside_band": int((gap <= J.ROUTER_GAP_BAND).sum()), "all_rows_outside_band": bool(float(gap.min()) > J.ROUTER_GAP_BAND)}
            wkey, ikey = ("out0", "out1") if unit == "U13r" else ("out1", "out2")
            if wkey in (base.get("tensors") or {}) and ikey in (base.get("tensors") or {}):
                cold = torch.load(os.path.join(run_dir, base["cold_file"]), weights_only=True)
                n, E = c["real_n"], 256
                w = cold[wkey].reshape(-1, cold[wkey].shape[-1])[:n].float()
                ids = cold[ikey].reshape(-1, cold[ikey].shape[-1])[:n].long()
                gw = J._select_rows(golden.tensor(ref, "router_topk_w"), rows).reshape(w.shape).float()
                gi = J._select_rows(golden.tensor(ref, "router_topk_idx"), rows).reshape(ids.shape).long()
                dn, dg = torch.zeros(n, E).scatter_(1, ids, w), torch.zeros(n, E).scatter_(1, gi, gw)  # weights by expert id: independent of the order inside the top-8
                outside = gap > J.ROUTER_GAP_BAND
                same = (J._row_sets(ids, E) == J._row_sets(gi, E)).all(-1)
                tm = lambda m: (None if not bool(m.any()) else {"tokens": int(m.sum()), **{k: v for k, v in J.tensor_metrics(dn[m], dg[m]).items() if k in ("rel_l2", "rel_max", "max_abs_diff")}})  # noqa: E731
                info["router_weights_vs_golden"] = {
                    "rel_l2_elementwise_top8_order": J.tensor_metrics(w, gw)["rel_l2"],
                    "rel_l2_sorted_desc_per_row": J.tensor_metrics(w.sort(-1, descending=True).values, gw.sort(-1, descending=True).values)["rel_l2"],
                    "band_exempt_fraction": float((~outside).double().mean()), "band_exempt_tokens": int((~outside).sum()), "tokens_outside_band": int(outside.sum()),
                    "set_mismatch_tokens_outside_band": int((outside & ~same).sum()), "set_mismatch_tokens_inside_band": int((~outside & ~same).sum()),
                    "weights_by_expert_outside_band_same_set": tm(outside & same), "weights_by_expert_inside_band_same_set": tm(~outside & same),
                    "note": "recorded only; weights compared per expert id (order of the top-8 slots removed); outside-band set mismatches are judged FAIL by the router item"}
            return info
        if unit == "U16" and c["gold_kind"] == "final":
            tv = J._select_rows(golden.tensor({"kind": "final", "input": c["input_set"]}, "top_val"), rows).double()
            return {"gold_rows": int(tv.shape[0]), "gold_top1_top2_margin_min": float((tv[:, 0] - tv[:, 1]).min()), "margin_m": float(tol["p5_model"]["margin_m"])}
    except (KeyError, ValueError, RuntimeError, OSError) as e:
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return {}


def run_context(meta: dict, golden: "J.Golden") -> dict:
    run = meta.get("run", {})
    args = run.get("args", {})
    sp = shape_params(meta)
    layer = run.get("layer")
    T = int(sp["T"]) if "T" in sp else (int(sp["B"]) * int(sp["I"]) if "B" in sp and "I" in sp else 0)
    gold_kind = args.get("golden_kind") if args.get("golden") else None
    inp = args.get("input_set")
    num = bool(layer is not None and str(layer).isdigit())
    tg = None
    try:
        if gold_kind == "layer" and num:
            tg = golden.manifest["layers"][str(int(layer))][inp]["tensors"]["hc_out"]["shape"][1]
        elif gold_kind in ("final", "mtp"):
            tg = golden.manifest[gold_kind][inp]["tensors"]["mixed"]["shape"][1]
    except KeyError:
        tg = None
    if T == 1:
        row0 = (tg - 1) if tg else 0
    else:
        row0 = int(sp.get("p0") or 0)
    real_n = 1 if T == 1 else (min(T, tg - row0) if tg else T)
    unit = run.get("unit")
    sparse = bool(unit == "U10" and tg and T >= 1 and (row0 + real_n) > INDEXER_GEOMETRY["k"] * GROUP + GROUP - 1)  # some query sees more than 2051 tokens
    return {"layer": layer, "layer_numeric": num, "layer_type": args.get("layer_type") or layer_type_of(layer), "gold_kind": gold_kind, "input_set": inp,
            "state_prefixes": [p for p in (args.get("state_prefix") or "").split(",") if p], "T": T, "tg": tg, "row0": row0, "real_n": real_n, "sparse": sparse,
            "shape_params": sp}


def process_run(name, run_dir, meta, attempts, golden, tol, task, code_root, refs_root) -> dict:
    unit0, shape0, _ = split_name(name)
    run = meta.get("run", {})
    args = run.get("args", {})
    entry = {"unit": run.get("unit") or unit0, "shape": run.get("shape") or shape0, "layer": run.get("layer"), "input_set": args.get("input_set"),
             "golden_kind": args.get("golden_kind"), "run_dir": name, "meta_sha256": J.sha256_file(os.path.join(run_dir, "npu_meta.json")),
             "run_status": meta.get("run_status"), "attempts": attempts, "env_freeze_sha256": meta.get("env_freeze_sha256"),
             "status": None, "items": [], "info_items": [], "notes": []}
    unit, shape_name = entry["unit"], entry["shape"]
    stale = stale_files(meta, code_root)
    entry["kernel_newer_than_run"] = stale
    why_excluded = excluded_reason(unit, shape_name)
    if why_excluded and meta.get("records"):
        entry.update(status="RECORD_ONLY", notes=[f"not an NPU-required shape: {why_excluded}"], run_status_recorded=meta.get("run_status"))
        return entry
    recs = meta.get("records") or []
    if not recs:
        entry.update(status="NO_RECORD", notes=[f"run has no record (run_status {meta.get('run_status')}; error: {str(run.get('error'))[:200]})"])
        return entry
    base = recs[0]
    c = run_context(meta, golden)
    entry["context"] = {k: v for k, v in c.items() if k not in ("state_prefixes", "shape_params")} | {"state_prefix": args.get("state_prefix")}
    T, real_n = c["T"], c["real_n"]
    if T > 1 and args.get("real_rows") not in (None, real_n):
        entry["notes"].append(f"runner --real-rows {args.get('real_rows')} != min(T, golden rows - row0) = {real_n}: the judge uses {real_n}")
    keys = list(base.get("tensors") or [])
    try:
        specs = plan_for(unit, c, keys)
    except PlanError as e:
        entry.update(status="UNPLANNED", notes=entry["notes"] + [f"no judge plan: {e}"])
        return entry

    refinfo = None
    if any(s["src"] in ("ref", "derived") for s in specs) or unit in ("U5", "U6", "U8", "U9"):
        try:
            refinfo = make_reference(meta, run_dir, name, refs_root, code_root, tol)
        except Exception as e:  # noqa: BLE001 - recorded, the ref items fail
            refinfo = {"error": f"{type(e).__name__}: {str(e)[:400]}", "traceback": traceback.format_exc()[-1500:]}
        entry["reference"] = {k: v for k, v in refinfo.items() if k not in ("preserve",)} | ({"preserve": [{"key": p["key"], "written_slots": len(p["except"])} for p in refinfo.get("preserve", [])]} if refinfo.get("preserve") else {})
    ref_ok = refinfo is not None and "error" not in refinfo
    derived = None
    if ref_ok and any(s["src"] == "derived" for s in specs):
        try:
            import torch

            refs = torch.load(refinfo["file"], weights_only=True)
            cold = torch.load(os.path.join(run_dir, base["cold_file"]), weights_only=True)
            dd = derive_u10_expansion(cold, refs)
            dpath = os.path.join(refs_root, name, "derived.pt")
            torch.save(dd, dpath)
            derived = {"file": dpath, "sha256": J.sha256_file(dpath), "keys": sorted(dd)}
            entry["derived"] = derived
        except Exception as e:  # noqa: BLE001
            entry["derived"] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "traceback": traceback.format_exc()[-1200:]}
    if ref_ok:  # state checks of the mutated caches
        for p in refinfo.get("preserve", []):
            specs.append({"key": p["key"], "type": "state_preserve", "src": "preserve", "tol": None, "gold": None, "inject": {}, "except": p["except"],
                          "note": "slots the call may not write are bit-identical to the input state"})

    records, manual, info_ids = [], [], set()
    for s in specs:
        rid = f"{base['id']}:preserve:{s['key']}" if s["type"] == "state_preserve" else f"{base['id']}:{s['key']}"
        if s.get("info"):
            info_ids.add(rid)
        why = None
        if s["src"] == "ref" and (not ref_ok or s["key"] not in refinfo.get("keys", [])):
            why = (refinfo or {}).get("error") or f"reference has no tensor {s['key']!r} (keys {(refinfo or {}).get('keys')})"
        elif s["src"] == "derived" and (derived is None or "error" in derived or s["key"] not in derived.get("keys", [])):
            why = (derived or {}).get("error") or "derived expansion missing"
        if why:
            manual.append(failed_item(rid, s["type"], why))
            continue
        rec = {k: v for k, v in base.items() if k not in ("type", "gold", "tol", "key", "id", "injected_routing", "injected_sparse_indices")}
        inj = s.get("inject") or {}
        rec.update(id=rid, key=s["key"], type=s["type"], injected_routing=bool(inj.get("routing")), injected_sparse_indices=bool(inj.get("sparse")))
        declared = (base.get("tensors") or {}).get(s["key"]) or {}
        token_axis = real_n < T and (declared.get("shape") or [None])[0] == T  # token axis of the npu tensor is dim 0 (runner `real()` rule)
        if token_axis and s["type"] != "state_preserve":
            rec["npu_rows"] = [0, real_n]
        if s["src"] == "ref":
            rec["gold"] = {"kind": "file", "file": refinfo["file"], "sha256": refinfo["sha256"], "key": s["key"]}
            if token_axis:
                rec["gold"].update(rows=[0, real_n], rows_dim=0)
        elif s["src"] == "derived":
            rec["gold"] = {"kind": "file", "file": derived["file"], "sha256": derived["sha256"], "key": s["key"]}
            if token_axis:
                rec["gold"].update(rows=[0, real_n], rows_dim=0)
        elif s["src"] == "preserve":
            rec.update(after_key=s["key"], dim=0, preserve_except=s["except"],
                       before_gold={"kind": "file", "file": refinfo["before_file"], "sha256": refinfo["before_sha256"], "key": s["key"]})
        else:
            g = dict(s["gold"])
            g["rows"] = s.get("rows") or [c["row0"], c["row0"] + real_n]
            if s["type"] in ("numeric", "exact"):
                g["reshape_to_npu"] = True
            elif s["type"] == "indexer":
                g["query_offset"] = c["row0"]
            elif s["type"] == "logits_margin" and str(c["input_set"]).startswith("S"):
                g["logits_key"] = "logits_f32"
            rec["gold"] = g
        if s.get("tol") is not None:
            rec["tol"] = s["tol"]
        if s.get("exempt"):
            rec["input_source_exempt_reason"] = s["exempt"]
        records.append(rec)
    entry["plan"] = [{k: s.get(k) for k in ("key", "type", "src", "tol", "info", "note")} | ({"gold": s["gold"]} if s.get("gold") else {}) | ({"inject": s["inject"]} if s.get("inject") else {})
                     for s in specs if s["src"] != "preserve"] + [{"key": s["key"], "type": "state_preserve", "src": "preserve", "written_slots": len(s["except"])} for s in specs if s["src"] == "preserve"]
    entry["runner_declared"] = {k: base.get(k) for k in ("type", "gold", "tol") if base.get(k) is not None}

    # collective design value (design table, independent of kernels/spec.py) and cross checks
    col = base.get("collective") or {}
    dv = design_collective(unit, T)
    calls = col.get("calls")
    cd, issues = {}, []
    applicable = col.get("applicable") is not False
    if dv is None:
        issues.append(f"no design collective value for {unit}")
    else:
        if applicable:
            if dv <= 0:
                issues.append(f"record claims {col.get('per_call')} collectives per call but the design value is {dv}")
            elif not (isinstance(calls, int) and isinstance(col.get("design_key"), str)):
                issues.append("collective record has no calls/design_key")
            else:
                cd[col["design_key"]] = dv * calls
        elif dv != 0:
            issues.append(f"record says collectives not applicable but the design value is {dv}")
        if applicable and col.get("per_call") not in (None, dv):
            issues.append(f"runner static per-call value {col.get('per_call')} != design {dv}")
        if col.get("dsl_sites_per_call") not in (None, dv):
            issues.append(f"collective call sites counted in the kernel text {col.get('dsl_sites_per_call')} != design {dv}")
    entry["collective"] = {"design_per_call": dv, "static_per_call_in_record": col.get("per_call"), "dsl_sites_per_call": col.get("dsl_sites_per_call"),
                           "applicable": applicable, "calls": calls, "counter_kind": col.get("counter_kind"),
                           "execution_count_verified": col.get("execution_count_verified", False), "counter_source": col.get("counter_source"),
                           "issues": issues, "note": "static design value, execution count unverified (design 5.3 step 3 not run)"}

    dmeta = {"format": J.FORMAT, "gate": "p3", "env_freeze_sha256": meta.get("env_freeze_sha256"), "indexer_geometry": INDEXER_GEOMETRY, "records": records}
    JUDGE_CTX[name] = {"dmeta": dmeta, "run_dir": run_dir, "cd": cd}
    items, gchecks = [], []
    try:
        if records:
            items, gchecks = J.judge_gate("p3", tol, golden, run_dir, dmeta, cd)
    except J.JudgeInputError as e:
        entry["judge_error"] = str(e)
    items = items + manual
    entry["info_items"] = [it for it in items if it["id"] in info_ids]
    items = [it for it in items if it["id"] not in info_ids]
    entry["items"] = items
    entry["global_checks"] = gchecks
    kinds = [item_kind(it) for it in items]
    entry["item_kinds"] = dict(zip([it["id"] for it in items], kinds))
    cold_hot = [ch for it in items for ch in it["checks"] if ch["name"] == "cold_hot_bit_identical"]
    entry["cold_hot_bit_identical"] = bool(cold_hot) and all(ch["pass"] for ch in cold_hot)
    entry["compile_fail"] = base.get("compile_fail")
    entry["measured"] = {"wall": run.get("wall"), "rss_peak_gib": run.get("rss_peak_gib"), "cache_files_before": (run.get("cache") or {}).get("files_before"),
                         "runner_check_pass": (run.get("runner_check") or {}).get("pass"), "runner_warnings": run.get("warnings")}
    entry["record_only"] = record_only_info(unit, c, golden, tol, run_dir, base)
    if entry.get("judge_error") or issues or any(k == "FAIL" for k in kinds) or not items:
        verdict = "FAIL"
    elif any(k == "PRECONDITION" for k in kinds):
        verdict = "PRECONDITION"
    else:
        verdict = "PASS"
    entry["verdict"] = verdict
    if stale:
        entry["status"], entry["stale_verdict"] = "STALE", verdict
    else:
        entry["status"] = verdict
    return entry


# ----------------------------------------------------------------------------------------------------------------------------------------------
# negative controls: the judge must fail a corrupted copy of a passing item
# ----------------------------------------------------------------------------------------------------------------------------------------------
def negative_controls(units: list[dict], golden: "J.Golden", tol: dict) -> list[dict]:
    """The judged tensor of one record is corrupted in cold and hot alike (floats x1.2, ints +1; state checks: one preserved slot +1) in a temp copy and the SAME record is judged
    again: it must FAIL. Shows that the unit -> golden/reference/tol mapping compares real values and is not vacuous (KN-002)."""
    import tempfile

    import torch

    wanted = (("U12", "decode", "out0", "corrupt"), ("U9", "decode", "out0", "corrupt"), ("U10", "decode", "out2", "corrupt"), ("U3", "decode", "out0", "corrupt"),
              ("U13b_inj", "P256", "out0", "corrupt"), ("U11b", "B256", "out0", "corrupt"), ("U6", "P256", "mut__ssm_cache", "preserve"), ("U8", "decode", "mut__k_cache", "preserve"),
              ("U1", "decode", "out0", "corrupt"), ("U22", "kv", "mut__k_cache", "add"), ("U13r", "P256", "out1", "router"),
              ("U10", "decode", "out0", "corrupt", "L0"), ("U10", "P256_c4352", "out2", "corrupt"), ("U9", "decode", "mut__ck_cache", "preserve"), ("U5", "decode", "mut__ssm_cache", "preserve"))
    out = []
    for unit, shape, key, mode, *sel_input in wanted:
        u = next((x for x in units if x["unit"] == unit and x["shape"] == shape and x.get("run_dir") in JUDGE_CTX and x.get("items") and (not sel_input or x.get("input_set") == sel_input[0])), None)
        if u is None:
            out.append({"unit": unit, "shape": shape, "key": key, "mode": mode, "skipped": "no judged run"})
            continue
        cx = JUDGE_CTX[u["run_dir"]]
        rid = next((r["id"] for r in cx["dmeta"]["records"] if r["id"].endswith(f":preserve:{key}" if mode == "preserve" else f":{key}") and (mode == "preserve") == (r["type"] == "state_preserve")), None)
        rec0 = next((r for r in cx["dmeta"]["records"] if r["id"] == rid), None)
        if rec0 is None or not next((it["pass"] for it in u["items"] if it["id"] == rid), False):
            out.append({"unit": unit, "shape": shape, "key": key, "mode": mode, "skipped": "record not judged or not passing before the corruption"})
            continue
        with tempfile.TemporaryDirectory() as td:
            for f in (rec0["cold_file"], rec0["hot_file"]):
                t = torch.load(os.path.join(cx["run_dir"], f), weights_only=True)
                x = t[key]
                if mode == "preserve":
                    keep = torch.ones(x.shape[0], dtype=torch.bool)
                    keep[torch.tensor(rec0["preserve_except"], dtype=torch.long)] = False
                    slot = int(keep.nonzero()[0, 0])
                    x = x.clone()
                    x[slot] = (x[slot].float() + 1).to(x.dtype)
                elif mode == "router":  # every id shifted by 1 mod 256: tokens whose 8th-9th gap is inside the band stay exempt, the rest must fail
                    x = (x.long() + 1).remainder(256).to(x.dtype)
                elif mode == "add":  # zero-valued outputs (U22 reset): add 1
                    x = (x.float() + 1).to(x.dtype)
                else:
                    x = (x.float() * 1.2).to(x.dtype) if x.is_floating_point() else x + 1
                t[key] = x
                torch.save(t, os.path.join(td, f))
            items, _ = J.judge_gate("p3", tol, golden, td, dict(cx["dmeta"], records=[rec0]), cx["cd"])
        it = items[0]
        out.append({"unit": unit, "shape": shape, "record": rid, "type": it["type"], "key": key, "mode": mode, "detected": not it["pass"],
                    "failed_checks": [ch["name"] for ch in it["checks"] if not ch["pass"]]})
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------
# coverage tables
# ----------------------------------------------------------------------------------------------------------------------------------------------
def passed_pairs(units: list[dict], lenient: bool = False) -> set:
    """(unit, shape) pairs with a PASS verdict from a non-stale run (lenient: stale runs with a PASS verdict count too)."""
    out = set()
    for u in units:
        ok = u["status"] == "PASS" or (lenient and u["status"] == "STALE" and u.get("stale_verdict") == "PASS")
        if not ok:
            continue
        sparse_decode = u["unit"] == "U10" and str(u.get("input_set", "")).startswith("L") and u["shape"] == "decode"
        mtp_mixer = u["unit"] == "U15" and u.get("golden_kind") == "mtp"
        out.add((u["unit"], "decode@sparse" if sparse_decode else ("decode@mtp" if mtp_mixer else u["shape"])))
    return out


def op_coverage(oplist: dict, passed: set, host_ok: bool) -> list[dict]:
    ops = []
    for group, lst in oplist.items():
        if not isinstance(lst, list):
            continue
        for e in lst:
            oid = e.get("id")
            if oid is None or "ref" in e:  # `moe` entries are references to moe_block; the note entry has no id
                continue
            units = OP_UNITS.get(oid)
            ent = {"id": oid, "group": group, "op": e.get("op"), "units": units, "missing": [], "status": None}
            if units is None:
                ent["status"] = "UNMAPPED"
            elif units == ["HOST"]:
                ent["status"] = "HOST_COVERED" if host_ok else "UNCOVERED"
                ent["note"] = "host op (design 6.2 A-3): CPU selfcheck out/ngram_host_selfcheck.json, not an NPU measurement"
            elif oid in MTP_OP_REQ:
                ent["missing"] = [f"{u}:{s}" for u, s in MTP_OP_REQ[oid] if (u, s) not in passed]
                ent["status"] = None  # completed below: e4 needs every b* / a13* op covered
            else:
                req = [(u, s) for u in units for s in REQUIRED_SHAPES.get(u, ["?"])]
                ent["missing"] = [f"{u}:{s}" for u, s in req if (u, s) not in passed]
                ent["status"] = "COVERED" if not ent["missing"] else ("PARTIAL" if len(ent["missing"]) < len(req) else "UNCOVERED")
            ops.append(ent)
    for ent in ops:
        if ent["id"] in MTP_OP_REQ:
            deps = [o["id"] for o in ops if o["group"] in MTP_BLOCK_GROUPS and o["status"] not in ("COVERED", "HOST_COVERED")]
            ent["missing"] += [f"e4 (mtp_block = same layer class and shapes): op {d} not covered" for d in deps]
            ent["note"] = "e1-e3 = U17, e5 = U15 with MTP0 weights, e6 = U16, e4 = the b* / a13* ops (same programs and shapes, design 3); MTP-weight block values are a P4 layer-gate check"
            ent["status"] = "COVERED" if not ent["missing"] else "PARTIAL"
    return ops


def exact_checks_coverage(tol: dict, units: list[dict], passed: set) -> list[dict]:
    sel = [u for u in units if u["status"] not in ("NO_RECORD", "UNPLANNED", "STALE", "RECORD_ONLY")]
    ch = lambda f: bool(sel) and all(f(u) for u in sel)  # noqa: E731
    need = lambda pairs: [f"{u}:{s}" for u, s in pairs if (u, s) not in passed]  # noqa: E731
    P3 = [(f"{u}", s) for u in ("U13b",) for s in BUCKETS]
    rules = [
        ("embedding gather", need([("U1", s) for s in ("decode", *BUCKETS)]), "U1 out0 exact vs golden embed_out, out1 exact vs HF repeat"),
        ("router top-8", need([("U13a", "decode"), ("U13r", "decode"), *P3, *[("U13r", s) for s in BUCKETS]]), "router records of the router-on-device units (U13a/U13b out2) and U13r out1: id set vs golden, band 8th-9th gap <= 0.0625"),
        ("indexer selection in dense regime", need([("U10", "decode"), *[("U10", s) for s in BUCKETS]]), "U10 dense regime (c <= 2051): out2 vs golden indexer_scores, exact"),
        ("tail tokens and group->token expansion", need([("U10", "decode@sparse"), ("U10", "P256_c1"), ("U10", "P256_c4352"), ("U21", "dense_decode")]),
         "U10 sparse out0/out1/out3 vs expansion of the NPU's own groups + HF tail, dense out0/out1/out3 vs HF; U21 exact"),
        ("KV cache / GDN state previous-slot preservation", need([("U5", "decode"), *[("U6", s) for s in BUCKETS], ("U8", "decode"), *[("U8", s) for s in BUCKETS], ("U9", "decode"), *[("U9", s) for s in BUCKETS],
                                                                  ("U22", "kv"), ("U22", "ck"), ("U22", "gdn"), ("U22", "ple")]),
         "state_preserve records of U5/U6/U8/U9 mutated caches (all slots the call may not write unchanged) and U22 reset exact"),
        ("cold vs hot", [] if ch(lambda u: u.get("cold_hot_bit_identical")) else ["a selected run has cold != hot"], "every selected non-stale run"),
        ("all values finite", [] if ch(lambda u: all(x["pass"] for it in u["items"] for x in it["checks"] if x["name"] == "finite")) else ["a selected run has non-finite values"], "every selected non-stale run"),
        ("compile failures 0", [] if ch(lambda u: u.get("compile_fail") == 0) else ["a selected run has compile_fail != 0"], "selected record compile_fail"),
    ]
    out = []
    for text in tol["exact_checks"]["items"]:
        hit = [r for r in rules if r[0] in text]
        miss, why = (hit[0][1], hit[0][2]) if hit else (["no evidence rule for this item"], "")
        out.append({"item": text, "covered": not miss, "missing": miss, "evidence": why})
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task-dir", default="/root/ksh/handoff/serving/task103")
    ap.add_argument("--out", default=None, help="default <task>/out/p3_draft_<UTC>.json (never overwritten)")
    ap.add_argument("--expect-tol-sha", default=J.TOL_SHA256_EXPECTED)
    ap.add_argument("--freeze-sha-file", default=FREEZE_FILE)
    ap.add_argument("--golden-manifest", default=GOLDEN_MANIFEST)
    ap.add_argument("--no-controls", action="store_true", help="skip the negative controls")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task_dir)
    out = os.path.abspath(a.out or f"{task}/out/p3_draft_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    if os.path.exists(out):
        print(f"[build_p3] output exists, not overwritten: {out}", file=sys.stderr)
        return 2
    refs_root = f"{task}/out/p3_refs"
    code_root = os.path.dirname(HERE)
    try:
        tol, tol_sha = J.load_tol(f"{task}/out/tol_{NAME}.json", a.expect_tol_sha)
        golden = J.Golden(a.golden_manifest, tol["basis"]["golden_manifest_sha256"])
    except J.JudgeInputError as e:
        print(f"[build_p3] INPUT ERROR: {e}", file=sys.stderr)
        return 2
    with open(a.freeze_sha_file, encoding="utf-8") as f:
        m = re.search(r"\b[0-9a-f]{64}\b", f.read())
    freeze_now = m.group(0) if m else None

    runs = discover_runs(f"{task}/out/p3_runs")
    groups: dict[tuple, list] = {}
    unreadable = []
    for name, d, meta, err in runs:
        if meta is None:
            unreadable.append({"run_dir": name, "error": err})
            continue
        run, args = meta.get("run", {}), meta.get("run", {}).get("args", {})
        key = (run.get("unit") or split_name(name)[0], run.get("shape") or split_name(name)[1], str(run.get("layer")), args.get("golden_kind"), args.get("input_set"))
        groups.setdefault(key, []).append((name, d, meta, err))
    units = []
    for key in sorted(groups, key=str):
        grp = sorted(groups[key], key=lambda r: split_name(r[0])[2] or r[0])
        attempts = [attempt_summary(*r) for r in grp]
        name, d, meta, _ = grp[-1]
        try:
            u = process_run(name, d, meta, attempts, golden, tol, task, code_root, refs_root)
        except Exception as e:  # noqa: BLE001 - one broken run must not hide the others
            u = {"unit": key[0], "shape": key[1], "layer": key[2], "input_set": key[4], "run_dir": name, "attempts": attempts, "items": [], "info_items": [], "status": "FAIL",
                 "notes": [f"builder exception {type(e).__name__}: {str(e)[:300]}"], "traceback": traceback.format_exc()[-2000:]}
        units.append(u)
        bad = [k for k, v in (u.get("item_kinds") or {}).items() if v != "PASS"]
        print(f"[build_p3] {u['unit']:9s} {u['shape']:18s} L{u.get('layer')} {u.get('input_set')} {u['status']:12s} {u.get('stale_verdict') or '':12s} run={u['run_dir']} non-pass={bad} {u.get('notes') or ''}", flush=True)

    # env / pins
    freeze_runs = sorted({u.get("env_freeze_sha256") for u in units if u.get("env_freeze_sha256")})
    env = {"freeze_sha256_in_runs": freeze_runs, "freeze_sha256_now": freeze_now, "freeze_file": a.freeze_sha_file, "all_runs_match_current": bool(freeze_runs) and freeze_runs == [freeze_now]}
    # P0 op list
    oplist_path = f"{task}/P0_OPLIST.json"
    oplist = read_json(oplist_path)
    p0 = read_json(f"{task}/out/p0_{NAME}.json")
    p0_sha = (p0.get("op_list") or {}).get("sha256")
    oplist_sha = J.sha256_file(oplist_path)
    try:
        host_ok = bool(read_json(f"{task}/out/ngram_host_selfcheck.json").get("passed"))
    except (OSError, ValueError):
        host_ok = False
    passed, passed_len = passed_pairs(units), passed_pairs(units, lenient=True)
    ops = op_coverage(oplist, passed, host_ok)
    ops_len = op_coverage(oplist, passed_len, host_ok)
    uncovered = [o for o in ops if o["status"] not in ("COVERED", "HOST_COVERED")]
    uncovered_len = [o for o in ops_len if o["status"] not in ("COVERED", "HOST_COVERED")]
    executed = sorted({(u["unit"], u["shape"]) for u in units if u["status"] not in ("NO_RECORD", "UNPLANNED", "RECORD_ONLY")})
    required = sorted((u, s) for u, ss in REQUIRED_SHAPES.items() for s in ss)
    missing_shapes = [f"{u}:{s}" for u, s in required if (u, s) not in passed and (u, s) not in set(executed)]
    missing_len = [f"{u}:{s}" for u, s in required if (u, s) not in passed_len and (u, s) not in set(executed)]
    executed_not_pass = [f"{u}:{s}" for u, s in executed if (u, s) not in passed and (u, s) in {(x["unit"], x["shape"]) for x in units if x["status"] != "STALE"}]
    extra_shapes = [f"{u}:{s}" for u, s in executed if s not in REQUIRED_SHAPES.get(u, []) and s not in OPTIONAL_SHAPES.get(u, [])]
    exact = exact_checks_coverage(tol, units, passed)
    exact_len = exact_checks_coverage(tol, [u for u in units if u["status"] != "STALE"] + [dict(u, status="PASS") for u in units if u["status"] == "STALE" and u.get("stale_verdict") == "PASS"], passed_len)
    stale_units = [u for u in units if u["status"] == "STALE"]
    # compile failures
    cfdir = f"{task}/out/compile_failures"
    cf_links = {x: len(os.listdir(os.path.join(cfdir, x))) for x in sorted(os.listdir(cfdir))} if os.path.isdir(cfdir) else {}
    real = [u for u in units if u["status"] not in ("NO_RECORD", "UNPLANNED", "RECORD_ONLY")]
    cf = {"selected_records_total": sum(int(u.get("compile_fail") or 0) for u in real),
          "all_attempts_total": sum(int(x.get("compile_fail_total") or 0) for u in units for x in u.get("attempts", [])),
          "attempts_with_compile_fail": [f"{u['unit']}/{x['run_dir']}" for u in units for x in u.get("attempts", []) if x.get("compile_fail_total")],
          "failure_link_entries_per_unit_dir": cf_links, "policy": "the latest attempt of each (unit, shape, layer, golden, input) decides; failed earlier attempts are listed, not hidden"}
    # collective
    ccount = [u for u in units if u.get("collective")]
    collective = {"design_totals": DESIGN_TOTALS, "design_per_call_table": DESIGN_COLLECTIVES,
                  "execution_count_verified": False, "note": "all values are static design values x runner calls_ok; no execution counter was read (design 5.3 step 3 not run): 실행 계수 미확인",
                  "per_unit": [{"unit": u["unit"], "shape": u["shape"], **{k: u["collective"][k] for k in ("design_per_call", "static_per_call_in_record", "dsl_sites_per_call", "calls", "issues")}} for u in ccount],
                  "issues": [f"{u['unit']}:{u['shape']}: {i}" for u in ccount for i in u["collective"]["issues"]]}
    kd = os.path.join(code_root, "kernels")
    code = {"judge.py": sha_of(os.path.join(HERE, "judge.py")), "build_p3.py": sha_of(os.path.abspath(__file__)), "runner/run_unit.py": sha_of(os.path.join(code_root, "runner", "run_unit.py")),
            "kernels": {f: sha_of(os.path.join(kd, f)) for f in sorted(os.listdir(kd)) if f.endswith(".py") and not f.startswith("sim_")}}

    negc = [] if a.no_controls else negative_controls(units, golden, tol)
    fail_units = [u for u in units if u["status"] == "FAIL"]
    reasons = []
    if fail_units:
        reasons.append("FAIL units: " + ", ".join(f"{u['unit']}:{u['shape']}" for u in fail_units))
    if collective["issues"]:
        reasons.append("collective cross-check issues: " + "; ".join(collective["issues"][:6]))
    if not env["all_runs_match_current"]:
        reasons.append("env freeze sha of the runs != current freeze file")
    if p0_sha != oplist_sha:
        reasons.append(f"P0_OPLIST.json sha {oplist_sha} != p0 artifact op_list sha {p0_sha}")
    if any(n.get("detected") is False for n in negc):
        reasons.append("negative control not detected (the judge passed a corrupted tensor): " + ", ".join(f"{n['unit']}:{n['shape']}:{n['key']}" for n in negc if n.get("detected") is False))
    gaps, other_attempts = [], []
    for u in units:
        required_shape = u["shape"] in REQUIRED_SHAPES.get(u["unit"], [])
        if u["status"] in ("NO_RECORD", "UNPLANNED") and not required_shape:
            other_attempts.append(f"{u['unit']}:{u['shape']} {u['status']} (shape is not in the design list nor in the spec shapes; earlier probe)")
            continue
        if u["status"] in ("PRECONDITION", "UNPLANNED", "NO_RECORD", "STALE"):
            extra = f"stale_verdict={u.get('stale_verdict')}, kernel newer: {[x.get('file', '').rsplit('/', 1)[-1] + '@' + x.get('mtime_utc', '') for x in u.get('kernel_newer_than_run', [])]}" if u["status"] == "STALE" else (u.get("notes") or [k for k, v in (u.get("item_kinds") or {}).items() if v != "PASS"])
            gaps.append(f"{u['unit']}:{u['shape']} ({u.get('input_set')}) {u['status']} {extra}")
    if uncovered:
        gaps.append(f"{len(uncovered)} P0 ops not fully covered: " + ", ".join(o["id"] for o in uncovered))
    if missing_shapes:
        gaps.append(f"{len(missing_shapes)} design (unit:shape) pairs without a passing non-stale run: " + ", ".join(missing_shapes))
    gaps += [f"exact check not covered: {e['item']} (missing {e['missing']})" for e in exact if not e["covered"]]
    status = "FAIL" if reasons else ("INCOMPLETE" if gaps else "PASS")
    decisions = [
        "collective: counts are static design values only (no execution counter, design 5.3 step 3); the gate field needs 실제로 센 횟수 or an explicit lead decision to accept design values + kernel-text call sites",
        "U15 mixer tol row is [INFERENCE] (indexed_attention hc_out, layer 39 type): no pinned mixer row in the tol file",
        "U22 (state reset) has no golden data input: judge.py got `input_source_exempt_reason` (p3, type exact only) so the golden-input check is replaced by a recorded reason; the exact check compares with an independent zero reference",
        "MoE value is judged by the *_inj units (golden routing injected, tol moe_fp8_experts); router selection by U13a/U13b out2 and U13r out1 (band rule); the router-on-device MoE value is recorded only (info_items)",
        "U11a/b/c inputs are built from the golden indexer_idx (HF selection), so `injected_sparse_indices` is true by construction (tol sparse_attn_block precondition)",
    ]
    if stale_units:
        decisions.append("stale runs (kernel module or spec.py modified after the run start; judged for information in stale_verdict, not counted): " + ", ".join(f"{u['unit']}:{u['shape']}" for u in stale_units))
    limitations = [
        "collective counts are static design values x runner calls_ok (design 111 per decode token, about 242~243 per prefill chunk); no execution counter was read (design 5.3 step 3 not run): 실행 계수 미확인",
        "MTP block (e4): the MTP layer is the same decoder-layer class and is covered by the b* / a13* ops with the same programs and shapes (design 3, lead decision 2026-12-08); a block value check with MTP weights belongs to the P4 layer gate (MTP layer type)",
        "U19 and U21 batch256 are engine host operations (engine.py docstring), not NPU-required shapes; the U21 batch256 run was B=1 (indexer.py:693) and is recorded only, not judged",
        "U15 mixer tol row (indexed_attention hc_out, layer-39 type) is [INFERENCE]: no pinned mixer row in the tol file; the MTP0 mixer uses the same row",
        "U22 state reset has no data input: input_source_exempt_reason replaces the golden-input check (lead decision); the exact check compares with an independent zero reference",
        "MoE values are judged with the golden routing injected (U13a_inj / U13b_inj, tol moe_fp8_experts); router-on-device selection is judged by the band rule (U13a/U13b out2, U13r out1); the router-on-device MoE value and router weights are recorded only",
        "U11a/b/c inputs are built from the golden indexer_idx, so injected_sparse_indices is true by construction",
        "U10 sparse rows are judged by the DEC-081 band rule (delta_layer 0.12); expansion and tail are exact against the NPU's own groups plus the HF tail",
        "state_preserve checks stray writes outside the slots a call may write; earlier-written content exists only where the unit input holds it (U9 earlier compressed keys, U5 state slot)",
    ]
    doc_extra = {"limitations": limitations, "excluded_required_shapes": {u: {"shapes": list(v[:-1]), "reason": v[-1]} for u, v in EXCLUDED_SHAPES.items()},
                 "record_only_runs": [f"{u['unit']}:{u['shape']} {u['run_dir']}" for u in units if u["status"] == "RECORD_ONLY"]}
    doc = {
        **doc_extra,
        "gate": "p3", "name": NAME, "task": tol.get("task"), "status": status, "draft": True, "utc": utc_now(), "status_reasons": reasons, "gaps": gaps,
        "tol": {"file": f"{task}/out/tol_{NAME}.json", "sha256": tol_sha},
        "golden": {"manifest": a.golden_manifest, "sha256": golden.sha},
        "env": env, "judge": {"file": os.path.join(HERE, "judge.py"), "sha256": code["judge.py"]}, "code_sha256": code,
        "selection_policy": "latest run (UTC suffix of the run dir) per (unit, shape, layer, golden kind, input set) decides; STALE = a kernel file of the run (module, spec.py) is newer than the run start",
        "references": {"dir": refs_root, "note": "src ref tensors = spec.reference (HF modules) on inputs rebuilt and sha-verified against the runner's recorded inputs; see unit.reference"},
        "units": units, "unreadable_runs": unreadable,
        "op_list": {"file": oplist_path, "sha256": oplist_sha, "p0_recorded_sha256": p0_sha, "match": p0_sha == oplist_sha},
        "op_coverage": ops, "uncovered_ops": [{k: o[k] for k in ("id", "group", "units", "status", "missing")} for o in uncovered],
        "shape_coverage": {"required": [f"{u}:{s}" for u, s in required], "passed": sorted(f"{u}:{s}" for u, s in passed), "missing_never_run": missing_shapes,
                           "run_but_not_passing": executed_not_pass, "run_not_in_required_list": extra_shapes,
                           "optional_shapes_not_blocking": OPTIONAL_SHAPES, "input_sets_used": sorted({str(u.get("input_set")) for u in units}),
                           "provisional_names": "shape names of unit U19 (no module yet) are provisional"},
        "non_blocking_failed_attempts": other_attempts,
        "if_stale_runs_were_accepted": {"uncovered_ops": [o["id"] for o in uncovered_len], "missing_shapes": missing_len, "exact_not_covered": [e["item"] for e in exact_len if not e["covered"]],
                                        "stale_units": [f"{u['unit']}:{u['shape']}:{u.get('stale_verdict')}" for u in stale_units]},
        "exact_checks": exact, "compile_fail": cf, "collective": collective, "decisions_needed": decisions, "negative_controls": negc,
        "summary": {"units": len(units), "pass": sum(u["status"] == "PASS" for u in units), "fail": len(fail_units), "stale": len(stale_units),
                    "stale_pass": sum(u.get("stale_verdict") == "PASS" for u in stale_units), "stale_fail": sum(u.get("stale_verdict") not in (None, "PASS") for u in stale_units),
                    "precondition": sum(u["status"] == "PRECONDITION" for u in units), "unplanned": sum(u["status"] == "UNPLANNED" for u in units),
                    "no_record": sum(u["status"] == "NO_RECORD" for u in units), "ops": len(ops), "ops_uncovered": len(uncovered)},
    }
    J.write_new(out, doc)
    print(f"[build_p3] p3 draft {status} units={len(units)} pass={doc['summary']['pass']} fail={len(fail_units)} stale={len(stale_units)} ops_uncovered={len(uncovered)}/{len(ops)} -> {out}")
    final = f"{task}/out/p3_{NAME}.json"
    if status == "PASS":
        if os.path.exists(final):
            print(f"[build_p3] final artifact exists, not overwritten: {final}", file=sys.stderr)
            return 2
        J.write_new(final, dict(doc, draft=False, draft_file=out))
        print(f"[build_p3] p3 final PASS written -> {final}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
