# Run (server, submitted by the conductor; host simulator on CPU, no NPU, NOT executed by the author):
#   /root/ksh/tools/job run -n t103_sim_bf16v --npu none --rss-cap 24G --timeout 60m --task TASK-103 -- bash /root/ksh/handoff/serving/task103/run_sim_bf16.sh --threads 4 --out /root/ksh/handoff/serving/task103/out/sim_bf16_variants.json
#   golden inputs (real layer activations + converter layout files, units U4/U7/U13 on layer 2, U8/U12 on layer 3, U16 shared): add `--golden --input M0`.
#   one unit/shape per job (KN-022): `--units U13b --shapes P256`.
"""TASK-103 P3 host-simulator check of bf16_variants.py (design P1_DESIGN_DRAFT.md v2.1 section 3 V units U4 U7 U8 U12 U13a U13b U16).

For every (unit, shape): build the TCL kernel (`UNITS[u].build`), wrap it with `furiosa.torch.kernel` and call it on CPU tensors (host
simulator, designed in furiosa/torch/_module/kernel.py:528-560), compare the outputs with the HF-module reference of bf16_variants.py
(`reference`, independent of the kernel code, KN-002) using rel_l2 = ||a-b|| / ||b|| and rel_max = max|a-b| / max|b| (float64; same definitions as
serving/qwen4_port/judge/judge.py:200-210), and judge them with the values of the tol file selected by `UnitSpec.tol_keys`:
  rel_l2   <= tol_keys[0] (unit-alone checks use the rel_l2 of the block the unit belongs to; block-level judging is the runner's job)
  rel_max  <= tol_keys[1] (the p4 `rel_max_loose` of that block)
  U16      : p5 rule (tol p5_model.rule): argmax may differ from the reference only where the reference top1-top2 margin <= margin_m;
             rel_l2 / rel_max are recorded only.
  U13a/b   : tokens whose reference router logit gap (8th - 9th) <= 0.0625 (tol p3_op.router band) may route differently, so they are
             excluded from the judged metrics (recorded separately: `rel_l2_all`, `band_tokens`); synthetic inputs avoid the band.
Also counted for real: explicit collectives in the built kernel DSL text (regex over `Kernel.dsl`) against the design value per shape
(bf16_variants.COLLECTIVES_BY_SHAPE); weight-layout shapes/dtypes against layout_manifest.json (golden mode) and LAYOUT_EXPECT.

Every step is written to --out immediately (atomic replace). Exit codes: 0 all judged checks pass, 1 a check or step failed, 2 tol sha mismatch.
Synthetic inputs are seeded (--seed). With --golden: layer activations come from HF modules run on the real layer
(golden/stream_driver.py `_build_layer`, hyper-connection `attn_hyper_connection` / `mlp_hyper_connection` of golden_v1 layer streams),
kernel weights from sdk_layout chip files (cat over chips by manifest shard_axis), reference weights from the HF layer itself (so the
converter layout is checked end to end). U12 golden: gate real, weighted_v synthetic (the attention core is not stored in golden_v1);
U7 golden: core and z captured from a forward hook on the HF gated norm (one-shot, cache=None).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "golden"))  # stream_driver (golden mode only)

TOL_DEFAULT = "/root/ksh/handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json"
TOL_SHA256_EXPECTED = "6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931"
OUT_DEFAULT = "/root/ksh/handoff/serving/task103/out/sim_bf16_variants.json"
GOLDEN_DEFAULT = "/root/.cache/huggingface/ksh/t103/golden_v1"
LAYOUT_DEFAULT = "/root/.cache/huggingface/ksh/t103/sdk_layout"
SNAPSHOT_DEFAULT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
DEFAULT_SHAPES = {"U4": ["decode", "P256"], "U7": ["decode", "P256"], "U8": ["decode", "P256"], "U12": ["decode", "P256"],
                  "U13a": ["decode"], "U13b": ["P256"], "U16": ["decode"]}
ROUTER_BAND = 0.0625  # tol p3_op.router: gold 8th-9th logit gap <= 0.0625 is exempt
COLLECTIVE_RE = re.compile(r"\b(all_reduce|all_gather|reduce_scatter|all_to_all|chip_shuffle)\b")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Report:
    """JSON report flushed after every step (atomic replace)."""

    def __init__(self, path: str, argv: list[str]):
        self.path = path
        self.doc = {"task": "TASK-103", "script": "sim_bf16_variants.py", "argv": argv, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def step(self, name: str, ok: bool, **kv) -> dict:
        rec = {"step": name, "ok": ok, "t": time.strftime("%H:%M:%S"), **kv}
        self.doc["steps"].append(rec)
        self.flush()
        print(f"[sim] {name} ok={ok} " + json.dumps({k: v for k, v in kv.items() if k in ("error", "judged", "rel_l2", "seconds")}, default=str), flush=True)
        return rec

    def flush(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.doc, f, indent=1, default=str)
        os.replace(tmp, self.path)


def tensor_metrics(a, b) -> dict:
    """rel_l2 = ||a-b||/||b||, rel_max = max|a-b|/max|b| in float64 (judge.py:200-210); nonfinite = count of non-finite entries of a."""
    import torch

    a64, b64 = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    nonfinite = int((~torch.isfinite(a64)).sum())
    d = a64 - b64
    nd, ng = float(d.norm()), float(b64.norm())
    maxd, maxg = float(d.abs().max()), float(b64.abs().max())
    return {"rel_l2": nd / ng if ng else (0.0 if nd == 0 else math.inf), "rel_max": maxd / maxg if maxg else (0.0 if maxd == 0 else math.inf),
            "nonfinite": nonfinite, "numel": int(a64.numel())}


def tol_at(tol: dict, path: tuple) -> float:
    cur = tol
    for k in path:
        cur = cur[k]
    return float(cur)


def load_layer_state(layout_dir: str, manifest: dict, unit: str, keys) -> dict:
    """SDK global arrays of `keys` of one converter unit: chip files concatenated along the manifest shard_axis (replicated: chip 0)."""
    import torch
    from safetensors import safe_open

    ents = [e for e in manifest["units"][unit]["entries"] if e["out_key"] in keys]
    out = {}
    for k in keys:
        pieces = sorted((e for e in ents if e["out_key"] == k), key=lambda e: e["chip"])
        if len(pieces) != manifest["num_chips"]:
            raise KeyError(f"{unit}:{k} has {len(pieces)} chip entries in the manifest")
        tensors = []
        for e in pieces:
            with safe_open(os.path.join(layout_dir, e["file"]), framework="pt") as f:
                tensors.append(f.get_tensor(k))
        ax = pieces[0]["shard_axis"]
        out[k] = tensors[0] if ax is None else torch.cat(tensors, dim=ax)
    return out


def layout_check(manifest: dict, unit: str, keys, expect: dict) -> dict:
    """Compare manifest entries (global_shape, dtype, unverified) with bf16_variants.LAYOUT_EXPECT; returns the counted mismatches."""
    bad, unverified = [], []
    for k in keys:
        es = [e for e in manifest["units"][unit]["entries"] if e["out_key"] == k]
        if not es:
            bad.append({"key": k, "problem": "missing in manifest"})
            continue
        shp, dt = expect[k]
        for e in es:
            if tuple(e["global_shape"]) != tuple(shp) or e["dtype"] != dt:
                bad.append({"key": k, "chip": e["chip"], "manifest": [e["global_shape"], e["dtype"]], "expected": [list(shp), dt]})
            if e.get("unverified"):
                unverified.append(k)
    return {"checked": len(keys), "mismatches": bad, "unverified_tensors": sorted(set(unverified))}


class GoldenSource:
    """Real-layer activations for golden mode (HF modules, one layer resident at a time)."""

    def __init__(self, args):
        import torch
        import stream_driver as sd

        self.torch, self.sd, self.args = torch, sd, args
        self.cfg = sd.load_text_config(args.snapshot)
        self.drv = sd.Qwen4StreamDriver(self.cfg, sd.SafetensorsWeightSource(args.snapshot, self.cfg))
        self._layers: dict[int, object] = {}

    def layer(self, idx: int):
        if idx not in self._layers:
            self._layers.clear()  # one layer in memory
            self._layers[idx] = self.drv._build_layer(idx)
        return self._layers[idx]

    def _pt(self, f: str):
        return self.torch.load(os.path.join(self.args.golden_dir, self.args.input, f), weights_only=True)

    def runner_golden(self, unit: str, layer_idx: int) -> dict:
        """The golden dict exactly as runner/run_unit.py `load_golden` hands it to make_inputs: all tensors of golden_v1 layer_NN.pt (or final.pt for U16) plus
        `embed_out` and (layer >= 1) `prev_hc_out`. The kernel activations are derived from it inside bf16_variants.make_inputs (same code path as the NPU runner)."""
        if unit == "U16":
            out = dict(self._pt("final.pt"))
            out.setdefault("embed_out", self._pt("embed.pt")["embed_out"])
            return out
        out = dict(self._pt(f"layer_{layer_idx:02d}.pt"))
        out.setdefault("embed_out", self._pt("embed.pt")["embed_out"])
        if layer_idx >= 1:
            out["prev_hc_out"] = self._pt(f"layer_{layer_idx - 1:02d}.pt")["hc_out"]
        return out


def run_unit(rep: Report, args, tol: dict, B, unit: str, shape, manifest, golden_src, ft) -> bool:
    import torch

    spec = B.UNITS[unit]
    name = f"{unit}/{shape.name}"
    T = shape.params["T"]
    t0 = time.time()
    kind = {"U4": "gdn", "U7": "gdn", "U8": "attn", "U12": "attn", "U13a": "moe", "U13b": "moe", "U16": "lm_head"}[unit]
    layer_idx = {"gdn": args.gdn_layer, "attn": args.attn_layer, "moe": args.moe_layer, "lm_head": -1}[kind]
    golden, hf_layer, extra, layer_state = None, None, {}, None
    try:
        if args.golden:
            golden = golden_src.runner_golden(unit, layer_idx)
            hf_layer = None if unit == "U16" else golden_src.layer(layer_idx)  # reference weights come from the HF layer itself (checkpoint), not from the converter files
            if hf_layer is not None and hf_layer.ple is not None:
                raise ValueError("golden layer with PLE (idx 1) is not supported by this check; use another layer")
            lunit = "shared" if unit == "U16" else f"L{layer_idx:02d}"
            keys = B.UNIT_LAYOUT_KEYS[unit]
            lc = layout_check(manifest, lunit, keys, B.LAYOUT_EXPECT)
            rep.step(f"{name}:layout_check", not lc["mismatches"], unit_file=lunit, **lc)
            if lc["mismatches"]:
                return False
            all_keys = list(dict.fromkeys(e["out_key"] for e in manifest["units"][lunit]["entries"]))  # the runner loads every key of the unit file
            layer_state = load_layer_state(args.layout_dir, manifest, lunit, all_keys)
            gold_key = {"U7": "block_out", "U12": "block_out", "U13a": "mlp_out", "U13b": "mlp_out"}.get(unit)
            if gold_key:  # independent check of the derived kernel inputs: the unit output must reproduce the stored golden block/mlp output
                extra["gold_out"] = (gold_key, B.select_rows(golden[gold_key], T))
            if unit == "U16":
                hf_layer = None
            if unit in ("U8", "U12") and hf_layer is not None and not hasattr(hf_layer, "self_attn"):
                raise ValueError(f"layer {layer_idx} is not a full-attention layer")
            if unit in ("U4", "U7") and hf_layer is not None and not hasattr(hf_layer, "linear_attn"):
                raise ValueError(f"layer {layer_idx} is not a linear-attention layer")
        t_in = time.time()
        inputs = spec.make_inputs(shape, layer_state, golden)
        make_s = time.time() - t_in
        t_b = time.time()
        built = spec.build(shape)
        build_s = time.time() - t_b
        dsl = getattr(built, "dsl", "")
        counted = len(COLLECTIVE_RE.findall(dsl)) if dsl else None
        design = B.COLLECTIVES_BY_SHAPE[unit][shape.name]
        rep.step(f"{name}:build", True, seconds=round(build_s, 2), dsl_chars=len(dsl), dsl_collective_mentions=counted, design_collectives=design,
                 collectives_per_call_spec=spec.collectives_per_call, collectives_for_shape_spec=spec.collectives_for(shape.name)[0])
        op = ft.kernel(built)
        t_k = time.time()
        raw = op(*inputs)
        kern_s = time.time() - t_k
        got = B.OBSERVE[unit](shape, inputs, raw)
        t_r = time.time()
        with torch.no_grad():
            ref = spec.reference(shape, inputs, hf_layer=hf_layer)
        ref_s = time.time() - t_r
    except Exception as e:  # noqa: BLE001
        rep.step(name, False, judged=False, error=f"{type(e).__name__}: {e}"[:1500], traceback=traceback.format_exc()[-3500:], seconds=round(time.time() - t0, 2))
        return False

    # ---- judge
    checks, metrics = [], {}
    rel_l2_tol = tol_at(tol, spec.tol_keys[0]) if unit != "U16" else None
    rel_max_loose = None
    if unit != "U16" and len(spec.tol_keys) > 1:
        key = spec.tol_keys[1]
        if unit in ("U13a", "U13b") and args.golden and layer_idx % 4 == 3:
            key = ("p4_layer", "indexed_attention", "rel_max_loose", "mlp_out")
        rel_max_loose = tol_at(tol, key)
    band_rows = None
    if unit in ("U13a", "U13b"):
        band_rows = B.router_gap_u13(shape, inputs, hf_layer) <= ROUTER_BAND
    for out_name, g in got.items():
        r = ref[out_name]
        m_all = tensor_metrics(g, r)
        if band_rows is not None and out_name == "out0":
            keep = ~band_rows
            m = tensor_metrics(g[keep], r[keep]) if bool(keep.any()) else m_all
            m["band_tokens"], m["tokens"] = int(band_rows.sum()), int(band_rows.numel())
            m["rel_l2_all"] = m_all["rel_l2"]
        else:
            m = m_all
        metrics[out_name] = m
        checks.append({"name": f"{out_name}.finite", "measured": m_all["nonfinite"], "threshold": 0, "ok": m_all["nonfinite"] == 0})
        if rel_l2_tol is not None:
            checks.append({"name": f"{out_name}.rel_l2", "measured": m["rel_l2"], "threshold": rel_l2_tol, "ok": m["rel_l2"] <= rel_l2_tol})
        if rel_max_loose is not None:
            checks.append({"name": f"{out_name}.rel_max_loose", "measured": m["rel_max"], "threshold": rel_max_loose, "ok": m["rel_max"] <= rel_max_loose})
    if unit == "U16":
        margin_m = tol_at(tol, spec.tol_keys[0])
        top2 = ref["out0"].topk(2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        mismatch = got["out0"].argmax(-1) != ref["out0"].argmax(-1)
        bad = mismatch & (margin > margin_m)
        checks.append({"name": "argmax_vs_reference(margin rule)", "measured": int(bad.sum()), "threshold": 0, "ok": int(bad.sum()) == 0,
                       "argmax_mismatch": int(mismatch.sum()), "ref_margin": [float(x) for x in margin], "margin_m": margin_m})
    design = B.COLLECTIVES_BY_SHAPE[unit][shape.name]
    if counted is not None:
        checks.append({"name": "dsl_collective_mentions_vs_design", "measured": counted, "threshold": design, "ok": counted == design,
                       "note": "regex count over Kernel.dsl; a mismatch may be a DSL spelling/inlining difference, check the dsl text before concluding"})
    ok = all(c["ok"] for c in checks)
    rep.step(name, ok, judged=True, metrics=metrics, checks=checks, golden_mode=bool(args.golden), layer=layer_idx if args.golden else None,
             gold_out_check=({"key": extra["gold_out"][0], **tensor_metrics(got["out0"], extra["gold_out"][1])} if "gold_out" in extra and "out0" in got else None),
             seconds=round(time.time() - t0, 2), make_inputs_s=round(make_s, 2), build_s=round(build_s, 2), kernel_s=round(kern_s, 2),
             reference_s=round(ref_s, 2))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--units", default="U4,U7,U8,U12,U13a,U13b,U16")
    ap.add_argument("--shapes", default=None, help="comma list of shape names (decode,P256,...); default per unit: " + json.dumps(DEFAULT_SHAPES))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tol", default=TOL_DEFAULT)
    ap.add_argument("--golden", action="store_true", help="real layer activations (golden_v1) and converter chip files")
    ap.add_argument("--golden-dir", default=GOLDEN_DEFAULT)
    ap.add_argument("--layout-dir", default=LAYOUT_DEFAULT)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--input", default="M0", help="golden input name (S0..S7 128 tokens, M0 700, L0 4608, L1 3000, L2 2200)")
    ap.add_argument("--gdn-layer", type=int, default=2)
    ap.add_argument("--attn-layer", type=int, default=3)
    ap.add_argument("--moe-layer", type=int, default=2)
    args = ap.parse_args()

    rep = Report(args.out, sys.argv)
    if not os.path.isfile(args.tol) or sha256_file(args.tol) != TOL_SHA256_EXPECTED:
        rep.step("tol_check", False, error=f"{args.tol} missing or sha256 != {TOL_SHA256_EXPECTED}")
        return 2
    tol = json.load(open(args.tol))
    rep.step("tol_check", True, tol_sha256=TOL_SHA256_EXPECTED, tol_status=tol.get("status"))

    import torch

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    os.environ["QWEN4_SNAPSHOT"] = args.snapshot
    from spec import load_kernel_module

    B = load_kernel_module("bf16_variants")  # loaded by file path (kernels/spec.py is on sys.path via HERE)
    import furiosa.torch as ft

    fusion = ft.set_multi_chip(2)  # process-global, before any kernel is built or called (tcl/examples/tensor_parallel_mlp.py run(); runner/run_unit.py:598)
    rep.step("env", True, torch=torch.__version__, threads=torch.get_num_threads(), golden=args.golden, input=args.input if args.golden else None,
             FURIOSA_TORCH_PROFILE=os.environ.get("FURIOSA_TORCH_PROFILE"), set_multi_chip=str(fusion), num_chips=2)
    mism = B.check_hf_config(B.hf_text_config())
    rep.step("config_check", not mism, mismatches={k: [str(a), str(b)] for k, (a, b) in mism.items()})
    if mism:
        return 1

    manifest = json.load(open(os.path.join(args.layout_dir, "layout_manifest.json"))) if args.golden else None
    golden_src = GoldenSource(args) if args.golden else None
    wanted = [u for u in args.units.split(",") if u]
    all_ok = True
    for unit in wanted:
        names = args.shapes.split(",") if args.shapes else DEFAULT_SHAPES[unit]
        by_name = {s.name: s for s in B.UNITS[unit].shapes}
        for n in names:
            if n not in by_name:
                rep.step(f"{unit}/{n}", True, judged=False, skipped=f"shape not defined for {unit}")
                continue
            all_ok &= run_unit(rep, args, tol, B, unit, by_name[n], manifest, golden_src, ft)
    judged = [s for s in rep.doc["steps"] if s.get("judged")]
    rep.doc["summary"] = {"judged_steps": len(judged), "passed": sum(1 for s in judged if s["ok"]), "failed": [s["step"] for s in judged if not s["ok"]],
                          "all_ok": all_ok and bool(judged)}
    rep.flush()
    print(f"[sim] summary {json.dumps(rep.doc['summary'])}", flush=True)
    return 0 if rep.doc["summary"]["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
