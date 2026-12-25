# Run (server, submitted by the conductor; host simulator on CPU tensors, no NPU): /root/ksh/tools/job run -n t103_sim_hc --npu none --rss-cap 24G --timeout 60m --task TASK-103 -- bash /root/ksh/handoff/serving/task103/run_sim_hc.sh --golden --threads 4
"""TASK-103 host-simulator check of the HC kernels (kernels/hc.py: U2 HC_pre, U3 HC_post, U15 mixer). Written under a no-run instruction: not executed yet.

What it does (all on the host simulator: CPU tensors through `furiosa.torch.kernel(build(shape))`, `set_multi_chip(2)` first like runner/run_unit.py):
  1. synthetic inputs (fixed seed, hc.SYNTHETIC_SEED): every unit and shape -> kernel output vs `spec.reference` (HF GatedResidual / real HF decoder-layer
     forward), then the composite U2 -> U3 -> U2 -> U3 (attn then mlp HC of one layer, stubbed blocks) vs the HF layer forward.
  2. with --golden: for each --layers entry and each shape the same unit checks on golden_v1 inputs + real sdk_layout weights, plus the composite vs the stored
     golden `hc_out` of the layer (independent of both HF recomputation and the kernels), and U15 on the layer-39 stream vs the stored golden `final.mixed` last row.
Judging: rel_l2 and rel_max (definition of p2_3_noise.py tensor_metrics: ||a-b||/||b||, max|a-b|/max|b|, float64 norms) against the thresholds that the UnitSpec
tol_keys resolve to in tol_qwen4_35b_a3b_fp8.json (sha256 pinned): `p4_layer.<layer type>.hc_out.rel_l2` and `...rel_max_loose.hc_out`. Golden steps use the layer's type
(layer 1 = linear_attention_ple, (layer+1)%4==0 = indexed_attention, else linear_attention); synthetic steps and U15 use the strictest of the three layer types
(the p3 rule `rmsnorm_linear_bf16_small_ops` says "the threshold of the block the op belongs to"; the mixer belongs to no layer). Non-finite values fail.
A host simulator PASS is not evidence for the NPU path (KN-002/KN-006): the p3 gate needs the NPU run through runner/run_unit.py.
Results are rewritten atomically after every step (--out). Exit code: 0 all steps PASS, 1 any FAIL/ERROR, 2 setup error (tol sha, imports, files).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback

TASK_DIR = "/root/ksh/handoff/serving/task103"
TOL_DEFAULT = f"{TASK_DIR}/out/tol_qwen4_35b_a3b_fp8.json"
TOL_SHA256_EXPECTED = "6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931"
OUT_DEFAULT = f"{TASK_DIR}/out/sim_hc.json"
GOLDEN_MANIFEST_DEFAULT = "/root/.cache/huggingface/ksh/t103/golden_v1/golden_manifest.json"
SDK_LAYOUT_DEFAULT = "/root/.cache/huggingface/ksh/t103/sdk_layout"
NUM_CHIPS = 2
LAST_LAYER = 39
LAYER_TYPES = ("indexed_attention", "linear_attention", "linear_attention_ple")
# golden input set per shape: needs >= T rows for prefill shapes (S* has 128 rows, M0 700, L0 4608); decode takes the last row.
GOLDEN_INPUT = {"decode": "S0", "P256": "M0", "P1024": "L0", "P2048": "L0"}
GOLDEN_KEYS = ("hc_out", "block_out", "mlp_out", "ple_out", "embed_out", "prev_hc_out")


class SetupError(Exception):
    """rc 2: nothing (more) can be run."""


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def layer_type_of(layer: int) -> str:
    if layer == 1:
        return "linear_attention_ple"  # PLE layer idx 1 (golden layer_01.pt has ple_out; tol p4_layer.linear_attention_ple)
    return "indexed_attention" if (layer + 1) % 4 == 0 else "linear_attention"  # config layer_types: full attention iff (i+1)%4==0 (P0_HF_READ.md section 1)


# ----------------------------------------------------------------------------------------------------------------------
# report (rewritten atomically after every step)
# ----------------------------------------------------------------------------------------------------------------------
class Report:
    def __init__(self, path: str, header: dict):
        self.path = path
        self.doc = {"header": header, "steps": [], "summary": {}}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.flush()

    def add(self, step: dict) -> None:
        step["n"] = len(self.doc["steps"]) + 1
        step["t"] = utc()
        self.doc["steps"].append(step)
        self.doc["summary"] = self.summary()
        self.flush()
        print(json.dumps({k: step[k] for k in ("n", "kind", "unit", "shape", "source", "status") if k in step}), flush=True)

    def summary(self) -> dict:
        counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
        for s in self.doc["steps"]:
            counts[s.get("status", "ERROR")] = counts.get(s.get("status", "ERROR"), 0) + 1
        return {"steps": len(self.doc["steps"]), **counts}

    def flush(self) -> None:
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.doc, f, indent=1, default=str)
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------------------------------------------------
# tolerance
# ----------------------------------------------------------------------------------------------------------------------
def load_tol(path: str) -> tuple[dict, str]:
    try:
        sha = sha256_file(path)
    except OSError as e:
        raise SetupError(f"cannot read tol file {path}: {e}")
    if sha != TOL_SHA256_EXPECTED:
        raise SetupError(f"tol file sha256 {sha} != pinned {TOL_SHA256_EXPECTED} ({path})")
    with open(path, encoding="utf-8") as f:
        return json.load(f), sha


def thresholds(tol: dict, spec, layer_type: str | None) -> dict:
    """Walk every spec.tol_keys through the tol file (every key must resolve). rel_l2 / rel_max = the numeric keys of `layer_type`
    (None: minimum over the three layer types = strictest)."""
    l2, mx, used = [], [], []
    for keys in spec.tol_keys:
        node = tol
        try:
            for k in keys:
                node = node[k]
        except (KeyError, TypeError) as e:
            raise SetupError(f"tol_keys {'.'.join(keys)} does not resolve in the tol file: {e!r}")
        if isinstance(node, bool) or not isinstance(node, (int, float)):
            continue  # text rule such as p3_op.rmsnorm_linear_bf16_small_ops.rule: existence checked only
        lt = keys[1] if keys[0] == "p4_layer" else None
        if layer_type is not None and lt is not None and lt != layer_type:
            continue
        if keys[-1].endswith("rel_l2"):
            l2.append(float(node))
        elif "rel_max_loose" in keys:
            mx.append(float(node))
        else:
            continue
        used.append(".".join(keys))
    if not l2 or not mx:
        raise SetupError(f"no rel_l2/rel_max threshold resolved for layer_type={layer_type} from {[list(k) for k in spec.tol_keys]}")
    return {"rel_l2": min(l2), "rel_max": min(mx), "layer_type": layer_type or "strictest_of_all", "keys_used": used}


# ----------------------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------------------
def tensor_metrics(torch, got, ref) -> dict:
    """p2_3_noise.py tensor_metrics definition (float64 norms)."""
    if tuple(got.shape) != tuple(ref.shape):
        return {"error": f"shape {tuple(got.shape)} != reference {tuple(ref.shape)}"}
    v, g = got.float(), ref.float()
    d = v - g
    maxg, maxd = float(g.abs().max()), float(d.abs().max())
    ng = float(torch.linalg.vector_norm(g, dtype=torch.float64))
    nd = float(torch.linalg.vector_norm(d, dtype=torch.float64))
    return {
        "max_abs_ref": maxg, "max_abs_diff": maxd,
        "rel_max": maxd / maxg if maxg else None, "rel_l2": nd / ng if ng else None,
        "finite": bool(torch.isfinite(v).all()),
        "bitwise_equal": bool(torch.equal(got, ref)) if got.dtype == ref.dtype else False,
    }


def judge(m: dict, thr: dict) -> bool:
    if "error" in m or m.get("rel_l2") is None or m.get("rel_max") is None:
        return False
    return bool(m["finite"] and m["rel_l2"] <= thr["rel_l2"] and m["rel_max"] <= thr["rel_max"])


def compare(torch, names, outs, refs, thr) -> tuple[dict, bool]:
    if len(outs) != len(names) or len(refs) != len(names):
        return {"error": f"output count {len(outs)} / reference count {len(refs)} != {len(names)}"}, False
    res, ok = {}, True
    for n, o, r in zip(names, outs, refs):
        m = tensor_metrics(torch, o, r)
        m["pass"] = judge(m, thr)
        res[n] = m
        ok = ok and m["pass"]
    return res, ok


# ----------------------------------------------------------------------------------------------------------------------
# golden / layer state (same conventions as runner/run_unit.py load_golden / load_layer_state)
# ----------------------------------------------------------------------------------------------------------------------
class Golden:
    def __init__(self, torch, manifest_path: str, expected_sha: str):
        self.torch = torch
        sha = sha256_file(manifest_path)
        if sha != expected_sha:
            raise SetupError(f"golden manifest sha256 {sha} != tol basis {expected_sha} ({manifest_path})")
        with open(manifest_path, encoding="utf-8") as f:
            self.man = json.load(f)
        self.root = os.path.dirname(os.path.abspath(manifest_path))
        self.sha = sha
        self._verified: set[str] = set()
        self._cache: dict = {}

    def _load(self, rec: dict) -> dict:
        path = os.path.join(self.root, rec["file"])
        if path not in self._verified:
            if sha256_file(path) != rec["sha256"]:
                raise SetupError(f"golden file sha256 differs from the manifest: {path}")
            self._verified.add(path)
        return self.torch.load(path, weights_only=True)

    def layer(self, inp: str, layer: int) -> dict:
        """golden dict handed to hc.make_inputs_*: the HC-relevant tensors of layer_NN.pt + embed_out + (layer >= 1) prev_hc_out."""
        key = (inp, layer)
        if key in self._cache:
            return self._cache[key]
        full = self._load(self.man["layers"][str(layer)][inp])
        out = {k: full[k] for k in GOLDEN_KEYS if k in full}
        del full
        if "embed_out" not in out:
            out["embed_out"] = self._load(self.man["embed"][inp])["embed_out"]
        if layer >= 1:
            out["prev_hc_out"] = self._load(self.man["layers"][str(layer - 1)][inp])["hc_out"]
        if len(self._cache) >= 3:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = out
        return out

    def final_mixed(self, inp: str):
        return self._load(self.man["final"][inp])["mixed"]


def tensor_sha256(torch, t) -> str:
    return hashlib.sha256(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def load_layer_state(torch, sdk_dir: str, unit: str, prefixes: tuple[str, ...]) -> dict:
    """{out_key: tensor} of the HC keys of one unit (L00..L39 or shared); HC tensors are replicated (shard_axis null): chip 0 taken, chip 1 compared, manifest sha checked."""
    from safetensors import safe_open

    with open(os.path.join(sdk_dir, "layout_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    if unit not in man["units"]:
        raise SetupError(f"unit {unit} not in layout_manifest.json")
    entries: dict = {}
    for e in man["units"][unit]["entries"]:
        entries.setdefault(e["out_key"], {})[e["chip"]] = e
    handles = [safe_open(os.path.join(sdk_dir, man["units"][unit]["files"][str(c)]["name"]), framework="pt") for c in range(NUM_CHIPS)]
    state = {}
    for key in sorted(entries):
        if not any(key.startswith(p) for p in prefixes):
            continue
        if entries[key][0]["shard_axis"] is not None:
            raise SetupError(f"{unit} {key} is chip-sharded; HC tensors must be replicated")
        pieces = [handles[c].get_tensor(key) for c in range(NUM_CHIPS)]
        for c in range(NUM_CHIPS):
            if tensor_sha256(torch, pieces[c]) != entries[key][c]["sha256"]:
                raise SetupError(f"sdk_layout sha256 mismatch: {unit} chip{c} {key}")
        if not torch.equal(pieces[0].view(torch.uint8), pieces[1].view(torch.uint8)):
            raise SetupError(f"replicated tensor differs between chips: {unit} {key}")
        state[key] = pieces[0]
    if not state:
        raise SetupError(f"no layer_state tensor selected for {unit} with prefixes {prefixes}")
    return state


# ----------------------------------------------------------------------------------------------------------------------
# runner of one step
# ----------------------------------------------------------------------------------------------------------------------
def as_list(result) -> list:
    return list(result) if isinstance(result, (tuple, list)) else [result]


def timed_step(rep: Report, rec: dict, fn) -> None:
    t0 = time.time()
    try:
        rec.update(fn())
    except Exception as e:  # recorded; the other steps still run
        rec["status"] = "ERROR"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["seconds"] = round(time.time() - t0, 3)
    rep.add(rec)


OUT_NAMES = {"U2": ("mixed", "inj"), "U3": ("h_new",), "U15": ("mixed",)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--tol", default=TOL_DEFAULT)
    ap.add_argument("--golden-manifest", default=GOLDEN_MANIFEST_DEFAULT)
    ap.add_argument("--sdk-layout", default=SDK_LAYOUT_DEFAULT)
    ap.add_argument("--golden", action="store_true", help="also run golden_v1 inputs with the real sdk_layout weights")
    ap.add_argument("--units", default="U2,U3,U15")
    ap.add_argument("--shapes", default="decode,P256,P1024,P2048", help="shape names; U15 only has decode")
    ap.add_argument("--layers", default="0,1,3,39", help="golden layers (0 linear, 1 linear+PLE, 3 and 39 indexed attention)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    units_sel = [u for u in a.units.split(",") if u]
    shapes_sel = [s for s in a.shapes.split(",") if s]
    layers_sel = [int(x) for x in a.layers.split(",") if x]

    os.environ.setdefault("FURIOSA_TORCH_PROFILE", "warn")  # KN-013; must be set before furiosa is imported
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this kernels/ directory: hc.py and spec.py

    header = {"tool": "kernels/sim_hc.py", "mode": "host simulator on CPU tensors (furiosa.torch.kernel); NOT NPU evidence", "argv": sys.argv[1:], "started": utc(),
              "units": units_sel, "shapes": shapes_sel, "layers": layers_sel if a.golden else [], "golden": bool(a.golden), "threads": a.threads,
              "tol_file": a.tol, "tol_sha256_expected": TOL_SHA256_EXPECTED}
    rep = Report(a.out, header)

    try:
        import torch

        torch.set_num_threads(a.threads)
        import furiosa.torch as ft
        from importlib import metadata

        from spec import load_kernel_module  # kernels/spec.py (this directory is first on sys.path)

        H = load_kernel_module("hc")  # loaded by file path; a regular `kernels` package elsewhere on sys.path cannot shadow it

        tol, tol_sha = load_tol(a.tol)
        header["tol_sha256"] = tol_sha
        header["tol_sha_ok"] = True
        header["torch"] = torch.__version__
        header["packages"] = {p: metadata.version(p) for p in ("furiosa-torch", "furiosa-tcl", "furiosa-kernels")}
        header["synthetic_seed"] = H.SYNTHETIC_SEED
        gold = Golden(torch, a.golden_manifest, tol["basis"]["golden_manifest_sha256"]) if a.golden else None
        if gold is not None:
            header["golden_manifest_sha256"] = gold.sha
        unknown = [u for u in units_sel if u not in H.UNITS]
        if unknown:
            raise SetupError(f"unknown units {unknown}; hc.UNITS has {sorted(H.UNITS)}")
        rep.flush()

        fusion = ft.set_multi_chip(NUM_CHIPS)  # process-global, before anything builds or compiles (torch/_C/device/__init__.pyi:185-201)
        header["set_multi_chip"] = str(fusion)
        rep.flush()
    except SetupError as e:
        header["setup_error"] = str(e)
        rep.flush()
        print(f"SETUP ERROR: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # import failure etc.
        header["setup_error"] = f"{type(e).__name__}: {e}"
        header["setup_traceback"] = traceback.format_exc()[-3000:]
        rep.flush()
        print(f"SETUP ERROR: {e}", file=sys.stderr)
        return 2

    # ---- kernels: build once per (unit, shape) ----
    mods: dict = {}  # (unit, shape name) -> module or None
    shape_of: dict = {}  # (unit, shape name) -> Shape
    for u in units_sel:
        spec = H.UNITS[u]
        for shape in spec.shapes:
            if shape.name not in shapes_sel:
                continue
            shape_of[(u, shape.name)] = shape
            rec = {"kind": "build", "unit": u, "shape": shape.name, "source": "-"}

            def build(spec=spec, shape=shape, key=(u, shape.name)):
                built = spec.build(shape)
                mods[key] = ft.kernel(built)
                dsl = getattr(built, "dsl", "")
                return {"status": "PASS", "dsl_chars": len(dsl), "collective_calls_in_dsl": sum(dsl.count(w + "(") for w in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "chip_shuffle")),
                        "collectives_per_call_spec": spec.collectives_per_call, "collectives_for_shape_spec": spec.collectives_for(shape.name)[0]}

            mods[(u, shape.name)] = None
            timed_step(rep, rec, build)

    def run(unit: str, shape_name: str, inputs: tuple) -> list:
        return as_list(mods[(unit, shape_name)](*inputs))

    def unit_check(unit, shape, source, layer, layer_state, golden, extra_gold=None) -> dict:
        """kernel output vs spec.reference (+ optional stored golden tensor list `extra_gold`)."""
        spec = H.UNITS[unit]
        lt = layer_type_of(layer) if layer is not None else None
        thr = thresholds(tol, spec, lt)
        inputs = spec.make_inputs(shape, layer_state, golden)
        outs = run(unit, shape.name, inputs)
        refs = as_list(spec.reference(shape, inputs))
        res, ok = compare(torch, OUT_NAMES[unit], outs, refs, thr)
        rec = {"thresholds": thr, "vs_hf": res, "inputs": [{"shape": list(t.shape), "sha256": tensor_sha256(torch, t)} for t in inputs]}
        if extra_gold is not None:
            gres, gok = compare(torch, OUT_NAMES[unit], outs, extra_gold, thr)
            rec["vs_golden"] = gres
            ok = ok and gok
        rec["status"] = "PASS" if ok else "FAIL"
        return rec

    def kernel_composite(shape, h_in, w_attn: dict, w_mlp: dict, blk, mlp_out):
        """U2 -> U3 -> U2 -> U3 on the kernels; w_*: {norm, down, up, inject} (norm [8192]); returns (h_mid, hc_out)."""
        def args(w):
            return (w["norm"].reshape(H.HC_COUNT, H.HIDDEN).contiguous(), w["down"], w["up"], w["inject"])

        _x1, inj1 = run("U2", shape.name, (h_in, *args(w_attn)))
        h_mid = run("U3", shape.name, (h_in, inj1, blk))[0]
        _x2, inj2 = run("U2", shape.name, (h_mid, *args(w_mlp)))
        return h_mid, run("U3", shape.name, (h_mid, inj2, mlp_out))[0]

    def composite_check(shape, source, layer, w_attn, w_mlp, h_in, blk, mlp_out, gold_hc_out=None) -> dict:
        lt = layer_type_of(layer) if layer is not None else None
        thr = thresholds(tol, H.UNITS["U2"], lt)
        h_mid_k, hc_out_k = kernel_composite(shape, h_in, w_attn, w_mlp, blk, mlp_out)
        h_mid_r, hc_out_r = H.reference_hc_layer(w_attn, w_mlp, h_in, blk, mlp_out)
        res, ok = compare(torch, ("h_mid", "hc_out"), [h_mid_k, hc_out_k], [h_mid_r, hc_out_r], thr)
        rec = {"thresholds": thr, "vs_hf": res}
        if gold_hc_out is not None:
            gres, gok = compare(torch, ("hc_out",), [hc_out_k], [gold_hc_out], thr)
            rec["vs_golden"] = gres
            # record only: HF recomposition with the sdk_layout weights against the stored golden (input/weight assembly check); same code path as golden -> expected ~0
            rec["hf_recomposition_vs_golden_record_only"] = tensor_metrics(torch, hc_out_r, gold_hc_out)
            ok = ok and gok
        rec["status"] = "PASS" if ok else "FAIL"
        return rec

    # ---- 1. synthetic ----
    for (u, sname), shape in shape_of.items():
        if mods[(u, sname)] is None:
            continue
        rec = {"kind": "unit", "unit": u, "shape": sname, "source": "synthetic"}
        timed_step(rep, rec, lambda u=u, shape=shape: unit_check(u, shape, "synthetic", None, None, None))
    if "U2" in units_sel and "U3" in units_sel:
        for sname in shapes_sel:
            if mods.get(("U2", sname)) is None or mods.get(("U3", sname)) is None:
                continue
            shape = shape_of[("U2", sname)]
            rec = {"kind": "composite", "unit": "U2+U3", "shape": sname, "source": "synthetic"}

            def syn_comp(shape=shape):
                t = int(shape.params["T"])
                ga, gm = H._generator("U2+U3:attn", shape), H._generator("U2+U3:mlp", shape)
                w_a, w_m = H._synthetic_weights(ga, True), H._synthetic_weights(gm, True)
                h_in = H._synthetic_stream(ga, t)
                blk = torch.randn(t, H.HIDDEN, generator=ga).to(torch.bfloat16)
                mlp_out = torch.randn(t, H.HIDDEN, generator=gm).to(torch.bfloat16)
                return composite_check(shape, "synthetic", None, w_a, w_m, h_in, blk, mlp_out)

            timed_step(rep, rec, syn_comp)

    # ---- 2. golden ----
    if gold is not None:
        for layer in layers_sel:
            unit_key = f"L{layer:02d}"
            try:
                state = load_layer_state(torch, a.sdk_layout, unit_key, (H.ATTN_HC + ".", H.MLP_HC + "."))
            except SetupError as e:
                rep.add({"kind": "setup", "unit": unit_key, "shape": "-", "source": "golden", "status": "ERROR", "error": str(e)})
                continue
            for sname in shapes_sel:
                inp = GOLDEN_INPUT.get(sname)
                if inp is None:
                    continue
                try:
                    g = gold.layer(inp, layer)
                except Exception as e:  # missing golden file / sha mismatch of one input is recorded, the rest continues
                    rep.add({"kind": "setup", "unit": unit_key, "shape": sname, "source": f"golden:{inp}:L{layer}", "status": "ERROR", "error": f"{type(e).__name__}: {e}"})
                    continue
                src = f"golden:{inp}:L{layer}"
                for u, prefix in (("U2", H.ATTN_HC), ("U3", H.ATTN_HC), ("U2", H.MLP_HC), ("U3", H.MLP_HC)):
                    if mods.get((u, sname)) is None:
                        continue
                    shape = shape_of[(u, sname)]
                    rec = {"kind": "unit", "unit": u, "shape": sname, "source": src, "layer": layer, "hc": prefix}

                    def gstep(u=u, shape=shape, prefix=prefix, layer=layer, g=g, state=state, src=src):
                        st = {**state, "_hc_prefix": prefix}
                        t = int(shape.params["T"])
                        extra = None
                        if u == "U3" and prefix == H.MLP_HC:  # h_new of the mlp stage is the layer boundary stream = golden hc_out
                            extra = [H._rows(g["hc_out"], t, "hc_out")]
                        return unit_check(u, shape, src, layer, st, g, extra)

                    timed_step(rep, rec, gstep)
                if mods.get(("U2", sname)) is not None and mods.get(("U3", sname)) is not None:
                    shape = shape_of[("U2", sname)]
                    rec = {"kind": "composite", "unit": "U2+U3", "shape": sname, "source": src, "layer": layer}

                    def gcomp(shape=shape, layer=layer, g=g, state=state):
                        t = int(shape.params["T"])
                        w_a = H._hc_weights(state, H.ATTN_HC, True)
                        w_m = H._hc_weights(state, H.MLP_HC, True)
                        h_in = H._golden_layer_stream(g, t)
                        blk, mlp_out = H._rows(g["block_out"], t, "block_out"), H._rows(g["mlp_out"], t, "mlp_out")
                        return composite_check(shape, "golden", layer, w_a, w_m, h_in, blk, mlp_out, H._rows(g["hc_out"], t, "hc_out"))

                    timed_step(rep, rec, gcomp)
            del state

        if "U15" in units_sel and mods.get(("U15", "decode")) is not None:
            shape = shape_of[("U15", "decode")]
            inp = GOLDEN_INPUT["decode"]
            src = f"golden:{inp}:L{LAST_LAYER}->mixer"
            rec = {"kind": "unit", "unit": "U15", "shape": "decode", "source": src, "layer": LAST_LAYER, "hc": H.MIXER_HC}

            def mixer_step():
                state = load_layer_state(torch, a.sdk_layout, "shared", (H.MIXER_HC + ".",))
                g = gold.layer(inp, LAST_LAYER)  # hc_out of layer 39 = mixer input
                final = H._rows(gold.final_mixed(inp), 1, "final mixed")  # last row of the stored mixer output
                return unit_check("U15", shape, src, None, state, {"hc_out": g["hc_out"]}, [final])

            timed_step(rep, rec, mixer_step)

    rep.doc["header"]["finished"] = utc()
    rep.doc["summary"] = rep.summary()
    rep.flush()
    s = rep.doc["summary"]
    print(json.dumps(s), flush=True)
    return 0 if s["steps"] > 0 and s["FAIL"] == 0 and s["ERROR"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
