# Host-simulator check of U14 (ple.py) and U9/U10/U21 (indexer.py), NOT executed by the author. Job command for the conductor (CPU only, no NPU):
#   /root/ksh/tools/job run -n t103_sim_ple_indexer --npu none --rss-cap 24G --timeout 90m --task TASK-103 -- bash /root/ksh/handoff/serving/task103/run_sim_ple_indexer.sh --unit all --threads 4 --out /root/ksh/handoff/serving/task103/out/sim_ple_indexer.json
#   golden variant: add `--golden` (needs golden_v1 + sdk_layout + snapshot; reads layer 0/1/2 files and pread n-gram rows).
"""TASK-103 simulator checks for U14 PLE, U9 indexer qk/compress, U10 indexer select, U21 gather index glue.

Every kernel is called through ``furiosa.torch.kernel(build(shape))`` on CPU tensors (host simulator; multi-chip kernels after ``set_multi_chip(2)``,
pattern: furiosa/tcl/examples/tensor_parallel_mlp.py run()). Reference values come from HF calls only (ple.reference / indexer.reference_*, KN-002); the
comparison metrics and the DEC-081 band judge are the repo's ``judge/judge.py`` (``tensor_metrics``, ``judge_indexer``). The tol file is checked by sha256
(6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931) through ``judge.load_tol``; tol_keys used:
  U14  p3_op.ple_block.rel_l2 (0.012)                       -> out and new conv state
  U9   p4_layer.indexed_attention.block_out.rel_l2 (small-op row, rule of tol p3_op.rmsnorm_linear_bf16_small_ops) -> q_rot, compressed keys
  U10  p3_op.indexer.delta_layer (0.12): DEC-081 band (must-include > s512+delta, must-exclude < s512-delta, count K, dense regime exact), band violations are COUNTED
  U21  exact (0 error)
Results are written to ``--out`` after every step (atomic). Default shapes are small (K=4 groups, Gcap=32, T<=64) so the CPU simulator finishes quickly; ``--full`` adds
the compiled UnitSpec shapes (T up to 2048, K=512, Gcap=8192: slow, minutes to hours on the simulator [INFERENCE]).
Counters in the JSON are counted values (calls, tokens, rows compared); nothing is fixed at 0. This script does not claim NPU correctness: simulator results only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "judge"))
sys.path.insert(0, os.path.join(HERE, "..", "host"))

import judge  # noqa: E402
from spec import Shape, load_kernel_module  # noqa: E402  (kernel modules are loaded by file path, never as a `kernels` package)

TOL_PATH = "/root/ksh/handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json"
TOL_SHA = "6f91ae73368e80f9b258abeeb2c92197b1721aad9b264c7727037492b3e5e931"
SNAPSHOT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
GOLDEN_DIR = "/root/.cache/huggingface/ksh/t103/golden_v1"
SDK_LAYOUT = "/root/.cache/huggingface/ksh/t103/sdk_layout"
INPUTS_DIR = "/root/ksh/handoff/serving/task103/inputs"

REPORT: dict = {"stage": "sim_ple_indexer", "steps": {}}
OUT = {"path": None}


def flush():
    if OUT["path"]:
        os.makedirs(os.path.dirname(os.path.abspath(OUT["path"])), exist_ok=True)
        with open(OUT["path"] + ".tmp", "w") as f:
            json.dump(REPORT, f, indent=1, default=str)
        os.replace(OUT["path"] + ".tmp", OUT["path"])


def step(name: str, **kw):
    REPORT["steps"][name] = kw
    flush()
    print(f"[sim] {name}: {json.dumps(kw, default=str)[:400]}", flush=True)


def metrics_row(npu: torch.Tensor, ref: torch.Tensor, rel_l2_tol: float) -> dict:
    m = judge.tensor_metrics(npu.float(), ref.float())
    m["finite"] = bool(torch.isfinite(npu.float()).all())
    m["tol_rel_l2"] = rel_l2_tol
    m["pass"] = bool(m["finite"] and m["rel_l2"] <= rel_l2_tol)
    return m


def load_layer1_ple(layer_file: str) -> dict:
    from safetensors import safe_open

    out = {}
    with safe_open(layer_file, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("ple.") and "ple_embedding" not in k:
                out[k] = f.get_tensor(k).clone()
    return out


def load_indexer(layer_file: str) -> dict:
    from safetensors import safe_open

    out = {}
    with safe_open(layer_file, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("self_attn.indexer."):
                out[k] = f.get_tensor(k).clone()
    return out


def run_kernel(spec, shape: Shape, inputs: tuple):
    from furiosa.torch import kernel

    mod = kernel(spec.build(shape))
    return mod(*inputs)


# ------------------------------------------------------------------------------------------------ U14
def check_u14(args, tol, cfg, weights, tag: str):
    ple = load_kernel_module("ple")

    spec = ple.UNITS["U14"]
    ref_tol = float(tol["p3_op"]["ple_block"]["rel_l2"])
    shapes = [Shape("sim_decode", {"T": 1, "chips": 1}), Shape("sim_prefill16", {"T": 16, "chips": 2})]
    if args.full:
        shapes += list(spec.shapes)
    for sh in shapes:
        t0 = time.time()
        inp = spec.make_inputs(sh, weights, None)
        out, new_state = run_kernel(spec, sh, inp)
        ref_out, ref_state = spec.reference(sh, inp, cfg)
        step(f"U14_{tag}_{sh.name}", out=metrics_row(out, ref_out, ref_tol), new_state=metrics_row(new_state, ref_state, ref_tol),
             collectives_per_call_source=("tcl.all_gather x1 (ple_t_shard)" if sh.params["chips"] > 1 else "0 (ple_broadcast)"), seconds=round(time.time() - t0, 1))
    # state continuity: prefill 16 tokens (2 chips) then 4 decode steps (1 chip) vs ONE HF call over all 20 tokens
    n_pre, n_dec = 16, 4
    N = n_pre + n_dec
    full_shape = Shape("seq", {"T": N, "chips": 1})
    full = spec.make_inputs(full_shape, weights, None)
    ref_all, _ = spec.reference(full_shape, full, cfg)
    hidden, emb = full[0], full[1]
    pre_in = list(spec.make_inputs(Shape("p", {"T": n_pre, "chips": 2}), weights, None))
    pre_in[0], pre_in[1] = hidden[:n_pre].contiguous(), emb[:n_pre].contiguous()
    o0, state = run_kernel(spec, Shape("p", {"T": n_pre, "chips": 2}), tuple(pre_in))
    rows = [o0]
    dec = Shape("d", {"T": 1, "chips": 1})
    calls = 1
    for t in range(n_pre, N):
        di = list(spec.make_inputs(dec, weights, None))
        di[0], di[1], di[2] = hidden[t : t + 1].contiguous(), emb[t : t + 1].contiguous(), state.contiguous()
        o, state = run_kernel(spec, dec, tuple(di))
        rows.append(o)
        calls += 1
    got = torch.cat(rows)
    step(f"U14_{tag}_state_continuity", prefill_tokens=n_pre, decode_steps=n_dec, kernel_calls=calls, out=metrics_row(got, ref_all, ref_tol),
         decode_rows=metrics_row(got[n_pre:], ref_all[n_pre:], ref_tol))
    # padded tail: 12 real tokens in a 16-token chunk (state index n_valid=12); the first 12 outputs and the state must equal the unpadded HF result
    pad_sh = Shape("pad", {"T": 16, "chips": 2})
    pin = list(spec.make_inputs(pad_sh, weights, {"hidden": hidden[:16], "emb": emb[:16], "n_valid": 12}))
    po, ps = run_kernel(spec, pad_sh, tuple(pin))
    sh12 = Shape("r12", {"T": 12, "chips": 1})
    r12_in = list(spec.make_inputs(sh12, weights, {"hidden": hidden[:12], "emb": emb[:12]}))
    ro, rs = spec.reference(sh12, tuple(r12_in), cfg)
    step(f"U14_{tag}_padded_tail", out=metrics_row(po[:12], ro, ref_tol), new_state=metrics_row(ps, rs, ref_tol))


def load_runner_golden(name: str, layer: int) -> dict:
    """golden dict in the runner format (runner/run_unit.py load_golden): all tensors of golden_v1/<name>/layer_NN.pt + embed_out + (layer >= 1) prev_hc_out."""
    d = dict(torch.load(os.path.join(GOLDEN_DIR, name, f"layer_{layer:02d}.pt"), weights_only=True))
    d["embed_out"] = torch.load(os.path.join(GOLDEN_DIR, name, "embed.pt"), weights_only=True)["embed_out"]
    if layer >= 1:
        d["prev_hc_out"] = torch.load(os.path.join(GOLDEN_DIR, name, f"layer_{layer - 1:02d}.pt"), weights_only=True)["hc_out"]
    return d


def check_u14_golden(args, tol, cfg):
    ple = load_kernel_module("ple")

    spec = ple.UNITS["U14"]
    ref_tol = float(tol["p3_op"]["ple_block"]["rel_l2"])
    weights = load_layer1_ple(os.path.join(SDK_LAYOUT, "L01_chip0.safetensors"))
    gold = load_runner_golden("S0", 1)  # same format and same make_inputs path as the NPU runner
    for sh in (Shape("golden_decode", {"T": 1, "chips": 1}), Shape("golden_prefill16", {"T": 16, "chips": 2})):
        t0 = time.time()
        inp = spec.make_inputs(sh, weights, gold)
        out, st = run_kernel(spec, sh, inp)
        ref_out, ref_st = spec.reference(sh, inp, cfg)
        t = int(sh.params["T"])
        gold_rows = gold["ple_out"].reshape(-1, 8192)[-1:] if t == 1 else gold["ple_out"].reshape(-1, 8192)[:t]
        step(f"U14_golden_{sh.name}", out_vs_hf=metrics_row(out, ref_out, ref_tol), out_vs_golden=metrics_row(out, gold_rows, ref_tol), new_state=metrics_row(st, ref_st, ref_tol),
             hf_vs_golden_rel_l2=inp.reference_extra["golden_rel_l2"], seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ U9 / U10
def check_indexer(args, tol, cfg_unused, weights, tag: str):
    ix = load_kernel_module("indexer")

    delta = float(tol["p3_op"]["indexer"]["delta_layer"])
    rel_tol = float(tol["p4_layer"]["indexed_attention"]["block_out.rel_l2"])
    small = [("sim_dense", dict(T=16, K=4, Gcap=32, A=24)), ("sim_sparse", dict(T=64, K=4, Gcap=32, A=24))]
    if args.full:
        small += [("full_P256", dict(T=256, K=512, Gcap=8192, A=2056)), ("full_decode", dict(T=1, K=512, Gcap=8192, A=2056))]
    for name, p in small:
        t0 = time.time()
        T, K = p["T"], p["K"]
        s9 = Shape(f"u9_{name}", {"T": T, "chips": 2 if T > 1 and T % 2 == 0 else 1, "K": K, "Gcap": p["Gcap"]})
        in9 = ix.make_inputs_u9(s9, weights, None)
        ref_q, ref_k = ix.reference_u9(s9, in9)  # HF first: the kernel updates tail_k / ck_cache in place
        q_out = run_kernel(ix.UNITS["U9"], s9, in9)
        ck = in9[10][: ref_k.shape[0]]  # in-place updated by the kernel
        # rows of complete groups only (the unfinished last group is a partial pool in both HF and the kernel and is never scored)
        step(f"U9_{tag}_{name}", q=metrics_row(q_out, ref_q, rel_tol), k_groups=metrics_row(ck, ref_k, rel_tol), tail_k_after=in9[9].float().abs().sum().item(),
             collectives_per_call_source="tcl.all_gather x1 (indexer_qk_t_shard)" if s9.params["chips"] > 1 else "0", seconds=round(time.time() - t0, 1))
        # U10 on the HF-captured q/k of the same x
        s10 = Shape(f"u10_{name}", {"T": T, "K": K, "Gcap": p["Gcap"], "A": p["A"]})
        in10 = ix.make_inputs_u10(s10, weights, None)
        scores = in10.reference_extra["scores"].clone()  # HF capture of the same call, carried by spec.KernelInputs
        hf_idx = ix.reference_u10(s10, in10).clone()
        kv, kvvalid, sel_groups, nvalid = run_kernel(ix.UNITS["U10"], s10, in10)
        verdict = judge.judge_indexer(scores, sel_groups, ix.GROUP, K, delta)
        # slot sets vs HF indices (position+1): exact on rows whose group selection equals HF's (dense regime and ties-free sparse rows)
        ok_rows, eq_rows = 0, 0
        for t in range(T):
            hf = {int(v) + 1 for v in hf_idx[t].tolist() if v >= 0}
            mine = {int(v) for v in kv[t].tolist() if v > 0}
            n_vis = (t + 1) // ix.GROUP
            if n_vis <= K:  # dense regime: must be identical
                ok_rows += 1
                eq_rows += int(hf == mine)
        step(f"U10_{tag}_{name}", judge=verdict, dense_rows=ok_rows, dense_rows_equal_hf=eq_rows,
             valid_token_counts_ok=bool(torch.equal(nvalid, kvvalid.sum(-1).to(nvalid.dtype))), seconds=round(time.time() - t0, 1), delta=delta)


def load_layer3_state(layer_file: str) -> dict:
    """layer_state of an indexed layer as the runner hands it (out_key -> tensor): the indexer and attn HyperConnection weights."""
    from safetensors import safe_open

    out = {}
    with safe_open(layer_file, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(("self_attn.indexer.", "attn_hyper_connection.")):
                out[k] = f.get_tensor(k).clone()
    return out


def check_indexer_golden(tol):
    """U9/U10 decode on the runner golden (golden_v1 S0 layer 3, same make_inputs/reference path as the NPU runner), reduced K/Gcap/A (dense regime, 32 groups <= K)."""
    ix = load_kernel_module("indexer")

    rel_tol = float(tol["p4_layer"]["indexed_attention"]["block_out.rel_l2"])
    ls = load_layer3_state(os.path.join(SDK_LAYOUT, "L03_chip0.safetensors"))
    gold = load_runner_golden("S0", 3)
    kk, gc, aa = 64, 64, 264
    t0 = time.time()
    s9 = Shape("golden_decode", {"T": 1, "chips": 1, "K": kk, "Gcap": gc})
    in9 = ix.make_inputs_u9(s9, ls, gold)
    ref = ix.UNITS["U9"].reference(s9, in9)  # runner-keyed dict (HF values), computed before the kernel updates the state in place
    ref_ck = ref["mut__ck_cache"].clone()
    q_out = run_kernel(ix.UNITS["U9"], s9, in9)
    step("U9_golden_decode", q=metrics_row(q_out, ref["out0"], rel_tol), ck_cache=metrics_row(in9[10], ref_ck, rel_tol), tail_k_max_abs=float(in9[9].float().abs().max()),
         golden_scores_rel_l2=in9.reference_extra["golden_scores_rel_l2"], seconds=round(time.time() - t0, 1))
    t0 = time.time()
    s10 = Shape("golden_decode", {"T": 1, "K": kk, "Gcap": gc, "A": aa})
    in10 = ix.make_inputs_u10(s10, ls, gold)
    ref10 = ix.UNITS["U10"].reference(s10, in10)
    outs = run_kernel(ix.UNITS["U10"], s10, in10)
    eq = {f"out{i}": bool(torch.equal(outs[i].to(torch.int32), ref10[f"out{i}"])) for i in range(4)}
    step("U10_golden_decode", equal_to_hf_layout=eq, live_tokens=int(ref10["out3"].sum()), seconds=round(time.time() - t0, 1), **{"pass": all(eq.values())})


def check_u21_golden():
    ix = load_kernel_module("indexer")

    gold = load_runner_golden("S0", 3)
    sh = Shape("golden_decode", {"T": 1})
    inp = ix.make_inputs_u21(sh, None, gold)
    idx, mask = ix.build_u21(sh)(*inp)
    ref_idx, ref_mask = ix.UNITS["U21"].reference(sh, inp)
    ok = bool(torch.equal(idx.to(torch.int32), ref_idx)) and bool(torch.equal(mask, ref_mask))
    step("U21_golden_decode", live=int(ref_mask.sum()), **{"pass": ok})


# ------------------------------------------------------------------------------------------------ U21
def check_u21():
    ix = load_kernel_module("indexer")

    spec = ix.UNITS["U21"]
    res = []
    for c in (1, 7, 100, 1500, 2047, 2048, 2051):
        sh = Shape(f"c{c}", {"T": 1, "c": c})
        (sel,) = spec.make_inputs(sh, None, None)  # HF select_compression_indices
        idx_hf, mask_hf = spec.reference(sh, (sel,))
        idx_h, mask_h = ix.dense_gather_index(c)
        eq = sorted(v for v in idx_hf[0].tolist() if v) == sorted(v for v in idx_h[0].tolist() if v) and int(mask_hf.sum()) == int(mask_h.sum())
        res.append({"c": c, "set_equal_hf": bool(eq), "live": int(mask_h.sum())})
    step("U21_dense_vs_hf", cases=res, all_equal=all(r["set_equal_hf"] for r in res))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", default="all", choices=["all", "U14", "U9", "U10", "U21"])
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="sim_ple_indexer.json")
    ap.add_argument("--snapshot", default=SNAPSHOT)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.environ["T103_SNAPSHOT"] = args.snapshot
    OUT["path"] = args.out
    tol, sha = judge.load_tol(TOL_PATH, TOL_SHA)
    REPORT.update({"tol_sha256": sha, "args": vars(args), "torch": torch.__version__})
    flush()
    from furiosa.torch import set_multi_chip

    set_multi_chip(2)  # before any compile / kernel (tcl/examples/tensor_parallel_mlp.py:run)
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    cfg = Qwen4MoeConfig.from_pretrained(args.snapshot).text_config
    ple = load_kernel_module("ple")

    step("config_eps", rms_norm_eps=cfg.rms_norm_eps, kernel_eps=ple.RMS_EPS, equal=bool(abs(cfg.rms_norm_eps - ple.RMS_EPS) < 1e-12))
    failures = []
    runs = []
    if args.unit in ("all", "U14"):
        runs.append(("U14", lambda: (check_u14(args, tol, cfg, None, "synthetic"), check_u14_golden(args, tol, cfg) if args.golden else None)))
    if args.unit in ("all", "U9", "U10"):
        runs.append(("U9_U10", lambda: (check_indexer(args, tol, cfg, None, "synthetic"), check_indexer_golden(tol) if args.golden else None)))
    if args.unit in ("all", "U21"):
        runs.append(("U21", lambda: (check_u21(), check_u21_golden() if args.golden else None)))
    for name, fn in runs:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failures.append(name)
            step(f"{name}_ERROR", error=repr(e)[:6000], traceback=traceback.format_exc()[-3000:])
    passed = []

    def walk(o):
        if isinstance(o, dict):
            if "pass" in o and isinstance(o["pass"], bool):
                passed.append(o["pass"])
            if "ok" in o and isinstance(o["ok"], bool) and "checks" in o:
                passed.append(o["ok"])
            for v in o.values():
                walk(v)

    walk(REPORT["steps"])
    REPORT["summary"] = {"failures": failures, "judged_items": len(passed), "judged_pass": int(sum(passed)), "all_pass": bool(passed) and all(passed) and not failures}
    flush()
    print(json.dumps(REPORT["summary"]))
    return 0 if REPORT["summary"]["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
