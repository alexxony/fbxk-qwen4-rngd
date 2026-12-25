# Run (server, submitted by the conductor; --resume continues; extra arguments pass through run_p2_3.sh):
#   /root/ksh/tools/job run -n t103_p2_3 --npu none --rss-cap 24G --task TASK-103 --timeout 180m -- bash /root/ksh/handoff/serving/task103/run_p2_3.sh
"""TASK-103 P2-3: per-layer noise floor of the NPU-like variants V1..V8 (design P1_DESIGN_DRAFT.md v2.1 sections 6.1a, 6.3, 7.3).

For every layer the golden_v1 layer-boundary stream (the previous layer's hc_out, or the embedding copy for layer 0) is injected
into the HF layer, the layer runs once per variant, and its outputs are compared with the golden outputs of the same layer.
This file also holds the variant machinery that p2_45_chain_faults.py imports (Variant, Patches, metrics, Env).

Variants (HF module is wrapped or an argument is changed unless it says "simulator"):
  V0  control            no change; must be bit-identical to golden (checked)
  V1  fp32               layer cast to f32 (HF modules), experts compute in f32 in groups of 64 (simulator of the expert loop), bf16-valued inputs
  V2  act_fp8            simulator of the expert loop: FP8 1x128 dynamic quantization of the gate/up input and, after SwiGLU, of the down input
                         (scale = amax/448 + 1e-12 in f32, q = (x/scale) -> float8_e4m3fn, back q.float()*scale; furiosa/kernels/common/dynamic_quantization.py:7-45,
                         block_quantized_fp8/blockwise.py:191-201 re-quantize before down). Matmuls run in f32 on the dequantized values, outputs rounded to bf16.
  V3  scale_bf16         argument change: Fp8Dequantize._dequantize_one gets bf16(weight_scale_inv) while the layer is loaded (design 6.3). Expert math is HF.
  V4  tp2 / k4 / k8      simulator of row-split linears: out = sum_i bf16(x_i @ W_i^T) added in bf16 over n K-parts (n=2 is the TP2 chip split, 4 and 8 the
                         K splits; K2 == TP2 numerically). Applied to GDN out_proj / attention o_proj, shared-expert down_proj and every routed-expert down_proj.
                         Reduction order of the real all_reduce and the routed+shared summation per chip are not modelled.
  V5  chunk32 / recurrent argument change of torch_chunk_gated_delta_rule (chunk_size=32) / HF torch_recurrent_gated_delta_rule (per-token form, M:385-449)
  V6  router_sdk         HF router logits and indices kept, weights = softmax over the top-8 logits (SDK select_experts post-top-k softmax) in f32 -> bf16
  V7  sdk_f32 / sdk_bf16 simulator of furiosa/kernels/qwen3_5/optimized/gdn_prefill.py (see sdk_gdn_chunk), chunk 32
  V8  ties               stable (lower index first) top-k: router indices via stable sort of the probabilities, indexer via select_topk_indices(deterministic=True)

All simulators are "simulators, not independent references": they are our code (design 7.3). V7 copies the HF chunk algorithm with explicit rounding points
because the rounding sits inside the algorithm.

Metrics per layer, variant and input: rel = max|d|/max|gold|, relative L2, cosine for hc_out / block_out / mlp_out (/ ple_out);
router: fraction of tokens with a flipped top-8 set, quantiles of the rank 8 - rank 9 logit gap, logit/weight deviations;
indexer (full_attention layers): |d score| distribution and, around the 512th group boundary s512, the number of must-include / must-exclude
violations for delta = k*max|d score| (several k), for fixed absolute deltas and for violation-rate deltas (epsilon). Raw distances of every mismatching
(query, group) element are kept for the longest input in <noise-dir>/samples. No tolerance is decided here.

Output: out/p2_3_noise.json (steps, progress, aggregates by layer class, control check), per-layer details in <noise-dir>/detail/layer_NN.json.
Exit codes: 0 done, 1 failure (control not bit-exact, patch not effective, step error), 2 manifest sha mismatch, 3 disk.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_driver as sd  # noqa: E402
from p2_1_calibrate import Report, mem, release, reset_hwm  # noqa: E402
from p2_2_golden import STATE, atomic_json, install_patches, load_inputs, sha256_file  # noqa: E402

import transformers  # noqa: E402
import transformers.models.qwen4_moe.modeling_qwen4_moe as M  # noqa: E402
from transformers.integrations.finegrained_fp8 import Fp8Dequantize  # noqa: E402

SNAPSHOT_DEFAULT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
INPUTS_DIR_DEFAULT = "/root/ksh/handoff/serving/task103/inputs"
GOLDEN_DIR_DEFAULT = "/root/.cache/huggingface/ksh/t103/golden_v1"
OUT_DEFAULT = "/root/ksh/handoff/serving/task103/out/p2_3_noise.json"
NOISE_DIR_DEFAULT = "/root/.cache/huggingface/ksh/t103/noise"
EXPECT_INPUTS_SHA = "68a7088f"  # prefixes given by the conductor (VER-6)
EXPECT_GOLDEN_SHA = "f666455f"
GIB = 1 << 30
K_FACTORS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
ABS_DELTAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)
EPSILONS = (0.0, 1e-6, 1e-5, 1e-4)
SAMPLE_CAP = 1_000_000

# originals, taken before any wrapper of this run exists
ORIG = {
    "chunk": M.torch_chunk_gated_delta_rule,
    "recur": M.torch_recurrent_gated_delta_rule,
    "topk": M.select_topk_indices,
    "select": M.select_compression_indices,
    "dequant": Fp8Dequantize.__dict__["_dequantize_one"],
}
CALLS: dict[str, int] = defaultdict(int)  # real counters of wrapper invocations
INJECT: dict = {"router_idx": None, "indexer_idx": None}  # golden selections of the input being run (--inject-gold)
INJECT_VARIANTS = ["V0_control", "V1_fp32", "V2_act_fp8", "V4_tp2", "V4_k8", "V5_chunk32", "V5_recurrent", "V7_sdk_f32", "V7_sdk_bf16"]
INJECT_EXCLUDED = {
    "V3_scale_bf16": "equal to V0 (every expert weight_scale_inv is exactly representable in bf16, P2-3 result)",
    "V6_router_sdk": "acts on the router weights/selection that the injection fixes (conductor decision)",
    "V8_ties": "tie rule only decides the selections that the injection fixes (conductor decision)",
}


# ----------------------------------------------------------------------------------------------
# patches on live objects: once, identity guard, restored afterwards (FAIL-013)
# ----------------------------------------------------------------------------------------------
class Patches:
    def __init__(self):
        self._undo: list[tuple] = []

    def set(self, obj, name: str, new) -> None:
        d = obj.__dict__
        had = name in d
        old = d[name] if had else None
        if getattr(old, "_p23_patch", False):
            raise RuntimeError(f"{name} of {obj!r} is already patched")
        new._p23_patch = True
        if isinstance(obj, type):
            setattr(obj, name, new)
        else:
            d[name] = new
        self._undo.append((obj, name, had, old, new))

    def restore(self) -> None:
        for obj, name, had, old, new in reversed(self._undo):
            if obj.__dict__.get(name) is not new:
                raise RuntimeError(f"identity guard: {name} of {obj!r} was replaced by someone else")
            if had:
                if isinstance(obj, type):
                    setattr(obj, name, old)
                else:
                    obj.__dict__[name] = old
            elif isinstance(obj, type):
                delattr(obj, name)
            else:
                del obj.__dict__[name]
        self._undo.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()


@dataclass(frozen=True)
class Variant:
    name: str
    fp32: bool = False
    act_fp8: bool = False
    scale_bf16: bool = False
    tp: int | None = None  # number of K parts of row-split linears
    gdn: str | None = None  # chunk32 | recurrent | sdk_f32 | sdk_bf16
    router_sdk: bool = False
    ties: bool = False

    @property
    def needs_reload(self) -> bool:
        return self.fp32 or self.scale_bf16

    def applies(self, layer_type: str) -> bool:
        return self.gdn is None or layer_type == "linear_attention"


P23_VARIANTS = [
    Variant("V0_control"),
    Variant("V1_fp32", fp32=True),
    Variant("V2_act_fp8", act_fp8=True),
    Variant("V3_scale_bf16", scale_bf16=True),
    Variant("V4_tp2", tp=2),
    Variant("V4_k4", tp=4),
    Variant("V4_k8", tp=8),
    Variant("V5_chunk32", gdn="chunk32"),
    Variant("V5_recurrent", gdn="recurrent"),
    Variant("V6_router_sdk", router_sdk=True),
    Variant("V7_sdk_f32", gdn="sdk_f32"),
    Variant("V7_sdk_bf16", gdn="sdk_bf16"),
    Variant("V8_ties", ties=True),
]


# ----------------------------------------------------------------------------------------------
# variant building blocks
# ----------------------------------------------------------------------------------------------
def fp8_dynamic_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """Simulator, not an independent reference. [n, K] -> f32 dequantized FP8 values with one scale per 1x128 group of K."""
    xf = x.float()
    n, K = xf.shape
    grp = xf.view(n, K // 128, 128)
    scale = grp.abs().amax(dim=-1, keepdim=True) / 448.0 + 1e-12
    q = (grp / scale).to(torch.float8_e4m3fn)
    return (q.float() * scale).view(n, K)


def split_k_linear(x: torch.Tensor, W: torch.Tensor, parts: int | None, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Simulator, not an independent reference. Row-split linear: each K part is rounded to out_dtype, parts are added in out_dtype in order."""
    if parts is None:
        out = F.linear(x, W)
        return out.to(out_dtype) if out_dtype is not None else out
    acc = None
    for xi, wi in zip(x.chunk(parts, dim=-1), W.chunk(parts, dim=-1)):
        p = F.linear(xi, wi)
        if out_dtype is not None:
            p = p.to(out_dtype)
        acc = p if acc is None else acc + p
    return acc


def make_experts_forward(experts, *, f32: bool, act_fp8: bool, parts: int | None, group: int = 64):
    """Simulator, not an independent reference: copy of the HF eager expert loop (M:660-700) with V1/V2/V4 changes."""
    E = experts.num_experts
    need_f32 = f32 or act_fp8

    def forward(hidden_states, top_k_index, top_k_weights):
        CALLS["experts"] += 1
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
            hit = [int(i) for i in torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()[:, 0].tolist()]
        out_dtype = None if f32 else hidden_states.dtype
        g_loaded, gu_f, dn_f = -1, None, None
        for e in hit:
            if e == E:
                continue
            if need_f32:
                g = e // group
                if g != g_loaded:  # 64 experts at a time as f32
                    lo, hi = g * group, (g + 1) * group
                    gu_f, dn_f = experts.gate_up_proj[lo:hi].float(), experts.down_proj[lo:hi].float()
                    g_loaded = g
                W_gu, W_dn = gu_f[e - g * group], dn_f[e - g * group]
            else:
                W_gu, W_dn = experts.gate_up_proj[e], experts.down_proj[e]
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx]
            x = fp8_dynamic_roundtrip(cur) if act_fp8 else cur
            if need_f32:
                x = x.float()
            gate_up = F.linear(x, W_gu)
            if act_fp8 and not f32:
                gate_up = gate_up.to(hidden_states.dtype)
            gate, up = gate_up.chunk(2, dim=-1)
            inter = experts.act_fn(gate) * up
            y = fp8_dynamic_roundtrip(inter) if act_fp8 else inter
            if need_f32:
                y = y.float()
            down = split_k_linear(y, W_dn, parts, out_dtype=out_dtype)
            cur_out = down * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, cur_out.to(final.dtype))
        return final

    return forward


def router_variant_forward(gate, base_forward, *, router_sdk: bool, ties: bool, inject: bool = False):
    """V6 / V8 / gold-id injection around the (possibly already wrapped) HF router. Logits come from HF; indices are HF's unless `ties` or `inject`."""

    def forward(hidden_states):
        CALLS["router"] += 1
        logits, scores, idx = base_forward(hidden_states)
        probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
        if ties:
            idx = probs.sort(dim=-1, descending=True, stable=True)[1][:, : gate.top_k]
        if inject:
            if INJECT["router_idx"] is None or INJECT["router_idx"].shape != idx.shape:
                raise RuntimeError("router injection without matching golden indices")
            idx = INJECT["router_idx"]
            CALLS["inject_router"] += 1
        if router_sdk:
            w = torch.softmax(logits.gather(1, idx).float(), dim=-1).to(logits.dtype)
        else:
            top = probs.gather(1, idx)
            if gate.norm_topk_prob:
                top = top / top.sum(dim=-1, keepdim=True)
            w = top.to(logits.dtype)
        return logits, w, idx

    return forward


def make_inject_select_fn(base):
    """select_compression_indices (already wrapped by p2_2_golden for the score capture) returns the golden indices instead of its own selection."""

    def fn(scores, *args, **kwargs):
        out = base(scores, *args, **kwargs)  # runs the HF selection, so scores / groups are still captured
        gold = INJECT["indexer_idx"]
        if gold is None or gold.shape != out.shape or gold.dtype != out.dtype:
            raise RuntimeError("indexer injection without matching golden indices")
        CALLS["inject_indexer"] += 1
        return gold

    return fn


def sdk_gdn_chunk(query, key, value, g, beta, chunk_size=32, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, solver="f32", **kwargs):
    """Simulator, not an independent reference: chunkwise gated delta rule with the rounding points of
    furiosa/kernels/qwen3_5/optimized/gdn_prefill.py (docstring :13-18 and the kernel body :100-300).

    f32 (no rounding) : g, beta (inputs as HF computes them), gcum, decay, kkt, u, v_prime, global_out, local_out, the carried state (f32, :18 and :293-298)
    bf16 rounding     : q, k after l2norm (conv front-end output is bf16), q*scale, k*beta, v*beta, k*beta*exp(gcum), wy_inv (solver result is always
                        bf16, :219-222), k_cumdecay, local_scores = (q k^T)*decay, q*exp(gcum), k*exp(g_last-gcum), the state view fed to the matmuls
                        each chunk (:265), wy_vcorr = u - v_prime, out_chunk = global_out + local_out
    solver            : 'f32' keeps l_mat in f32 before the unit-lower inverse; 'bf16' rounds l_mat to bf16 first (SType bf16). The blockwise merges inside
                        solve_unit_lower are not modelled (the inverse is computed in f32 and rounded once).
    Not modelled: how g and beta are produced upstream, l2norm eps of conv_prefill (HF l2norm is used), padding masks (none in this reference).
    """
    CALLS["gdn_sdk"] += 1
    if initial_state is not None or output_final_state:
        raise NotImplementedError("one-shot reference only")
    f32 = torch.float32
    rb = lambda x: x.to(torch.bfloat16).to(f32)  # noqa: E731
    out_dtype = query.dtype
    B, T, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    q, k = query.float(), key.float()
    if use_qk_l2norm_in_kernel:
        q, k = M.l2norm(q, dim=-1, eps=1e-6), M.l2norm(k, dim=-1, eps=1e-6)
    q, k = rb(q), rb(k)
    if Hk != Hv:
        q, k = q.repeat_interleave(Hv // Hk, dim=2), k.repeat_interleave(Hv // Hk, dim=2)
    q, k, v, beta_, g_ = [x.transpose(1, 2).to(f32).contiguous() for x in (q, k, value, beta, g)]
    C = chunk_size
    pad = (C - T % C) % C
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta_, g_ = (F.pad(x, (0, pad)) for x in (beta_, g_))
    N = (T + pad) // C
    qs = rb(q * (Dk**-0.5))
    k_beta = rb(k * beta_.unsqueeze(-1))
    v_beta = rb(v * beta_.unsqueeze(-1))
    qs, k, k_beta, v_beta = [x.reshape(B, Hv, N, C, x.shape[-1]) for x in (qs, k, k_beta, v_beta)]
    gcum = g_.reshape(B, Hv, N, C).cumsum(dim=-1)
    upper = torch.ones(C, C, dtype=torch.bool).triu(1)
    decay = (gcum.unsqueeze(-1) - gcum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    kkt = k_beta @ k.transpose(-1, -2)
    l_strict = (kkt * decay).tril(-1)
    if solver == "bf16":
        l_strict = rb(l_strict)
    eye = torch.eye(C, dtype=f32)
    wy_inv = rb(torch.linalg.solve_triangular(l_strict + eye, eye.expand_as(l_strict).contiguous(), upper=False, unitriangular=True))
    u = wy_inv @ v_beta
    eg = gcum.exp()
    k_cumdecay = rb(wy_inv @ rb(k_beta * eg.unsqueeze(-1)))
    local_scores = rb((qs @ k.transpose(-1, -2)) * decay)
    q_decay = rb(qs * eg.unsqueeze(-1))
    eg_last = gcum[..., -1].exp()
    k_decay = rb(k * (gcum[..., -1:] - gcum).exp().unsqueeze(-1))
    state = torch.zeros(B, Hv, Dk, Dv, dtype=f32)
    outs = []
    for i in range(N):
        sb = rb(state)
        v_prime = k_cumdecay[:, :, i] @ sb
        wy_vcorr = rb(u[:, :, i] - v_prime)
        outs.append(rb(q_decay[:, :, i] @ sb + local_scores[:, :, i] @ wy_vcorr))
        state = state * eg_last[:, :, i, None, None] + k_decay[:, :, i].transpose(-1, -2) @ wy_vcorr
    out = torch.stack(outs, dim=2).reshape(B, Hv, N * C, Dv)[:, :, :T]
    return out.transpose(1, 2).contiguous().to(out_dtype), None


def make_gdn_fn(kind: str):
    def fn(query, key, value, g=None, beta=None, chunk_size=64, initial_state=None, output_final_state=False,
           use_qk_l2norm_in_kernel=False, **kw):
        CALLS["gdn_" + kind] += 1
        if kind == "chunk32":
            return ORIG["chunk"](query, key, value, g=g, beta=beta, chunk_size=32, initial_state=initial_state,
                                 output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        if kind == "recurrent":
            return ORIG["recur"](query, key, value, g=g, beta=beta, initial_state=initial_state,
                                 output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        return sdk_gdn_chunk(query, key, value, g, beta, chunk_size=32, initial_state=initial_state,
                             output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, solver=kind[4:])

    return fn


def make_topk_fn(ties: bool, shift: bool = False):
    """select_topk_indices wrapper: records the selected group ids; V8 -> deterministic (stable); `shift` is the P2-5 fault (group id + 1)."""

    def fn(scores, budget, deterministic=False):
        CALLS["topk"] += 1
        out = ORIG["topk"](scores, budget, deterministic or ties)
        if shift:
            CALLS["fault_shift"] += 1
            valid = torch.isfinite(scores)
            nxt = out + 1
            ok = (out >= 0) & (nxt < scores.shape[-1]) & valid.gather(-1, nxt.clamp(0, scores.shape[-1] - 1))
            out = torch.where(ok, nxt, out)
        if STATE["on"]:
            STATE["extra"]["indexer_groups"] = out.detach().clone()
        return out

    return fn


def to_fp32_keep_experts(layer) -> None:
    """V1: whole layer to f32 except the expert tensors, which stay bf16 storage (the expert simulator casts 64 experts at a time)."""
    ex = layer.mlp.experts
    gu, dn = ex.gate_up_proj.data, ex.down_proj.data
    layer.float()
    ex.gate_up_proj.data, ex.down_proj.data = gu, dn


def install_variant(P: Patches, layer, v: Variant, extra_topk_shift: bool = False, inject: bool = False) -> None:
    gdn = layer.layer_type == "linear_attention"
    if v.gdn and gdn:
        P.set(M, "torch_chunk_gated_delta_rule", make_gdn_fn(v.gdn))
    if v.fp32 or v.act_fp8 or v.tp:
        P.set(layer.mlp.experts, "forward", make_experts_forward(layer.mlp.experts, f32=v.fp32, act_fp8=v.act_fp8, parts=v.tp))
    if v.tp:
        for mod in (layer.linear_attn.out_proj if gdn else layer.self_attn.o_proj, layer.mlp.shared_expert.down_proj):
            def lin(x, mod=mod):
                CALLS["tp_linear"] += 1
                return split_k_linear(x, mod.weight, v.tp)
            P.set(mod, "forward", lin)
    if v.router_sdk or v.ties or inject:
        gate = layer.mlp.gate
        P.set(gate, "forward", router_variant_forward(gate, gate.forward, router_sdk=v.router_sdk, ties=v.ties, inject=inject))
    if not gdn:
        P.set(M, "select_topk_indices", make_topk_fn(v.ties, shift=extra_topk_shift))
        if inject:
            P.set(M, "select_compression_indices", make_inject_select_fn(M.select_compression_indices))
    if v.fp32 and layer.ple is not None:
        ng = layer.ple.ple_embedding.ngram_embedding
        base = ng.forward
        P.set(ng, "forward", lambda ids, base=base: base(ids).float())


def build_layer(drv: sd.Qwen4StreamDriver, idx: int, v: Variant | None):
    """Layer with the weights the variant needs (V3: bf16 scale). V1 is converted to f32 afterwards."""
    with Patches() as P:
        if v is not None and v.scale_bf16:
            def deq(self, quantized, scales, output_dtype=None):
                CALLS["dequant_bf16_scale"] += 1
                return ORIG["dequant"](self, quantized, scales.to(torch.bfloat16), output_dtype)
            P.set(Fp8Dequantize, "_dequantize_one", deq)
        layer = drv._build_layer(idx)
    if v is not None and v.fp32:
        to_fp32_keep_experts(layer)
    return layer


def forward_layer(layer, idx: int, h_in: torch.Tensor, x: dict, fp32: bool) -> dict:
    got: dict[str, torch.Tensor] = {}
    STATE["extra"].clear()
    handles = sd.capture_layer_outputs(layer, idx, lambda _i, n, t: got.__setitem__(n, t.detach().clone()))
    pe = tuple(t.float() for t in x["pe"]) if fp32 else x["pe"]
    STATE["on"] = True
    try:
        with torch.no_grad():
            got["_out"] = layer(h_in.float() if fp32 else h_in, position_embeddings=pe, attention_mask=x["mask"], conv_mask=x["conv"],
                                cache=None, ple_input_ids=x["ids"])
    finally:
        STATE["on"] = False
        for hd in handles:
            hd.remove()
    got.update({k: v.detach().clone() for k, v in STATE["extra"].items()})
    return got


# ----------------------------------------------------------------------------------------------
# metrics (raw distributions only)
# ----------------------------------------------------------------------------------------------
def qdict(x: torch.Tensor, qs=(0.5, 0.9, 0.99, 0.999, 0.9999)) -> dict:
    x = x.flatten().float()
    n = x.numel()
    if n == 0:
        return {"n": 0}
    s = x.sort()[0]
    d = {"n": n, "min": float(s[0]), "max": float(s[-1]), "mean": float(x.double().mean())}
    d.update({f"p{q * 100:g}": float(s[min(n - 1, int(q * (n - 1) + 0.5))]) for q in qs})
    return d


def tensor_metrics(var: torch.Tensor, gold: torch.Tensor) -> dict:
    v, g = var.float(), gold.float()
    d = v - g
    maxg = float(g.abs().max())
    maxd = float(d.abs().max())
    ng = float(torch.linalg.vector_norm(g, dtype=torch.float64))
    nv = float(torch.linalg.vector_norm(v, dtype=torch.float64))
    nd = float(torch.linalg.vector_norm(d, dtype=torch.float64))
    dot = float((v * g).sum(dtype=torch.float64))
    return {"max_abs_gold": maxg, "max_abs_diff": maxd, "rel_max": maxd / maxg if maxg else None, "rel_l2": nd / ng if ng else None,
            "cosine": dot / (ng * nv) if ng * nv else None, "mean_abs_diff": float(d.abs().double().mean()),
            "bitwise_equal": bool(torch.equal(var, gold)) if var.dtype == gold.dtype else False, "finite": bool(torch.isfinite(v).all())}


def router_metrics(gold: dict, got: dict, keep: bool) -> dict:
    gi, vi = gold["router_topk_idx"], got["router_topk_idx"]
    inter = (gi[:, :, None] == vi[:, None, :]).any(-1).sum(-1)
    changed = gi.shape[1] - inter
    glog, vlog = gold["router_logits"].float(), got["router_logits"].float()
    top9 = glog.topk(9, dim=-1).values
    gap = top9[:, 7] - top9[:, 8]
    flipped = changed > 0
    dlog = (vlog - glog).abs()
    out = {
        "tokens": int(gi.shape[0]), "flipped_tokens": int(flipped.sum()), "flipped_fraction": float(flipped.double().mean()),
        "changed_experts_mean": float(changed.double().mean()), "changed_experts_max": int(changed.max()),
        "gap_8_9_gold": qdict(gap, (0.0001, 0.001, 0.01, 0.05, 0.1, 0.5)), "gap_8_9_zero_fraction": float((gap == 0).double().mean()),
        "gap_8_9_of_flipped": qdict(gap[flipped]) if bool(flipped.any()) else {"n": 0},
        "logit_abs_diff": qdict(dlog), "weight_abs_diff_max": float((got["router_topk_w"].float() - gold["router_topk_w"].float()).abs().max()),
    }
    if keep:
        out["_gap"] = gap
    return out


def group_sets(groups: torch.Tensor, G: int) -> torch.Tensor:
    """[Q,K] group ids (-1 invalid) -> bool [Q,G]"""
    Q = groups.shape[0]
    sel = torch.zeros(Q, G, dtype=torch.bool)
    ok = groups >= 0
    rows = torch.arange(Q)[:, None].expand_as(groups)
    sel[rows[ok], groups[ok]] = True
    return sel


def indexer_metrics(gold_scores: torch.Tensor, var_scores: torch.Tensor, var_groups: torch.Tensor, cfg, keep: bool,
                    abs_deltas=ABS_DELTAS) -> dict:
    """Score noise and the 512th-group boundary band (design 6.1a). Valid groups of query t: g < (t+1)//ratio."""
    ratio = cfg.indexer_compress_ratio
    K = cfg.indexer_budget // ratio
    gs, vs = gold_scores[0].float(), var_scores[0].float()
    T, G = gs.shape
    nv = (torch.arange(T) + 1) // ratio
    valid = torch.arange(G)[None, :] < nv[:, None]
    ds = (vs - gs).abs()[valid]
    out: dict = {"valid_elements": int(valid.sum()), "dscore": qdict(ds), "K": K}
    sparse = nv > K
    out["queries"] = T
    out["sparse_queries"] = int(sparse.sum())
    dense = ~sparse  # at most K valid groups: the selection must be exactly all valid groups (error 0)
    out["dense_queries"] = int(dense.sum())
    if bool(dense.any()):
        out["dense_selection_mismatch_queries"] = int((group_sets(var_groups[0][dense], G) != valid[dense]).any(-1).sum())
    if not bool(sparse.any()):
        out["note"] = "no query has more than K valid groups: selection is all valid groups"
        return out
    maxd = float(ds.max()) if ds.numel() else 0.0
    gsq, vq = gs[sparse], valid[sparse]
    masked = gsq.masked_fill(~vq, float("-inf"))
    topv, gold_groups = masked.topk(K + 1, dim=-1)
    s512, s513 = topv[:, K - 1], topv[:, K]
    gold_sel = group_sets(gold_groups[:, :K], G)
    var_sel = group_sets(var_groups[0][sparse], G)
    mism = gold_sel ^ var_sel
    dist = (gsq - s512[:, None]).abs()
    d = dist[mism]
    Q = int(sparse.sum())
    nsel = var_sel.sum(-1)
    out.update({
        "boundary_gap_s512_s513": qdict(s512 - s513, (0.0001, 0.001, 0.01, 0.1, 0.5)), "boundary_tie_fraction": float((s512 == s513).double().mean()),
        "selected_count_not_K_queries": int((nsel != K).sum()), "mismatch_elements": int(mism.sum()), "mismatch_queries": int(mism.any(-1).sum()),
        "gold_only": int((gold_sel & ~var_sel).sum()), "var_only": int((var_sel & ~gold_sel).sum()),
        "mismatch_distance_to_s512": qdict(d), "max_abs_dscore": maxd,
    })

    def at_delta(delta: float) -> dict:
        band = ((dist <= delta) & vq).sum(-1)
        return {"delta": delta, "violations": int((d > delta).sum()), "violating_queries": int(((dist > delta) & mism).any(-1).sum()),
                "band_elements_mean": float(band.double().mean()), "band_elements_max": int(band.max()),
                "band_fraction_of_valid_mean": float((band.double() / vq.sum(-1)).mean())}

    out["by_k"] = {f"{k:g}": at_delta(k * maxd) for k in K_FACTORS}
    out["by_abs_delta"] = {f"{x:g}": at_delta(x) for x in abs_deltas}
    ds_sorted = d.sort(descending=True)[0]
    N = Q * K
    out["by_epsilon"] = {f"{e:g}": {"allowed_violations": int(e * N), **at_delta(float(ds_sorted[int(e * N)]) if int(e * N) < ds_sorted.numel() else 0.0)}
                         for e in EPSILONS}
    if keep:
        out["_d"] = d[:SAMPLE_CAP].clone()
    return out


def layer_metrics(gold: dict, got: dict, cfg, keep: bool, abs_deltas=ABS_DELTAS) -> dict:
    out = {}
    for name in ("hc_out", "block_out", "mlp_out", "ple_out"):
        if name in gold:
            ref = got["_out"] if name == "hc_out" else got[name]
            out[name] = tensor_metrics(ref, gold[name])
    out["router"] = router_metrics(gold, got, keep)
    if "indexer_scores" in gold:
        out["indexer"] = indexer_metrics(gold["indexer_scores"], got["indexer_scores"], got["indexer_groups"], cfg, keep, abs_deltas)
    return out


def strip_private(d):
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not k.startswith("_")}
    return d


def collect_private(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k.startswith("_"):
                out[prefix + k[1:]] = v
            else:
                out.update(collect_private(v, prefix + k + "."))
    return out


# ----------------------------------------------------------------------------------------------
# environment shared with p2_45_chain_faults.py
# ----------------------------------------------------------------------------------------------
class Gold:
    """golden_v1 files, verified by sha256 before the first read."""

    def __init__(self, root: str, gm: dict, cfg):
        self.root, self.gm, self.cfg = root, gm, cfg
        self._ok: set[str] = set()

    def load(self, rec: dict) -> dict:
        path = os.path.join(self.root, rec["file"])
        if path not in self._ok:
            if os.path.getsize(path) != rec["bytes"] or sha256_file(path) != rec["sha256"]:
                raise ValueError(f"golden file differs from golden_manifest.json: {path}")
            self._ok.add(path)
        return torch.load(path, weights_only=True)

    def layer(self, name: str, idx: int) -> dict:
        return self.load(self.gm["layers"][str(idx)][name])

    def final(self, name: str) -> dict:
        return self.load(self.gm["final"][name])

    def hc_in(self, name: str, idx: int) -> torch.Tensor:
        if idx == 0:
            return self.load(self.gm["embed"][name])["embed_out"].repeat(1, 1, self.cfg.hc_count)
        return self.layer(name, idx - 1)["hc_out"]


class Env:
    pass


def select_inputs(spec: str, all_names: list[str]) -> list[str]:
    out: list[str] = []
    for tok in spec.split(","):
        tok = tok.strip()
        out += [n for n in all_names if n.startswith(tok)] if tok in ("S", "M", "L") else [tok]
    missing = [n for n in out if n not in all_names]
    if missing:
        raise ValueError(f"unknown inputs {missing}")
    return out


def setup_env(args, rep: Report, selected_spec: str) -> Env | int:
    """Manifest sha checks, config, source, driver, observation wrappers, per-input contexts. Returns Env or an exit code."""
    env = Env()
    try:
        in_man, in_sha, items = load_inputs(args.inputs_dir)
        gm_path = os.path.join(args.golden_dir, "golden_manifest.json")
        gm_sha = sha256_file(gm_path)
        gm = json.load(open(gm_path))
        problems = []
        if gm["inputs_manifest_sha256"] != in_sha or not in_sha.startswith(EXPECT_INPUTS_SHA):
            problems.append(f"inputs_manifest sha {in_sha} (golden manifest records {gm['inputs_manifest_sha256']}, expected prefix {EXPECT_INPUTS_SHA})")
        if not gm_sha.startswith(EXPECT_GOLDEN_SHA):
            problems.append(f"golden_manifest sha {gm_sha}, expected prefix {EXPECT_GOLDEN_SHA}")
        if problems:
            raise ValueError("; ".join(problems))
    except Exception as e:  # noqa: BLE001
        rep.step("manifest_check", ok=False, error=repr(e)[:1500])
        print(f"[p2] ABORT manifest check: {e!r}", flush=True)
        return 2
    rep.step("manifest_check", ok=True, inputs_manifest_sha256=in_sha, golden_manifest_sha256=gm_sha)
    print(f"[p2] inputs_manifest sha256={in_sha} golden_manifest sha256={gm_sha}", flush=True)
    names_all = [i["name"] for i in items]
    env.selected = select_inputs(selected_spec, names_all)
    env.items = {i["name"]: i for i in items}
    env.in_sha, env.gm_sha, env.gm, env.rule = in_sha, gm_sha, gm, in_man["nll_rule"]
    env.cfg = sd.load_text_config(args.snapshot)
    env.src = sd.SafetensorsWeightSource(args.snapshot, env.cfg)
    env.drv = sd.Qwen4StreamDriver(env.cfg, env.src)
    env.gold = Gold(args.golden_dir, gm, env.cfg)
    install_patches()  # router logits + indexer scores observation, p2_2_golden.py
    embed, env.mixer, env.lm_head = env.drv._top()
    env.ctx = []
    c = env.drv.config
    with torch.no_grad():
        for n in env.selected:
            ids = torch.tensor([env.items[n]["ids"]], dtype=torch.long)
            emb = embed(ids)
            pos, mask, conv = env.drv._positions_and_masks(c, emb)
            env.ctx.append({"name": n, "set": env.items[n]["set"], "ids": ids, "T": ids.shape[1], "pe": env.drv.rotary(emb, pos), "mask": mask, "conv": conv})
    return env


def band_check_gold(env: Env, x: dict, idx: int, gold: dict) -> bool:
    """The metric code's selection rule reproduces the golden indexer indices when HF select_compression_indices runs on the golden scores."""
    ref = ORIG["select"](gold["indexer_scores"], x["mask"], env.cfg.indexer_budget, env.cfg.indexer_compress_ratio)
    return bool(torch.equal(ref, gold["indexer_idx"]))


def estimate_noise_disk(n_layers: int, n_variants: int, longest: int) -> int:
    return n_layers * n_variants * (SAMPLE_CAP * 4 + longest * 4) + 50_000_000


# ----------------------------------------------------------------------------------------------
def aggregate(detail_dir: str, cfg) -> dict:
    """Worst case over layers and inputs per (layer class, variant) from the per-layer detail files."""
    agg: dict = {}
    for fn in sorted(os.listdir(detail_dir)):
        if not fn.endswith(".json"):
            continue
        det = json.load(open(os.path.join(detail_dir, fn)))
        idx = det["layer"]
        cls = "gdn_ple" if det["has_ple"] else ("gdn" if det["layer_type"] == "linear_attention" else "sparse_attn")
        for vname, per_in in det["variants"].items():
            a = agg.setdefault(cls, {}).setdefault(vname, {"layers": [], "rel_l2_hc_out_max": 0.0, "rel_max_hc_out_max": 0.0, "cosine_hc_out_min": 1.0,
                                                          "rel_l2_block_out_max": 0.0, "router_flipped_fraction_max": 0.0, "indexer_max_abs_dscore_max": 0.0})
            a["layers"].append(idx)
            for m in per_in.values():
                if "hc_out" not in m:
                    continue
                a["rel_l2_hc_out_max"] = max(a["rel_l2_hc_out_max"], m["hc_out"]["rel_l2"] or 0.0)
                a["rel_max_hc_out_max"] = max(a["rel_max_hc_out_max"], m["hc_out"]["rel_max"] or 0.0)
                a["cosine_hc_out_min"] = min(a["cosine_hc_out_min"], m["hc_out"]["cosine"] if m["hc_out"]["cosine"] is not None else 1.0)
                a["rel_l2_block_out_max"] = max(a["rel_l2_block_out_max"], m["block_out"]["rel_l2"] or 0.0)
                a["router_flipped_fraction_max"] = max(a["router_flipped_fraction_max"], m["router"]["flipped_fraction"])
                if "indexer" in m:
                    a["indexer_max_abs_dscore_max"] = max(a["indexer_max_abs_dscore_max"], m["indexer"]["dscore"].get("max", 0.0))
    return agg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", default=INPUTS_DIR_DEFAULT)
    ap.add_argument("--golden-dir", default=GOLDEN_DIR_DEFAULT)
    ap.add_argument("--noise-dir", default=NOISE_DIR_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--inputs", default="S,M0,L0", help="input names or set letters, comma separated")
    ap.add_argument("--variants", default="", help="comma separated variant names (default: all)")
    ap.add_argument("--layers", default="", help="comma separated layer indices (default: all 40)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--inject-gold", action="store_true", help="force the golden router top-8 ids and indexer indices into every variant run (DEC-077 p4, DEC-081 item 2)")
    ap.add_argument("--max-disk-gb", type=float, default=10.0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if args.inject_gold:  # never write over the non-injected results
        if args.out == OUT_DEFAULT:
            args.out = os.path.join(os.path.dirname(OUT_DEFAULT), "p2_3_noise_injected.json")
        if os.path.basename(args.noise_dir.rstrip("/")) == "noise":
            args.noise_dir = os.path.join(os.path.dirname(args.noise_dir.rstrip("/")), "noise_injected")
    prior = json.load(open(args.out)) if (args.resume and os.path.isfile(args.out)) else None
    if prior is not None and bool(prior.get("inject_gold")) != bool(args.inject_gold):
        raise SystemExit(f"{args.out} was written with inject_gold={prior.get('inject_gold')}; refusing to mix")
    rep = Report(args.out)
    if prior is not None:
        rep.doc = prior
    rep.doc.update({"stage": "P2-3", "inject_gold": bool(args.inject_gold)})
    if args.inject_gold:
        rep.doc["injection"] = {
            "router": "top-8 expert ids of golden_v1 router_topk_idx are forced; routing weights are recomputed from the variant logits (HF formula) for those ids",
            "indexer": "select_compression_indices returns the golden indexer_idx; the variant's own group selection and scores are still captured and compared (band metrics)",
            "excluded_variants": INJECT_EXCLUDED,
        }
    progress = set(tuple(x) for x in rep.doc.get("progress", []))
    failures: list[str] = []
    variants = [v for v in P23_VARIANTS if not args.variants or v.name in args.variants.split(",")]
    if args.inject_gold:
        variants = [v for v in variants if v.name in INJECT_VARIANTS]

    env = setup_env(args, rep, args.inputs)
    if isinstance(env, int):
        return env
    cfg = env.cfg
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(cfg.num_hidden_layers))
    longest = max(x["T"] for x in env.ctx)
    est = estimate_noise_disk(len(layers), len(variants), longest)
    free = shutil.disk_usage(os.path.dirname(args.noise_dir)).free
    print(f"[p2_3] disk estimate (upper bound) {est / 1e9:.2f} GB, limit {args.max_disk_gb} GB, free {free / 1e9:.0f} GB", flush=True)
    rep.step("disk_estimate", ok=est / 1e9 <= args.max_disk_gb, estimate_bytes=est, limit_gb=args.max_disk_gb, free_bytes=free)
    if est / 1e9 > args.max_disk_gb:
        return 3
    detail_dir = os.path.join(args.noise_dir, "detail")
    sample_dir = os.path.join(args.noise_dir, "samples")
    os.makedirs(detail_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)
    rep.step("setup", ok=True, inputs=[(x["name"], x["T"]) for x in env.ctx], variants=[v.name for v in variants], layers=layers, resume=args.resume, **mem())

    control_ok = True
    for idx in layers:
        todo = [v for v in variants if (str(idx), v.name) not in progress]
        if not todo:
            continue
        try:
            ltype = cfg.layer_types[idx]
            base = env.drv._build_layer(idx)
            has_ple = base.ple is not None
            det_path = os.path.join(detail_dir, f"layer_{idx:02d}.json")
            det = json.load(open(det_path)) if os.path.isfile(det_path) else {"layer": idx, "layer_type": ltype, "has_ple": has_ple, "variants": {}}
            golds = {x["name"]: env.gold.layer(x["name"], idx) for x in env.ctx}
            h_in = {x["name"]: env.gold.hc_in(x["name"], idx) for x in env.ctx}
            band_ok = None
            if ltype != "linear_attention":
                band_ok = all(band_check_gold(env, x, idx, golds[x["name"]]) for x in env.ctx)
                det["gold_selection_reproduced"] = band_ok
                if not band_ok:
                    failures.append(f"layer{idx}:gold_selection_not_reproduced")
            for v in todo:
                if not v.applies(ltype):
                    det["variants"][v.name] = {"not_applicable": ltype}
                    progress.add((str(idx), v.name))
                    continue
                reset_hwm()
                t0 = time.perf_counter()
                CALLS.clear()
                layer = build_layer(env.drv, idx, v) if v.needs_reload else base
                per_input, samples = {}, {}
                with Patches() as P:
                    install_variant(P, layer, v, inject=args.inject_gold)
                    for x in env.ctx:
                        t1 = time.perf_counter()
                        if args.inject_gold:
                            INJECT["router_idx"] = golds[x["name"]]["router_topk_idx"]
                            INJECT["indexer_idx"] = golds[x["name"]].get("indexer_idx")
                        try:
                            got = forward_layer(layer, idx, h_in[x["name"]], x, v.fp32)
                        finally:
                            INJECT["router_idx"] = INJECT["indexer_idx"] = None
                        keep = x["T"] == longest
                        m = layer_metrics(golds[x["name"]], got, cfg, keep)
                        m["fwd_s"] = round(time.perf_counter() - t1, 3)
                        if keep:
                            for k, t in collect_private(m).items():
                                samples[k] = t
                        per_input[x["name"]] = strip_private(m)
                        del got
                if layer is not base:
                    del layer
                calls = dict(CALLS)
                expected_calls = {"V2_act_fp8": "experts", "V1_fp32": "experts", "V3_scale_bf16": "dequant_bf16_scale", "V6_router_sdk": "router", "V8_ties": "router"}
                if v.tp:
                    expected_calls[v.name] = "tp_linear"
                if v.gdn:
                    expected_calls[v.name] = "gdn_" + v.gdn
                eff = expected_calls.get(v.name)
                effective = True if eff is None else calls.get(eff, 0) > 0
                if v.name == "V8_ties" and ltype != "linear_attention":
                    effective = effective and calls.get("topk", 0) > 0
                if args.inject_gold:  # the injection itself must have run on every layer, every variant
                    effective = effective and calls.get("inject_router", 0) > 0 and (ltype == "linear_attention" or calls.get("inject_indexer", 0) > 0)
                control = None
                if v.name == "V0_control":
                    control = all(per_input[n]["hc_out"]["bitwise_equal"] and per_input[n]["block_out"]["bitwise_equal"] and per_input[n]["mlp_out"]["bitwise_equal"]
                                  and per_input[n]["router"]["flipped_tokens"] == 0 and per_input[n]["router"]["weight_abs_diff_max"] == 0.0 for n in per_input)
                    control_ok = control_ok and control
                    if not control:
                        failures.append(f"layer{idx}:control_not_bitwise")
                if not effective:
                    failures.append(f"layer{idx}:{v.name}:patch_not_effective")
                det["variants"][v.name] = per_input
                det.setdefault("patch_calls", {})[v.name] = calls
                atomic_json(det_path, det)
                if samples:
                    torch.save(samples, os.path.join(sample_dir, f"layer_{idx:02d}_{v.name}.pt"))
                progress.add((str(idx), v.name))
                rep.doc["progress"] = sorted([list(p) for p in progress])
                worst = max((m["hc_out"]["rel_l2"] or 0.0) for m in per_input.values())
                rep.step(f"layer{idx}_{v.name}", ok=effective and control in (None, True), layer_type=ltype, seconds=round(time.perf_counter() - t0, 2),
                         hc_out_rel_l2_worst=worst, patch_calls=calls, patch_effective=effective, control_bitwise=control, **mem())
                release()
            del base, golds, h_in
            release()
            rep.doc["aggregate"] = aggregate(detail_dir, cfg)
            rep.flush()
        except Exception as e:  # noqa: BLE001
            rep.step(f"layer{idx}", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
            failures.append(f"layer{idx}:error")
            release()
    rep.doc["aggregate"] = aggregate(detail_dir, cfg)
    rep.doc["pass"] = {"control_bitwise_all_layers": control_ok, "failures": failures, "variants": [v.name for v in variants], "layers": layers,
                       "inputs": [x["name"] for x in env.ctx], "inputs_manifest_sha256": env.in_sha, "golden_manifest_sha256": env.gm_sha,
                       "note": "raw distributions only; tolerances are decided elsewhere from this file"}
    rep.flush()
    env.drv.source.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
