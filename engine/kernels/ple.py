"""TASK-103 U14: PLE (per-layer n-gram embedding injection of decoder layer idx 1) for Qwen4-35B-A3B-FP8 on RNGD TP2 (design P1_DESIGN_DRAFT.md v2.1 section 3 row U14, 4, 5.2).

Math (HF ``Qwen4MoeTextPLELayer.forward`` M:966-990; caller adds ``h = h + ple_out`` M:1547-1550):
  key   = norm_key(key_proj(emb))            [T,4,2048]   (group RMSNorm with (1+w), eps)           M:978
  value = value_proj(emb)                    [T,2048]                                                M:979
  q     = norm_query(h)                      [T,4,2048]   (h = 4-stream residual [T,8192])           M:980
  gate  = sum_d(key*q) / sqrt(2048)          [T,4]                                                   M:981
  gate  = sqrt(clamp_min(|gate|, 1e-6)) * sign(gate)                                                 M:982
  gv    = sigmoid(gate) * value[:,None,:]    [T,4,2048]                                              M:983
  gvn   = norm_conv(gv.flatten)              [T,8192]                                                M:984
  out   = gv.flatten + silu(dilated_depthwise_conv1d(gvn, k=4, dilation=3, causal))                  M:985-989 (causal_conv1d_fn, activation silu, M:945-966)
``emb`` is the host n-gram result ``bf16[T,2048]`` (``host/ngram_host.py``); the hash and the 20 GB table never reach the device.

Kernels (collectives counted as explicit tcl.all_reduce/all_gather/reduce_scatter/all_to_all calls in the source):
  ple_broadcast  decode (T=1) and any replicated call: every chip computes everything, 0 collectives.
  ple_t_shard    prefill: tokens split over the 2 chips (T.o); ``gv`` is all_gather'ed once (the conv needs the 9 previous frames across the chip boundary),
                 norm_conv and the conv windows are computed on all T tokens on every chip, each chip keeps its own rows (chip_slice). 1 collective.
Conv state (HF conv-state slot 1, ``(4-1)*3 = 9`` frames of ``gvn``, M:930, 956): input ``conv_state bf16[9,8192]`` (frames oldest first, zeros for a new
request = causal zero left padding), output ``new_state bf16[9,8192]`` = frames ``[n_valid, n_valid+9)`` of ``cat(conv_state, gvn)``; ``state_index
i32[9] = n_valid + arange(9)`` is a host-computed input (n_valid = real tokens, padded chunk tail tokens never enter the state, design section 4 "tail padding").

Layout notes: see ``UNITS['U14'].weight_layout_notes``. Every weight is replicated on both chips (``.broadcast()``), HF layout, only views.

TCL API evidence (SDK = ``$SP/furiosa``, copied read-only for reading):
  * ``@tcl.kernel`` with ``.broadcast()/.shard()`` annotations, ``SplitAxis`` T, all_gather + reshape to ``[T.org, ...].broadcast()``:
    kernels/qwen3_5/optimized/lin_in_w16a16.py:62-90 (``lin_in_t_shard``).
  * ``chip_slice(broadcast_split, T.o, list(range(T.o.size)))`` -> ``.shard(T.o)``: kernels/common/hidden_layout.py:20-29; tcl/_kernel_function/_kernel_ops.py:2752-2832.
  * group RMSNorm with ``one_centered=True`` (normed*w + normed): kernels/common/rms_norm.py:71-104.
  * ``einsum_dpe`` / ``einsum_dpe_scale_typed``: kernels/common/contract.py:31-35, 77-84. ``binary_add``: kernels/common/math.py:17-23. ``broadcast_to``: kernels/common/tensor.py:204-206.
  * depthwise conv on the vector engine with ``concat`` window, ``slice(..., output_axis=)``, ``_ve_conv_silu_bf16``: kernels/common/linear_attention/conv.py:63-70, 124-155
    (decode precedent). The dilated taps are 4 slices of the length axis at offsets 0,3,6,9 (``slice`` with a resized ``output_axis``: conv.py:129).
  * ``tcl.gather(table, indices, axis)`` replacing the gathered axis by the indices axes: tcl/_kernel_function/_kernel_ops.py:934-1057.
  * ``instantiate(bindings=, strict=True, config=, constexpr=)``: kernels/qwen3_5/entrypoints/qwen3_5_w16a16/leaf.py:683-690; SplitAxis bindings: kernels/common/entrypoints/topology.py:41-48.
[미확인] (no run was made): (a) gate path ``contract`` with batch axes on two activations (precedent: attention QK, dispatch.py:431-445 style batch axes), (b) ``fetch.typecast`` of a
broadcast-materialized value in ``_gate_apply``, (c) T=1 shapes through ``concat(output_axis_at=(WT, 0))`` with different axis names (precedent conv.py:128 uses (W, 1)),
(d) compile RSS / tactic for the [T,4,8192] window at T=2048.
"""
from __future__ import annotations

import math
import os
import sys

import torch

import furiosa.tcl as tcl
from furiosa.tcl import bf16, i32

from furiosa.kernels.common.contract import einsum_dpe, einsum_dpe_scale_typed
from furiosa.kernels.common.math import binary_add
from furiosa.kernels.common.rms_norm import rms_norm_bf16
from furiosa.kernels.common.tensor import typecast_broadcast_to

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import KernelInputs, Shape, UnitSpec  # noqa: E402  (kernels/spec.py, same directory; no package-relative import so file-path loading works)

HIDDEN, HC, HS_WIDTH, EMB_DIM, CONV_K, DILATION = 2048, 4, 8192, 2048, 4, 3
CONV_STATE = (CONV_K - 1) * DILATION  # 9, M:930
_SNAPSHOT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
RMS_EPS = 1e-6  # Qwen4MoeTextConfig.rms_norm_eps default; the simulator script asserts it equals the snapshot config
GATE_SCALE = 1.0 / math.sqrt(HIDDEN)

# ruff: noqa: F821  (T, D, S, E, HS, Wk, Wst, WT are axis symbols parsed by TCL)


# ---------------------------------------------------------------------------------------------------- tensor operations
@tcl.tensor_operation
def _gate_mag(gate):
    """sqrt(max(|gate|, 1e-6)) in f32 (M:982 without the sign)."""
    a = tcl.operation.absf(gate)
    m = tcl.operation.maxf(a, 1e-6)
    s = tcl.operation.sqrt(m)
    return tcl.commit.typecast(s, tcl.f32)


@tcl.tensor_operation
def _gate_sigmoid(gate, mag):
    """sigmoid(sqrt(|g|)*sign(g)) = sigmoid(g / sqrt(max(|g|,1e-6))). Differs from HF only for |g| < 1e-6 (HF: +-1e-3, here g*1e3, |.| < 1e-3 -> sigmoid within 2.5e-4)."""
    r = tcl.operation.divf(gate, mag)
    s = tcl.operation.sigmoid(r)
    return tcl.commit.typecast(s, tcl.f32)


@tcl.tensor_operation
def _gate_apply(value_b, sig):
    """gv = bf16(sigmoid(gate) * value); value_b is the value broadcast over the stream axis."""
    v = tcl.fetch.typecast(value_b, tcl.f32)
    out = tcl.operation.mulf(v, sig)
    return tcl.commit.typecast(out, tcl.bf16)


@tcl.tensor_operation
def _ve_conv_silu_bf16(window, weight, reduce_axes):
    """silu(sum over the window of window * weight) on the vector engine, committed as bf16 (copy of kernels/common/linear_attention/conv.py:63-70)."""
    window_f32 = tcl.fetch.typecast(window, tcl.f32)
    t0 = tcl.operation.mulf(window_f32, weight)
    t1 = tcl.operation.reduce(t0, axes=reduce_axes, op=tcl.Addf)
    t2 = tcl.operation.sigmoid(t1)
    t3 = tcl.operation.mulf(t1, t2)
    return tcl.commit.typecast(t3, tcl.bf16)


# ---------------------------------------------------------------------------------------------------- shared kernel pieces
def _gate_values(h3, emb, key_w, value_w, nk_w, nq_w, TX, S, D, eps):
    """gv ``[*TX, S, D]`` bf16 from the stream ``h3`` and the n-gram rows ``emb [*TX, E]``. ``TX`` is the list of token axes."""
    key = einsum_dpe(emb, key_w, [*TX, S, D], tcl.bf16)  # contract E
    key_n = rms_norm_bf16(key, nk_w, [D], eps, float(D.size), one_centered=True)
    q_n = rms_norm_bf16(h3, nq_w, [D], eps, float(D.size), one_centered=True)
    value = einsum_dpe(emb, value_w, [*TX, D], tcl.bf16)
    gate = einsum_dpe_scale_typed(key_n, q_n, [*TX, S], GATE_SCALE, tcl.f32)  # sum_d(key*q)/sqrt(2048), f32
    mag = _gate_mag(gate)
    sig = _gate_sigmoid(gate, mag)
    value_b = typecast_broadcast_to(value, tcl.bf16, [*TX, S, D])
    return _gate_apply(value_b, sig)


def _conv_norm(gv, nc_w, D, eps, hints=None):
    """gvn = norm_conv(gv) (group RMSNorm with (1+w) over D), same shape as ``gv``. ``hints``: optional compiler hints (replicated call inside a chip-split kernel)."""
    return rms_norm_bf16(gv, nc_w, [D], eps, float(D.size), one_centered=True, compiler_hints=hints)


def _conv_taps(src, T_axis, WT, Wk, HS, hints=None):
    """The 4 dilated taps (offsets 0,3,6,9) of ``src [WT, HS]`` for T_axis output frames, concatenated -> ``[T_axis, Wk, HS]``. ``hints``: optional compiler hints."""
    One = tcl.Axis(1)
    src1 = tcl.reshape(src, to=[WT, One, HS], compiler_hints=hints)
    taps = [tcl.slice(src1, WT, k * DILATION, output_axis=T_axis, compiler_hints=hints) for k in range(CONV_K)]  # each [T_axis, One, HS]
    return tcl.concat(taps, output_axis_at=(Wk, 1), compiler_hints=hints)  # the four One axes merge into Wk (conv.py:128 pattern)


def _conv_window(src, T_axis, WT, Wk, HS, conv_w):
    """silu(dilated depthwise conv) of the frames [9, 9+T) of ``src [WT, HS]`` -> ``[T_axis, HS]`` bf16 (taps at offsets 0,3,6,9)."""
    return _ve_conv_silu_bf16(_conv_taps(src, T_axis, WT, Wk, HS), conv_w, [Wk])


@tcl.kernel
def ple_broadcast(
    hidden: bf16[T, HS].broadcast(),  # residual stream h (4 streams x 2048)
    emb: bf16[T, E].broadcast(),  # host n-gram rows * weight_scale
    conv_state: bf16[Wst, HS].broadcast(),  # previous 9 gvn frames
    state_index: i32[Wst].broadcast(),  # n_valid + arange(9)
    key_w: bf16[S, D, E].broadcast(),  # key_proj.weight [8192,2048] viewed [4,2048,2048]
    value_w: bf16[D, E].broadcast(),
    norm_key_w: bf16[S, D].broadcast(),  # [8192] viewed [4,2048]
    norm_query_w: bf16[S, D].broadcast(),
    norm_conv_w: bf16[S, D].broadcast(),
    conv_w: bf16[HS, Wk].broadcast(),  # conv1d.weight [8192,1,4] viewed [8192,4]
    WT: tcl.Axis,  # conv source length = Wst + T (appears only in the body)
    eps: tcl.constexpr[float],
) -> (bf16[T, HS].broadcast(), bf16[Wst, HS].broadcast()):
    tcl.static_assert(HS.size == S.size * D.size)
    tcl.static_assert(WT.size == T.size + Wst.size)
    tcl.static_assert(Wk.size == 4)
    h3 = tcl.reshape(hidden, to=[T, S, D])
    gv = _gate_values(h3, emb, key_w, value_w, norm_key_w, norm_query_w, [T], S, D, eps)
    gv_flat = tcl.reshape(gv, to=[T, HS])
    gvn_flat = tcl.reshape(_conv_norm(gv, norm_conv_w, D, eps), to=[T, HS])
    src = tcl.concat([conv_state, gvn_flat], output_axis_at=(WT, 0))
    conv = _conv_window(src, T, WT, Wk, HS, conv_w)
    out = binary_add(gv_flat, conv, output_type=tcl.bf16)
    new_state: bf16[Wst, HS].broadcast() = tcl.gather(src, state_index, WT)
    return out, new_state


@tcl.kernel
def ple_t_shard(
    hidden: bf16[T.o, T.i, HS].shard(T.o),  # token-split residual stream (design section 1.3)
    emb: bf16[T.o, T.i, E].shard(T.o),
    conv_state: bf16[Wst, HS].broadcast(),
    state_index: i32[Wst].broadcast(),
    key_w: bf16[S, D, E].broadcast(),
    value_w: bf16[D, E].broadcast(),
    norm_key_w: bf16[S, D].broadcast(),
    norm_query_w: bf16[S, D].broadcast(),
    norm_conv_w: bf16[S, D].broadcast(),
    conv_w: bf16[HS, Wk].broadcast(),
    T: tcl.SplitAxis,
    WT: tcl.Axis,  # conv source length = Wst + T.org + 1 (appears only in the body; the extra zero row keeps the length even)
    eps: tcl.constexpr[float],
) -> (bf16[T.o, T.i, HS].shard(T.o), bf16[Wst, HS].broadcast()):
    tcl.static_assert(HS.size == S.size * D.size)
    tcl.static_assert(WT.size == T.org.size + Wst.size + 1)
    tcl.static_assert(Wk.size == 4)
    h3 = tcl.reshape(hidden, to=[T.o, T.i, S, D])
    gv = _gate_values(h3, emb, key_w, value_w, norm_key_w, norm_query_w, [T.o, T.i], S, D, eps)
    gv_flat = tcl.reshape(gv, to=[T.o, T.i, HS])
    gathered = tcl.all_gather(gv, T.o)  # the only collective: the conv needs the previous tokens of the other chip. gv (not gvn) is gathered and norm_conv runs on the gathered rows, so the conv source is a compute result, never the raw collective output
    gv_full: bf16[T.org, S, D].broadcast() = tcl.reshape(gathered)
    bcast = tcl.compiler_hints(layout={tcl.Chip: tcl.Broadcast})  # pin the replicated conv path on both chips (precedent: last_mlp_w16a16.py:40-48, full_in_w16a16.py:76-81). Without it the compiler failed: "cannot place shape [I_1=266, 1_1=8192] on chip axis I_128=2"; the pin fixed it (NPU P256/P1024/P2048), the mechanism is not verified
    gvn_full = tcl.reshape(_conv_norm(gv_full, norm_conv_w, D, eps, bcast), to=[T.org, HS], compiler_hints=bcast)
    PadRow = tcl.Axis(1)
    pad_row: bf16[PadRow, HS].broadcast() = tcl.full(0.0, axes=[PadRow, HS], element_type=tcl.bf16)
    src: bf16[WT, HS].broadcast() = tcl.concat([conv_state, gvn_full, pad_row], output_axis_at=(WT, 0), compiler_hints=bcast)
    window_full = _conv_taps(src, T.org, WT, Wk, HS, bcast)  # [T.org, Wk, HS] broadcast
    new_state: bf16[Wst, HS].broadcast() = tcl.gather(src, state_index, WT, compiler_hints=bcast)
    window_split: bf16[T.o, T.i, Wk, HS].broadcast() = tcl.reshape(window_full, compiler_hints=bcast)
    window_local: bf16[T.o, T.i, Wk, HS].shard(T.o) = tcl.chip_slice(window_split, T.o, list(range(T.o.size)))  # slice BEFORE the conv so the chip axis never reaches `src [WT, HS]`
    conv_local = _ve_conv_silu_bf16(window_local, conv_w, [Wk])
    out = binary_add(gv_flat, conv_local, output_type=tcl.bf16)
    return out, new_state


# ---------------------------------------------------------------------------------------------------- UnitSpec
def _bindings(p: dict) -> dict:
    from furiosa.kernels.common.entrypoints.topology import chip_split

    T, chips = int(p["T"]), int(p.get("chips", 1))
    b = {"D": HIDDEN, "S": HC, "E": EMB_DIM, "HS": HS_WIDTH, "Wk": CONV_K, "Wst": CONV_STATE, "WT": T + CONV_STATE + (1 if chips > 1 else 0)}
    b["T"] = chip_split(T, chips, "T") if chips > 1 else T
    return b


def build(shape: Shape):
    """tcl Kernel for one compiled call shape. ``chips`` = 1 -> ple_broadcast (decode/replicated), 2 -> ple_t_shard (prefill, tokens split)."""
    from furiosa.kernels.qwen3_5.entrypoints.config import get_tp_compiler_config

    p = shape.params
    b = _bindings(p)
    fn = ple_t_shard if int(p.get("chips", 1)) > 1 else ple_broadcast
    # get_tp_compiler_config reads only the bindings keys ('T' -> tokenwise config, leaf.py:683-690 pattern); hf_config is unused there
    cfg = get_tp_compiler_config(b, {}, hierarchical_tactic_population=True)
    return fn.instantiate(bindings=b, strict=True, config=cfg, constexpr={"eps": float(p.get("eps", RMS_EPS))})


def _synthetic_weights(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def r(*s, scale=0.02):
        return (scale * torch.randn(*s, generator=g)).to(torch.bfloat16)

    return {
        "ple.key_proj.weight": r(HS_WIDTH, EMB_DIM), "ple.value_proj.weight": r(HIDDEN, EMB_DIM),
        "ple.norm_key.weight": r(HS_WIDTH, scale=0.1), "ple.norm_query.weight": r(HS_WIDTH, scale=0.1), "ple.norm_conv.weight": r(HS_WIDTH, scale=0.1),
        "ple.conv1d.weight": r(HS_WIDTH, 1, CONV_K, scale=0.5),
    }


def _stored_view(w: dict, key: str, stored: tuple, view: tuple) -> torch.Tensor:
    """Weight ``key`` as stored in the layout files (shape ``stored``) -> the kernel's host view ``view`` (same element order)."""
    t = w[key]
    if tuple(t.shape) != stored:
        raise ValueError(f"{key}: expected stored shape {stored}, got {tuple(t.shape)}")
    return t.reshape(view).contiguous()


_EMBED_KEY = "model.language_model.embed_tokens.weight"


def _snapshot() -> str:
    return os.environ.get("T103_SNAPSHOT", _SNAPSHOT)


def _recover_ids(embed_out: torch.Tensor) -> torch.Tensor:
    """Token ids of a golden sequence from its ``embed_out [1,Tg,2048]`` (the golden files carry no ids): nearest row of the snapshot embedding table, then an EXACT row
    equality check (the golden embed_out is the bf16 table row), so a wrong id is an error and never silently used."""
    import json

    from safetensors import safe_open

    snap = _snapshot()
    with open(os.path.join(snap, "model.safetensors.index.json"), encoding="utf-8") as f:
        shard = json.load(f)["weight_map"][_EMBED_KEY]
    e = embed_out.reshape(-1, EMB_DIM).to(torch.bfloat16)
    with safe_open(os.path.join(snap, shard), framework="pt", device="cpu") as f:
        table = f.get_tensor(_EMBED_KEY)
    if table.dtype != torch.bfloat16 or table.shape[1] != EMB_DIM:
        raise ValueError(f"{_EMBED_KEY}: expected bf16 [V,{EMB_DIM}], got {table.dtype} {tuple(table.shape)}")
    ef = e.float()
    best = torch.full((e.shape[0],), float("-inf"))
    ids = torch.zeros(e.shape[0], dtype=torch.long)
    for s in range(0, table.shape[0], 32768):
        c = table[s : s + 32768].float()
        v, i = (ef @ c.T - 0.5 * (c * c).sum(-1)).max(dim=1)  # argmin of the euclidean distance
        upd = v > best
        best, ids = torch.where(upd, v, best), torch.where(upd, i + s, ids)
    if not torch.equal(table[ids], e):
        raise ValueError("golden embed_out rows are not exact rows of the snapshot embedding table: token ids cannot be recovered")
    return ids


def _golden_ple(T: int, w: dict, golden: dict):
    """Kernel inputs of layer 1 from the runner golden (``prev_hc_out`` = layer-0 hc_out = PLE input h, ``embed_out``, ``ple_out``, all ``[1,Tg,*]``).

    Derivation (KN-002, no kernel code): ids <- embed_out rows; n-gram rows <- host/ngram_host.py (HF hash + pread); ONE HF ``Qwen4MoeTextPLELayer`` call over the whole golden
    sequence gives ``ple_out`` and ``gvn`` (norm_conv output); it must reproduce ``golden["ple_out"]`` (else error). Decode (T=1) = the LAST golden row with the conv state =
    the 9 preceding ``gvn`` frames; prefill (T>1) = the first T rows with a zero state. ``reference_extra`` carries the HF rows and the HF new_state for ``reference``."""
    hp = os.path.join(_KERNELS_DIR, "..", "host")
    if hp not in sys.path:
        sys.path.insert(0, hp)
    from ngram_host import NGramHost
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    for k in ("prev_hc_out", "embed_out", "ple_out"):
        if k not in golden:
            raise ValueError(f"U14 golden mode needs the layer-1 golden keys prev_hc_out, embed_out, ple_out (missing {k}); use --layer 1 --golden")
    tg = golden["prev_hc_out"].reshape(-1, HS_WIDTH).shape[0]
    n_real = 1 if T == 1 else min(T, tg)  # prefill with a golden shorter than the bucket: the bucket is padded on the right with zero rows (hidden, emb); n_valid = real rows
    hid_all = golden["prev_hc_out"].reshape(tg, HS_WIDTH).to(torch.bfloat16)
    cfg = Qwen4MoeConfig.from_pretrained(_snapshot()).text_config
    ids = _recover_ids(golden["embed_out"])
    host = NGramHost(_snapshot(), 1, cfg)
    try:
        emb_all = host.rows(ids, host.new_state()).to(torch.bfloat16)
    finally:
        host.close()
    m = hf_ple_module(cfg, w)
    m.ple_embedding = _EmbShim(emb_all.reshape(1, tg, EMB_DIM))
    cap = {}
    hk = m.norm_conv.register_forward_hook(lambda _m, _a, out: cap.__setitem__("gvn", out.detach().clone()))
    with torch.no_grad():
        out_all = m(hid_all.reshape(1, tg, HS_WIDTH), torch.zeros(1, tg, dtype=torch.long), None).reshape(tg, HS_WIDTH)
    hk.remove()
    gvn_all = cap["gvn"].reshape(tg, HS_WIDTH)
    gold = golden["ple_out"].reshape(tg, HS_WIDTH).double()
    rel = float((out_all.double() - gold).norm() / gold.norm())
    if rel > 0.05:
        raise ValueError(f"HF PLE call over the golden sequence does not reproduce golden ple_out (rel_l2 {rel:.4g}): n-gram/id derivation is wrong")
    zeros9 = torch.zeros(CONV_STATE, HS_WIDTH, dtype=torch.bfloat16)
    if T == 1:
        t = tg - 1
        prev = torch.cat([zeros9, gvn_all[:t]])[-CONV_STATE:]  # the 9 frames before the last token (zero left padding if t < 9)
        sl, state, full = slice(t, t + 1), prev, torch.cat([zeros9, gvn_all[: t + 1]])
    else:
        sl, state, full = slice(0, n_real), zeros9, torch.cat([zeros9, gvn_all[:n_real]])
    state_index = ((n_real if T > 1 else T) + torch.arange(CONV_STATE)).to(torch.int32)  # n_valid = real tokens
    extra = {"ple_out": out_all[sl].contiguous(), "new_state": full[-CONV_STATE:].contiguous(), "golden_rel_l2": rel, "ids_rows": int(ids.numel()), "n_real": n_real}
    hid, emb = hid_all[sl].contiguous(), emb_all[sl].contiguous()
    if T > 1 and n_real < T:
        hid = torch.cat([hid, torch.zeros(T - n_real, HS_WIDTH, dtype=hid.dtype)])
        emb = torch.cat([emb, torch.zeros(T - n_real, EMB_DIM, dtype=emb.dtype)])
    return hid, emb, state.contiguous(), state_index, extra


def make_inputs(shape: Shape, layer_state: dict | None, golden: dict | None) -> tuple:
    """Kernel argument order: hidden, emb, conv_state, state_index, key_w, value_w, norm_key_w, norm_query_w, norm_conv_w, conv_w.

    layer_state: HF-layout tensors of layer 1 (keys ``ple.key_proj.weight`` ...; sdk_layout/L01_chip{c}.safetensors, replicated). None -> synthetic weights (seed 7).
    golden: (a) runner format (``prev_hc_out``, ``embed_out``, ``ple_out`` of golden_v1 layer 1, needs layer_state): derived by ``_golden_ple``, returns a ``spec.KernelInputs``;
    (b) dict(hidden=[T,8192] bf16 layer input h, emb=[T,2048] bf16 host n-gram rows, conv_state=[9,8192] optional, n_valid=int optional) (simulator tests). None -> synthetic (seed 11).
    """
    T = int(shape.params["T"])
    w = layer_state if layer_state is not None else _synthetic_weights(7)
    extra = None
    if golden is not None and "prev_hc_out" in golden:
        if layer_state is None:
            raise ValueError("U14 golden mode needs layer_state (the layer-1 ple.* weights): pass --layer 1")
        hidden, emb, state, state_index, extra = _golden_ple(T, w, golden)
    elif golden is not None:
        if "hidden" not in golden or "emb" not in golden:
            raise ValueError(f"U14 golden mode unsupported for golden keys {sorted(golden)}: need prev_hc_out/embed_out/ple_out (runner) or hidden/emb (simulator)")
        hidden, emb = golden["hidden"].reshape(T, HS_WIDTH).to(torch.bfloat16), golden["emb"].reshape(T, EMB_DIM).to(torch.bfloat16)
        state = golden.get("conv_state", torch.zeros(CONV_STATE, HS_WIDTH, dtype=torch.bfloat16))
        n_valid = int(golden.get("n_valid", T))
        state_index = (n_valid + torch.arange(CONV_STATE)).to(torch.int32)
    else:
        g = torch.Generator().manual_seed(11)
        hidden = torch.randn(T, HS_WIDTH, generator=g).to(torch.bfloat16)
        emb = (0.3 * torch.randn(T, EMB_DIM, generator=g)).to(torch.bfloat16)
        state = torch.zeros(CONV_STATE, HS_WIDTH, dtype=torch.bfloat16)
        state_index = (T + torch.arange(CONV_STATE)).to(torch.int32)
    return KernelInputs((
        hidden.contiguous(), emb.contiguous(), state.contiguous(), state_index,
        _stored_view(w, "ple.key_proj.weight", (HS_WIDTH, EMB_DIM), (HC, HIDDEN, EMB_DIM)), _stored_view(w, "ple.value_proj.weight", (HIDDEN, EMB_DIM), (HIDDEN, EMB_DIM)),
        _stored_view(w, "ple.norm_key.weight", (HS_WIDTH,), (HC, HIDDEN)), _stored_view(w, "ple.norm_query.weight", (HS_WIDTH,), (HC, HIDDEN)),
        _stored_view(w, "ple.norm_conv.weight", (HS_WIDTH,), (HC, HIDDEN)), _stored_view(w, "ple.conv1d.weight", (HS_WIDTH, 1, CONV_K), (HS_WIDTH, CONV_K)),
    ), reference_extra=extra)


class _EmbShim(torch.nn.Module):
    """Replaces ``Qwen4MoeTextPLELayer.ple_embedding``: forward(input_ids, cache, **kw) returns the given host rows (M:965)."""

    def __init__(self, rows: torch.Tensor):
        super().__init__()
        self.rows = rows

    def forward(self, input_ids, cache, **kwargs):
        return self.rows


def hf_ple_module(config, weights: dict[str, torch.Tensor]):
    """HF ``Qwen4MoeTextPLELayer`` built on the meta device (the real constructor would allocate the n-gram table) with ``weights`` assigned.

    ``weights`` uses the HF layer keys (``key_proj.weight``, ... without the ``ple.`` prefix is also accepted)."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    ple_index = config.ple_layer_ids.index(2)  # layer idx 1 (M:1531)
    with torch.device("meta"):
        m = M.Qwen4MoeTextPLELayer(config, 1, ple_index)
    m.ple_embedding = _EmbShim(torch.empty(0))
    keep = ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d")
    sd = {}
    for k, v in weights.items():
        k = k[len("ple."):] if k.startswith("ple.") else k
        if k.split(".")[0] in keep:
            sd[k] = v
    m.load_state_dict(sd, strict=True, assign=True)
    m.requires_grad_(False)
    return m.eval()


@torch.no_grad()
def reference(shape: Shape, inputs: tuple, config=None):
    """HF reference of one kernel call: (ple_out [T,8192], new_state [9,8192]).

    ple_out comes from one HF ``Qwen4MoeTextPLELayer`` call (cache=None: a zero conv state equals the causal zero left padding), so ``conv_state`` must be zero here;
    continuation across calls is checked in sim_ple_indexer.py against one HF call over the whole sequence. new_state = frames [n_valid, n_valid+9) of cat(0, gvn)
    with gvn captured from the HF ``norm_conv`` module output. ``config``: Qwen4MoeTextConfig (default: loaded from the snapshot named by $T103_SNAPSHOT)."""
    extra = getattr(inputs, "reference_extra", None)
    if extra and "ple_out" in extra:  # golden mode: rows/new_state of one HF PLE call over the whole golden sequence (_golden_ple), valid for a nonzero conv_state too
        return extra["ple_out"], extra["new_state"]
    hidden, emb, state, state_index, key_w, value_w, nk, nq, nc, conv_w = inputs
    if bool(state.abs().max() != 0):
        raise ValueError("reference(): conv_state must be zero (one-shot HF call); use the sequence check in sim_ple_indexer.py for continuation")
    if config is None:
        import os

        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

        config = Qwen4MoeConfig.from_pretrained(os.environ.get("T103_SNAPSHOT", _SNAPSHOT)).text_config
    T = hidden.shape[0]
    w = {
        "key_proj.weight": key_w.reshape(HS_WIDTH, EMB_DIM), "value_proj.weight": value_w, "norm_key.weight": nk.reshape(HS_WIDTH),
        "norm_query.weight": nq.reshape(HS_WIDTH), "norm_conv.weight": nc.reshape(HS_WIDTH), "conv1d.weight": conv_w.reshape(HS_WIDTH, 1, CONV_K),
    }
    m = hf_ple_module(config, w)
    m.ple_embedding = _EmbShim(emb.reshape(1, T, EMB_DIM))
    cap = {}
    hk = m.norm_conv.register_forward_hook(lambda _m, _a, out: cap.__setitem__("gvn", out.detach().clone()))
    out = m(hidden.reshape(1, T, HS_WIDTH), torch.zeros(1, T, dtype=torch.long), None)  # (hidden_states, input_ids, cache); ids unused by the shim
    hk.remove()
    gvn = cap["gvn"].reshape(T, HS_WIDTH)
    n_valid = int(state_index[0])
    full = torch.cat([torch.zeros(CONV_STATE, HS_WIDTH, dtype=gvn.dtype), gvn])
    return out.reshape(T, HS_WIDTH), full[n_valid : n_valid + CONV_STATE]


_P = [256, 1024, 2048]
UNITS: dict[str, UnitSpec] = {
    "U14": UnitSpec(
        unit="U14",
        kind="N",
        shapes=(Shape("decode", {"T": 1, "chips": 1}),) + tuple(Shape(f"P{p}", {"T": p, "chips": 2}) for p in _P),
        build=build,
        make_inputs=make_inputs,
        reference=reference,
        tol_keys=(("p3_op", "ple_block", "rel_l2"), ("p4_layer", "linear_attention_ple", "ple_out.rel_l2")),
        collectives_per_call=1,  # max over shapes; the per-shape values are in collectives_by_shape
        # ple_t_shard (P*): tcl.all_gather(gvn_local, T.o) = 1; ple_broadcast (decode) = 0
        collectives_by_shape={"decode": 0, "P256": 1, "P1024": 1, "P2048": 1},
        weight_layout_notes=(
            "layout_manifest.json marks ple.* 'unverified' (HF layout, replicated on both chips, shard_axis null). Expected views (no copy): key_proj.weight [8192,2048] -> [4,2048,2048] "
            "(rows = stream-major: stream s owns rows s*2048..), value_proj.weight [2048,2048] as stored, norm_key/norm_query/norm_conv.weight [8192] -> [4,2048], conv1d.weight [8192,1,4] -> [8192,4] "
            "(channel-major, tap k=0 oldest). Norm weights are the HF zero-centered gains (kernel applies 1+w). Not on device: ple.ple_embedding.* buffers and ngram shards (host/ngram_host.py reads them). "
            "emb input = ngram_host rows*weight_scale as bf16 [T,2048]; padded chunk tail rows may hold any finite values (outputs for padded rows are discarded)."
        ),
        sources=(
            "HF modeling_qwen4_moe.py:911-990 (PLE layer), :796-908 (n-gram embedding, host side), :1547-1550 (h += ple)",
            "SDK kernels/qwen3_5/optimized/lin_in_w16a16.py:62-90, kernels/common/hidden_layout.py:20-29, kernels/common/rms_norm.py:71-104, kernels/common/linear_attention/conv.py:63-70,124-155",
        ),
    )
}
