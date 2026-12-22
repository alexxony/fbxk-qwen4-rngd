"""Qwen4-35B-A3B-FP8 CPU reference: layer-streaming driver (TASK-103 P2 preparation).

Runs the text path of Qwen4MoeForCausalLM one decoder layer at a time so the whole bf16 model
(about 64 GB of dequantized experts plus a 20 GB n-gram table) never has to be resident.

HF is the independent reference (RULES, KN-002): nothing from the HF model logic is re-implemented here.
Every operation is an HF module or HF function call. This file only builds the layers, feeds the weights
and orders the calls exactly like Qwen4MoeTextModel.forward does.

HF source ($SP = <env>/lib/python3.12/site-packages/transformers, transformers 5.26.0):
  M  = $SP/models/qwen4_moe/modeling_qwen4_moe.py
  ML = $SP/modeling_layers.py, MU = $SP/masking_utils.py, FP = $SP/integrations/finegrained_fp8.py
  CML = $SP/core_model_loading.py, CM = $SP/conversion_mapping.py

HF calls used (function / class: source lines):
  Qwen4MoeTextDecoderLayer(config, idx)         M:1522-1572   layer constructor and forward
  Qwen4MoeTextRotaryEmbedding(config)(x, pos)   M:1040-1101   cos/sin (bf16 cast at M:1090)
  Qwen4MoeTextGatedResidual(config, use_combine=False)  M:1491-1519   final hyper_connection_mixer (M:1592, 1675)
  create_compression_mask(...)                  MU:1643-1697  cumulative valid-token counts for indexed_attention layers
  create_recurrent_attention_mask(...)          MU:1521-1551  padding mask for linear_attention layers (None here)
  slice_logits_to_keep(hidden, k)               modeling_utils.py:5169  logits_to_keep
  MtpLayerHC(cfg, layer_cls, norm_cls, mixer_cls, layer_idx)   ML:331-377   MTP layer
  config.get_mtp_config()                       configuration_utils.py:1602-1646
  Fp8Dequantize()._dequantize_one(q, s, output_dtype=torch.bfloat16)   FP:1110-1188 (method of Fp8Dequantize)
  MergeModulelist(dim=0), Concatenate(dim=...)  CML:187-307   expert merge (conversion mapping CM:2564-2565 -> qwen2_moe CM:1540-1553)
  dot_natural_key                               CML:1498-1516 shard / expert order (sorted at CML:1885)
  FP8Embedding.forward formula                  FP:468-470    rows.to(weight_scale.dtype) * weight_scale

Differences from the full-model forward (Qwen4MoeTextModel.forward, M:1600-1680):
  - cache is None and attention_mask is None (one-shot teacher forcing, no padding).
    ple_input_ids = input_ids (M:1622-1624). The conv_mask eos substitution (M:1654-1658) is skipped because
    create_recurrent_attention_mask returns None without a padding mask.
  - The layers are built one at a time on the meta device and filled with load_state_dict(assign=True).

Callback events: on_layer(idx, name, tensor). Nothing is stored unless a callback is given. The tensor is a
detached view of an HF tensor and the caller must copy it to keep it. idx = layer index, -1 for the embedding
output, num_hidden_layers for the mixer output, MTP_IDX_BASE + k for MTP layer k.
  hc_in            (idx -1)   embed output repeated hc_count times, [B,T,hc*D]
  hc_out           layer boundary stream, [B,T,hc*D]
  block_out        GDN or sparse attention output before hyper-connection inject, [B,T,D]
  mlp_out          sparse MoE block output, [B,T,D]
  router_topk_idx  top-k expert ids [T,k] int64     router_topk_w  routing weights [T,k]
  indexer_idx      QSA indexer KV indices [B,T,budget+group-1] int32 (indexed_attention layers only)
  ple_out          PLE output [B,T,hc*D] (layers with PLE only)
  mixed            hyper_connection_mixer output [B,T,D] (idx num_hidden_layers)
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from transformers.core_model_loading import Concatenate, MergeModulelist, dot_natural_key
from transformers.integrations.finegrained_fp8 import Fp8Dequantize
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.modeling_layers import MtpLayerHC
from transformers.modeling_utils import slice_logits_to_keep
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRMSNorm,
    Qwen4MoeTextRotaryEmbedding,
)

OnLayer = Callable[[int, str, torch.Tensor], None]
MTP_IDX_BASE = 1000


# ----------------------------------------------------------------------------------------------
# Weight sources
# ----------------------------------------------------------------------------------------------
class WeightSource:
    """Supplies HF-layout tensors (already in HF parameter layout and dtype).

    layer_state(idx): keys relative to Qwen4MoeTextDecoderLayer, e.g. 'linear_attn.A_log',
        'mlp.experts.gate_up_proj'. May contain 'ple.ple_embedding.ngram_embedding.weight' only if
        ngram_embedding(idx) returns None.
    top_state(): 'embed_tokens.weight', 'hyper_connection_mixer.*', 'lm_head.weight'.
    mtp_state(k): keys relative to MtpLayerHC ('enorm', 'hnorm', 'e_proj', 'h_proj', 'mtp_block.*',
        'hyper_connection_mixer.*').
    ngram_embedding(idx): optional module that replaces the layer's nn.Embedding n-gram table
        (input ids [...] -> rows [..., head_dim]); None means the table is in layer_state.
    """

    def layer_state(self, idx: int) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def top_state(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def mtp_state(self, idx: int = 0) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def ngram_embedding(self, idx: int) -> nn.Module | None:
        return None

    def close(self) -> None:
        pass


class ModuleWeightSource(WeightSource):
    """Slices the state_dict of an instantiated HF model (P2-0 comparison source). No copies are made."""

    def __init__(self, model: nn.Module, mtp_model: nn.Module | None = None):
        # model: Qwen4MoeForCausalLM (keys 'model.layers.N.*', 'model.embed_tokens.*', 'lm_head.*')
        # mtp_model: transformers.modeling_layers.MtpModel (layers[k] is a MtpLayerHC)
        self._sd = model.state_dict()
        self._mtp = mtp_model

    def _slice(self, sd: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

    def layer_state(self, idx):
        return self._slice(self._sd, f"model.layers.{idx}.")

    def top_state(self):
        out = {"embed_tokens.weight": self._sd["model.embed_tokens.weight"], "lm_head.weight": self._sd["lm_head.weight"]}
        out.update({f"hyper_connection_mixer.{k}": v for k, v in self._slice(self._sd, "model.hyper_connection_mixer.").items()})
        return out

    def mtp_state(self, idx=0):
        if self._mtp is None:
            raise ValueError("ModuleWeightSource was built without mtp_model")
        return dict(self._mtp.layers[idx].state_dict())


class StreamedNGramEmbedding(nn.Module):
    """Row lookup into the FP8 n-gram shards without materializing the table.

    Replaces Qwen4MoeTextNGramEmbedding.ngram_embedding (M:828, called at M:908). Rows are read with
    safe_open(...).get_slice(name)[r:r+1]. The scale math is the FP8Embedding formula
    (FP:468-470): rows.to(weight_scale.dtype) * weight_scale. The conversion and multiplication are element-wise,
    so applying them to the unique rows before the gather gives the same bits as applying them after it.
    Shard order: dot_natural_key (CML:1498-1516) over the 128 shard key names, concatenated along dim 0 (CM:2581-2584),
    so global row g lives in shard g // rows_per_shard at row g % rows_per_shard.
    """

    def __init__(self, shard_files: list[str], shard_names: list[str], embedding_dim: int, scale: torch.Tensor, total_rows_expected: int | None):
        super().__init__()
        self._files = shard_files
        self._names = shard_names
        self._dim = embedding_dim
        self._scale = scale
        self._handles: dict[str, object] = {}
        from safetensors import safe_open

        self._safe_open = safe_open
        shapes = []
        for f, n in zip(shard_files, shard_names):
            shapes.append(tuple(self._handle(f).get_slice(n).get_shape()))
        rows = shapes[0][0]
        if any(s != (rows, embedding_dim) for s in shapes):
            raise ValueError(f"n-gram shards must all be ({rows}, {embedding_dim}); got {sorted(set(shapes))}")
        self.rows_per_shard = rows
        self.total_rows = rows * len(shard_names)
        if total_rows_expected is not None and self.total_rows < total_rows_expected:
            raise ValueError(f"n-gram table has {self.total_rows} rows, config needs {total_rows_expected}")
        # M:905-908 probes ngram_embedding.weight.device; a CPU tensor keeps execution_device = cpu.
        self.weight = torch.empty(0)
        self.rows_read = 0  # real counter: rows fetched from disk

    def _handle(self, path: str):
        h = self._handles.get(path)
        if h is None:
            h = self._safe_open(path, framework="pt", device="cpu")
            self._handles[path] = h
        return h

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        if uniq.numel() and (int(uniq.min()) < 0 or int(uniq.max()) >= self.total_rows):
            raise IndexError(f"n-gram id out of range [0, {self.total_rows}): {int(uniq.min())}..{int(uniq.max())}")
        buf = torch.empty(uniq.numel(), self._dim, dtype=torch.float8_e4m3fn)
        for i, gid in enumerate(uniq.tolist()):
            s, r = divmod(gid, self.rows_per_shard)
            buf[i : i + 1] = self._handle(self._files[s]).get_slice(self._names[s])[r : r + 1]
        self.rows_read += uniq.numel()
        scaled = buf.to(self._scale.dtype) * self._scale  # FP:468-470
        return scaled[inv].reshape(*ids.shape, self._dim)

    def close(self) -> None:
        self._handles.clear()


_LAYER_KEY = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_MTP_KEY = re.compile(r"^mtp\.layers\.(\d+)\.(.+)$")
_EXPERT_KEY = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
_NGRAM_PREFIX = "ple.ple_embedding.ngram_embedding."
_MTP_TOP = {
    "mtp.fc_embedding.weight": "e_proj.weight",  # CM:2623
    "mtp.fc_hidden.weight": "h_proj.weight",  # CM:2624
    "mtp.pre_fc_norm_embedding.weight": "enorm.weight",  # CM:2619
    "mtp.pre_fc_norm_hidden.weight": "hnorm.weight",  # CM:2620
}


class SafetensorsWeightSource(WeightSource):
    """Reads one layer at a time from the HF snapshot (safetensors + model.safetensors.index.json).

    FP8 experts: Fp8Dequantize._dequantize_one(q, weight_scale_inv, output_dtype=torch.bfloat16) per expert (FP:1145-1188),
    experts ordered by dot_natural_key, then HF MergeModulelist(dim=0) and Concatenate(dim=1) with gate before up
    (CM:1540-1553 qwen2_moe mapping, inherited by qwen4_exp_text CM:2564-2579; M:676-677, 698 chunk(2) gate first).
    All other tensors are read as stored (bf16 / int64), cloned so no mmap page stays referenced after the file is closed.
    """

    def __init__(self, snapshot_dir: str, config: Qwen4MoeTextConfig, *, ngram_scale_dtype: torch.dtype | None = None):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.dir = snapshot_dir
        self.config = config
        self.ngram_scale_dtype = ngram_scale_dtype
        with open(os.path.join(snapshot_dir, "model.safetensors.index.json")) as f:
            self._wm: dict[str, str] = json.load(f)["weight_map"]
        self._layers: dict[int, list[tuple[str, str]]] = defaultdict(list)
        self._mtp_layers: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for key in self._wm:
            m = _LAYER_KEY.match(key)
            if m:
                self._layers[int(m.group(1))].append((m.group(2), key))
                continue
            m = _MTP_KEY.match(key)
            if m:
                self._mtp_layers[int(m.group(1))].append((m.group(2), key))
        self._top: dict[str, torch.Tensor] | None = None
        self._ngram: dict[int, StreamedNGramEmbedding] = {}
        self.dequantized_experts = 0  # real counter

    # -- helpers
    def _path(self, key: str) -> str:
        return os.path.join(self.dir, self._wm[key])

    @contextlib.contextmanager
    def _open_files(self, keys):
        with contextlib.ExitStack() as stack:
            handles: dict[str, object] = {}
            for k in keys:
                p = self._path(k)
                if p not in handles:
                    handles[p] = stack.enter_context(self._safe_open(p, framework="pt", device="cpu"))
            yield lambda key: handles[self._path(key)].get_tensor(key).clone()

    def _convert_layer(self, items: list[tuple[str, str]], expected_experts: int) -> dict[str, torch.Tensor]:
        plain = [(r, k) for r, k in items if not _EXPERT_KEY.match(r) and not r.startswith(_NGRAM_PREFIX)]
        exp = defaultdict(dict)  # (proj, kind) -> {expert: key}
        for r, k in items:
            m = _EXPERT_KEY.match(r)
            if m:
                exp[(m.group(2), m.group(3))][int(m.group(1))] = k
        state: dict[str, torch.Tensor] = {}
        with self._open_files([k for _, k in plain] + [k for d in exp.values() for k in d.values()]) as get:
            for r, k in plain:
                state[r] = get(k)
            if exp:
                dq = Fp8Dequantize(None)  # hf_quantizer is unused by _dequantize_one for FP8

                def dequantized(proj: str) -> list[torch.Tensor]:
                    w_keys = exp[(proj, "weight")]
                    s_keys = exp[(proj, "weight_scale_inv")]
                    ordered = sorted(w_keys.items(), key=lambda kv: dot_natural_key(w_keys[kv[0]]))
                    if [e for e, _ in ordered] != list(range(expected_experts)) or set(s_keys) != set(w_keys):
                        raise ValueError(f"{proj}: experts {sorted(w_keys)[:3]}.. do not cover 0..{expected_experts - 1} with scales")
                    out = []
                    for e, wk in ordered:
                        out.append(dq._dequantize_one(get(wk), get(s_keys[e]), output_dtype=torch.bfloat16))
                        self.dequantized_experts += 1
                    return out

                gate, up, down = dequantized("gate_proj"), dequantized("up_proj"), dequantized("down_proj")
                sp_gu = ["mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight"]
                merged = MergeModulelist(dim=0).convert(
                    {sp_gu[0]: gate, sp_gu[1]: up}, source_patterns=sp_gu, target_patterns=["mlp.experts.gate_up_proj"]
                )
                del gate, up
                state["mlp.experts.gate_up_proj"] = Concatenate(dim=1).convert(
                    merged, source_patterns=sp_gu, target_patterns=["mlp.experts.gate_up_proj"]
                )["mlp.experts.gate_up_proj"]
                sp_d = ["mlp.experts.*.down_proj.weight"]
                state["mlp.experts.down_proj"] = MergeModulelist(dim=0).convert(
                    {sp_d[0]: down}, source_patterns=sp_d, target_patterns=["mlp.experts.down_proj"]
                )["mlp.experts.down_proj"]
        return state

    # -- WeightSource
    def layer_state(self, idx):
        return self._convert_layer(self._layers[idx], self.config.num_experts)

    def mtp_state(self, idx=0):
        state = {f"mtp_block.{k}": v for k, v in self._convert_layer(self._mtp_layers[idx], self.config.num_experts).items()}
        top_keys = {k: v for k, v in _MTP_TOP.items() if k in self._wm}
        mixer_keys = [k for k in self._wm if k.startswith("mtp.hyper_connection_mixer.")]
        with self._open_files(list(top_keys) + mixer_keys) as get:
            for k, dst in top_keys.items():
                state[dst] = get(k)
            for k in mixer_keys:
                state["hyper_connection_mixer." + k[len("mtp.hyper_connection_mixer.") :]] = get(k)
        if len(top_keys) != len(_MTP_TOP) or not mixer_keys:
            raise KeyError("MTP top-level tensors missing in the snapshot index")
        return state

    def top_state(self):
        if self._top is None:
            names = {
                "model.language_model.embed_tokens.weight": "embed_tokens.weight",
                "lm_head.weight": "lm_head.weight",
            }
            mixer = [k for k in self._wm if k.startswith("model.language_model.hyper_connection_mixer.")]
            top: dict[str, torch.Tensor] = {}
            with self._open_files(list(names) + mixer) as get:
                for k, dst in names.items():
                    top[dst] = get(k)
                for k in mixer:
                    top["hyper_connection_mixer." + k[len("model.language_model.hyper_connection_mixer.") :]] = get(k)
            self._top = top
        return self._top

    def ngram_embedding(self, idx):
        prefix = f"model.language_model.layers.{idx}.{_NGRAM_PREFIX}"
        shard_keys = [k for k in self._wm if k.startswith(prefix + "shard_") and k.endswith(".weight")]
        if not shard_keys:
            return None
        if idx not in self._ngram:
            shard_keys.sort(key=dot_natural_key)  # CML:1498-1516
            numbers = [int(re.search(r"shard_(\d+)\.weight$", k).group(1)) for k in shard_keys]
            if numbers != list(range(len(numbers))) or len(numbers) != self.config.split_ngram_parts:
                raise ValueError(f"n-gram shards {numbers[:3]}.. ({len(numbers)}) != split_ngram_parts={self.config.split_ngram_parts}")
            scale_key = prefix + "weight_scale"
            with self._open_files([scale_key]) as get:
                scale = get(scale_key)
            if self.ngram_scale_dtype is not None:
                scale = scale.to(self.ngram_scale_dtype)
            dim = self.config.ple_embed_dim // ((self.config.ngram_size - 1) * self.config.heads_per_ngram)
            self._ngram[idx] = StreamedNGramEmbedding(
                [self._path(k) for k in shard_keys], shard_keys, dim, scale, total_rows_expected=None
            )
        return self._ngram[idx]

    def close(self):
        for m in self._ngram.values():
            m.close()
        self._ngram.clear()


def load_text_config(snapshot_dir: str) -> Qwen4MoeTextConfig:
    """text_config of the real snapshot (P0H section 4: Qwen4MoeConfig.from_pretrained works on the server)."""
    return Qwen4MoeConfig.from_pretrained(snapshot_dir).text_config


# ----------------------------------------------------------------------------------------------
# Hooks
# ----------------------------------------------------------------------------------------------
def capture_layer_outputs(layer: nn.Module, idx: int, emit: OnLayer) -> list:
    """Registers forward hooks that report a Qwen4MoeTextDecoderLayer's intermediate outputs. Returns the handles."""
    handles = []

    def tensor_of(out):
        return (out[0] if isinstance(out, tuple) else out).detach()

    def block_hook(_m, _a, out):
        emit(idx, "block_out", tensor_of(out))

    def mlp_hook(_m, _a, out):
        emit(idx, "mlp_out", tensor_of(out))

    def router_hook(_m, _a, out):
        # Qwen4MoeTextTopKRouter.forward returns (router_logits, router_scores, router_indices) (M:725)
        emit(idx, "router_topk_idx", out[2].detach())
        emit(idx, "router_topk_w", out[1].detach())

    def indexer_hook(_m, _a, out):
        emit(idx, "indexer_idx", out.detach())

    def ple_hook(_m, _a, out):
        emit(idx, "ple_out", out.detach())

    def layer_hook(_m, _a, out):
        emit(idx, "hc_out", out.detach())

    block = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    handles.append(block.register_forward_hook(block_hook))
    handles.append(layer.mlp.register_forward_hook(mlp_hook))
    handles.append(layer.mlp.gate.register_forward_hook(router_hook))
    if layer.layer_type != "linear_attention":
        handles.append(layer.self_attn.indexer.register_forward_hook(indexer_hook))
    if layer.ple is not None:
        handles.append(layer.ple.register_forward_hook(ple_hook))
    handles.append(layer.register_forward_hook(layer_hook))
    return handles


# ----------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------
@dataclass
class StreamOutput:
    logits: torch.Tensor  # [B, kept T, vocab]
    hc_last: torch.Tensor  # last decoder layer output, [B,T,hc*D] (MTP previous_hidden_state)
    mixed: torch.Tensor  # hyper_connection_mixer output, [B,T,D]


@dataclass
class MtpStreamOutput:
    mixed: torch.Tensor  # MtpLayerHC output (its own mixer), [B,T,D]
    logits: torch.Tensor  # shared lm_head on the kept positions


def _meta_module(make: Callable[[], nn.Module], state: dict[str, torch.Tensor], expected_dtype: torch.dtype | None, what: str) -> nn.Module:
    if expected_dtype is not None:
        for k, v in state.items():
            if v.is_floating_point() and v.dtype != expected_dtype:
                raise ValueError(f"{what}: tensor {k} is {v.dtype}, expected {expected_dtype}")
    with torch.device("meta"):
        module = make()
    module.load_state_dict(state, strict=True, assign=True)
    module.requires_grad_(False)
    return module.eval()


class Qwen4StreamDriver:
    """One-shot teacher-forcing forward of the Qwen4 text model, one decoder layer in memory at a time."""

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        source: WeightSource,
        *,
        dtype: torch.dtype | None = torch.bfloat16,
        on_layer: OnLayer | None = None,
        attn_implementation: str = "eager",
        experts_implementation: str = "eager",
    ):
        self.config = copy.deepcopy(config)
        # An instantiated HF model runs this too (PreTrainedModel.__init__, modeling_utils.py:1258-1268).
        # Standalone layers have None here (P0H section 4), so the implementation is fixed explicitly.
        self.config._attn_implementation = attn_implementation
        self.config._experts_implementation = experts_implementation
        self.source = source
        self.dtype = dtype
        self.on_layer = on_layer
        self.rotary = Qwen4MoeTextRotaryEmbedding(config=self.config)  # M:1591
        self._embed: nn.Embedding | None = None
        self._mixer: nn.Module | None = None
        self._lm_head: nn.Linear | None = None
        self.layers_run = 0  # real counter: decoder layer forwards executed

    # -- top-level modules (kept resident)
    def _top(self):
        if self._embed is None:
            c = self.config
            st = self.source.top_state()
            self._embed = _meta_module(
                lambda: nn.Embedding(c.vocab_size, c.hidden_size, c.pad_token_id),  # M:1587
                {"weight": st["embed_tokens.weight"]}, self.dtype, "embed_tokens",
            )
            self._mixer = _meta_module(
                lambda: Qwen4MoeTextGatedResidual(c, use_combine=False),  # M:1592
                {k[len("hyper_connection_mixer.") :]: v for k, v in st.items() if k.startswith("hyper_connection_mixer.")},
                self.dtype, "hyper_connection_mixer",
            )
            self._lm_head = _meta_module(
                lambda: nn.Linear(c.hidden_size, c.vocab_size, bias=False),  # M:2494
                {"weight": st["lm_head.weight"]}, self.dtype, "lm_head",
            )
        return self._embed, self._mixer, self._lm_head

    def _emit(self, idx: int, name: str, t: torch.Tensor) -> None:
        if self.on_layer is not None:
            self.on_layer(idx, name, t)

    def _build_layer(self, idx: int) -> nn.Module:
        c = self.config
        ngram = self.source.ngram_embedding(idx)

        def make():
            layer = Qwen4MoeTextDecoderLayer(c, idx)  # M:1523
            if ngram is not None:
                if layer.ple is None:
                    raise ValueError(f"layer {idx} has no PLE but the source supplied an n-gram module")
                layer.ple.ple_embedding.ngram_embedding = ngram
            return layer

        return _meta_module(make, self.source.layer_state(idx), self.dtype, f"layer {idx}")

    def _positions_and_masks(self, config, inputs_embeds):
        B, T = inputs_embeds.shape[:2]
        # M:1629-1639 (no cache): arange -> [4,B,T] -> drop the text row -> [3,B,T]
        position_ids = torch.arange(T, device=inputs_embeds.device).view(1, 1, -1).expand(4, B, -1)[1:]
        mask_kwargs = {"config": config, "inputs_embeds": inputs_embeds, "attention_mask": None, "cache": None}
        indexed = create_compression_mask(**mask_kwargs)  # M:1650
        conv = create_recurrent_attention_mask(**mask_kwargs)  # M:1651
        if conv is not None:
            raise AssertionError("create_recurrent_attention_mask returned a mask without an attention_mask")
        return position_ids, indexed, conv

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, *, logits_to_keep: int | torch.Tensor = 0) -> StreamOutput:
        embed, mixer, lm_head = self._top()
        c = self.config
        inputs_embeds = embed(input_ids)  # M:1620
        ple_input_ids = input_ids  # M:1622-1624
        position_ids, indexed_mask, conv_mask = self._positions_and_masks(c, inputs_embeds)
        position_embeddings = self.rotary(inputs_embeds, position_ids)  # M:1661
        h = inputs_embeds.repeat(1, 1, c.hc_count)  # M:1662
        self._emit(-1, "hc_in", h)
        for idx in range(c.num_hidden_layers):  # M:1664-1673
            layer = self._build_layer(idx)
            handles = capture_layer_outputs(layer, idx, self._emit) if self.on_layer is not None else []
            try:
                h = layer(
                    h,
                    position_embeddings=position_embeddings,
                    attention_mask=indexed_mask,
                    conv_mask=conv_mask,
                    cache=None,
                    ple_input_ids=ple_input_ids,
                )
            finally:
                for hd in handles:
                    hd.remove()
            self.layers_run += 1
            del layer
        mixed = mixer(h)  # M:1675
        self._emit(c.num_hidden_layers, "mixed", mixed)
        logits = lm_head(slice_logits_to_keep(mixed, logits_to_keep))  # M:2549-2550
        return StreamOutput(logits=logits, hc_last=h, mixed=mixed)

    @torch.no_grad()
    def mtp_forward(
        self,
        input_ids: torch.Tensor,
        previous_hidden_state: torch.Tensor,
        *,
        position_offset: int = 1,
        layer_idx: int = 0,
        logits_to_keep: int | torch.Tensor = 1,
    ) -> MtpStreamOutput:
        """One MTP layer, one shot, no cache. Mirrors MtpModel.forward_layer (ML:638-692) without MtpCache.

        input_ids: tokens of the positions the MTP layer embeds (main tokens shifted by one: ids[:, 1:]).
        previous_hidden_state: StreamOutput.hc_last at the matching positions (hc_last[:, :-1]), pre-mixer 4 streams.
        position_offset: RoPE positions are 0..T-1 plus this offset (MtpCache.get_query_offset adds layer_idx+1, CU:2678-2682).
        """
        embed, _mixer, lm_head = self._top()
        mtp_config = self.config.get_mtp_config()
        mtp = _meta_module(
            lambda: MtpLayerHC(mtp_config, Qwen4MoeTextDecoderLayer, Qwen4MoeTextRMSNorm, Qwen4MoeTextGatedResidual, layer_idx=layer_idx),
            self.source.mtp_state(layer_idx), self.dtype, f"mtp layer {layer_idx}",
        )
        inputs_embeds = embed(input_ids)  # ML:657
        T = inputs_embeds.shape[1]
        text_position_ids = (torch.arange(T) + position_offset).view(1, -1).expand(inputs_embeds.shape[0], -1)
        # indexed_attention mask from the MTP config (ML:536-546, no cache so the counts are 0..T)
        indexed_mask = create_compression_mask(
            config=mtp_config, inputs_embeds=inputs_embeds, attention_mask=None, cache=None, position_ids=text_position_ids, layer_idx=layer_idx
        )
        position_embeddings = self.rotary(inputs_embeds, text_position_ids[None])  # ML:679
        handles = capture_layer_outputs(mtp.mtp_block, MTP_IDX_BASE + layer_idx, self._emit) if self.on_layer is not None else []
        try:
            mixed = mtp(
                inputs_embeds,
                previous_hidden_state,
                position_embeddings=position_embeddings,
                attention_mask=indexed_mask,
                position_ids=text_position_ids,
                cache=None,
            )
        finally:
            for hd in handles:
                hd.remove()
        self._emit(MTP_IDX_BASE + layer_idx, "mixed", mixed)
        logits = lm_head(slice_logits_to_keep(mixed, logits_to_keep))
        return MtpStreamOutput(mixed=mixed, logits=logits)
