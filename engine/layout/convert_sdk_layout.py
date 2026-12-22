# Run (server, submitted by the conductor as a job, see handoff/serving/task103/run_p2_L.sh):
#   /root/ksh/tools/job run -n t103_p2_L --npu none --rss-cap 24G --task TASK-103 --timeout 90m -- bash /root/ksh/handoff/serving/task103/run_p2_L.sh
"""TASK-103 P2-L: HF Qwen4-35B-A3B-FP8 snapshot -> furiosa-kernels 2026.6.0b0 two-chip weight layout
(design P1_DESIGN_DRAFT.md v2.1 sections 2.3, 7.3 P2-L row; decision DEC-080).

Reads the snapshot one unit at a time (units: `shared`, `L00`..`L39`, `MTP0`) and writes, for every unit and chip c in {0, 1},
  <out>/<unit>_chip<c>.safetensors        (shared -> shared_chip<c>.safetensors)
plus one manifest part <out>/manifest_parts/<unit>.json per finished unit and the merged <out>/layout_manifest.json.
No file is ever overwritten: data files are written to `<name>.tmp` and renamed (the rename fails when the target exists), a
part file is written after both chip files exist. `--resume` skips units whose two chip files and part file all exist.
A unit with only some of its files present is an error (nothing is deleted or overwritten by this script).
layout_manifest.json is the only derived file that is rebuilt (atomically replaced) from the parts at the end of every run.

Chip-piece convention
  The SDK global array of a chip-sharded tensor has an explicit chip axis (`FGroup.o`, `QKVZ.o`, `Hv.o`, `Dv.o`, `Dq.o`, `F.o`,
  `V.o`, `FusedQKV.o`) of size 2: chip k owns the contiguous chunk k of the split axis (furiosa/kernels/common/entrypoints/topology.py:43-48
  `chip_split`: chip k owns [k*stride, (k+1)*stride)). The chip file holds narrow(shard_axis, k, 1) of that global array, so the
  shard axis stays in the stored shape with size 1 and `torch.cat([chip0, chip1], dim=shard_axis)` is the SDK global array.
  Replicated tensors (SDK `.broadcast()` or no SDK kernel yet) are stored whole in both chip files.

Tensor classes, axes and evidence (SDK = $SP/furiosa/kernels/, file:line of the installed furiosa-kernels 2026.6.0b0)
  routed expert FP8 payload   up/gate f8[E, FGroup.o, FGroup.i, GroupSizeF, DGroup, GroupSizeD] shard FGroup.o,
                              down      f8[E, DGroup, GroupSizeD, FGroup.o, FGroup.i, GroupSizeF] shard FGroup.o
                              (qwen3_5_moe/activation_stationary_moe.py:28,30,32; blockwise_moe.py:30,32,34;
                               common/moe/block_quantized_fp8/blockwise.py:29,31,33; activation_stationary.py:21,23,25).
                              HF [E, F=512, D=2048] / [E, D, F] map to these axes by a pure reshape
                              (F -> FGroup.o,FGroup.i,GroupSizeF ; D -> DGroup,GroupSizeD), FGroup = F/128 = 4 split over 2 chips
                              (qwen3_5_moe/entrypoints/qwen3_5_moe_w8fa8fdkv16.py:114-117 `_chip_split`, :160 FGroup).
  routed expert scales        up/gate bf16[E, FGroup.o, FGroup.i, DGroup], down bf16[E, DGroup, FGroup.o, FGroup.i] (same lines, :29,31,33).
                              Checkpoint weight_scale_inv F32 [F/128, D/128] / [D/128, F/128] is multiplied into the product in both
                              HF (transformers/integrations/finegrained_fp8.py:1186-1188) and the SDK (common/contract.py:228-229),
                              so it is copied without inversion. F32 -> bf16 is checked exact (scale.to(bf16).float() == scale), else abort.
  router / shared gate        bf16[E, D] / bf16[One, D] broadcast (activation_stationary_moe.py:27,34; blockwise_moe.py:29,36).
  shared expert (BF16)        gate/up bf16[F.o, F.i, D] shard F.o, down bf16[D, F.o, F.i] shard F.o (qwen3_5/optimized/mlp_w16a16.py:20-22,
                              common/mlp.py:88-90). The SDK MoE kernels carry the shared expert in FP8 (activation_stationary_moe.py:35-40);
                              the BF16 U13a consumer is new code, so this is an SDK analog (basis_kind sdk_analog).
  GDN in_proj_qkv + in_proj_z qkvz bf16[QKVZ.o, QKVZ.i, D] shard QKVZ.o, per chip rows [q_c | k_c | v_c | z_c]
                              (qwen3_5/optimized/lin_in_w16a16.py:18,43-44; leaf.py:702-721 QKVZ = chip_split(Dconv + Hv*Dhv);
                               common/linear_attention/conv.py:187-205 per-chip channels are [q (Hk_i*Dhk) | k | v (Hv_i*Dhv)])
  GDN in_proj_b / in_proj_a   ba bf16[Two, Hv.o, Hv.i, D] shard Hv.o, Two = (b, a) (lin_in_w16a16.py:19,50-51)
  GDN A_log / dt_bias         bf16[Hv.o, Hv.i] shard Hv.o (lin_in_w16a16.py:20-21)
  GDN conv1d.weight           bf16[Dconv, W] replicated, rows chip-major (per chip q_c|k_c|v_c) so that reshape to [Ho, Dc, W] holds
                              (qwen3_5/optimized/gdn_prefill.py:71-72,97-101,123-125; common/linear_attention/conv.py:191-192)
  GDN norm.weight             bf16[Dhv] replicated (lin_out_w16a16.py:19)
  GDN out_proj                bf16[D, Dv.o, Dv.i] shard Dv.o (lin_out_w16a16.py:20,30; leaf.py:674-680)
  attn q/k/v_proj             qkv bf16[FusedQKV.o, FusedQKV.i, D] shard FusedQKV.o, per chip rows [q_gate (Hq_i*Dh*2, per head q|gate) | k (Hkv_i*Dh) | v]
                              (qwen3_5/optimized/full_in_w16a16.py:19,57-59,62-65; leaf.py:775,783,793-795; helpers.py:15-23)
  attn q_norm/k_norm          bf16[Dh] replicated (full_in_w16a16.py:20-21)
  attn o_proj                 bf16[D, Dq.o, Dq.i] shard Dq.o (full_out_w16a16.py:18; leaf.py:569-573)
  lm_head                     bf16[V.o, V.i, D] shard V.o, V = 248320 (qwen3_5/optimized/lm_head.py:36; leaf.py:601-604)
  no SDK kernel (new kernels)  hyper-connection, indexer, PLE, final/MTP mixer, MTP input projections: kept as stored, replicated, manifest
                              `unverified: true` (axis order is fixed when the consuming kernel is written).
  embed_tokens                replicated as stored (design section 2.1; the SDK embedding table is D-split,
                              qwen3_5/optimized/first_lin_in_with_vision_w16a16.py:18); manifest `unverified: true`.
Excluded: model.visual.*, n-gram shards (host pread, design section 6.2; PLE weight_scale and the int64 PLE buffers stay in L01).
Every other snapshot key of a unit must be consumed; leftovers abort the unit.

Memory: one unit at a time (about 2 GiB for a MoE layer, about 4 GiB for `shared`).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from collections import defaultdict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SNAPSHOT_DEFAULT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
OUT_DEFAULT = "/root/.cache/huggingface/ksh/t103/sdk_layout"
NUM_CHIPS = 2
FORMAT_VERSION = 1
SDK_NAME = "furiosa-kernels 2026.6.0b0"
SDK_ROOT_NOTE = "$SP/furiosa/ with SP=/root/ksh/env/conda_torch2606b0/lib/python3.12/site-packages"

ITEMSIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8}

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_MTP_LAYER_RE = re.compile(r"^mtp\.layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
_NGRAM_SHARD_RE = re.compile(r"^ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")
_MIXER_PREFIX = "model.language_model.hyper_connection_mixer."
_SPLIT_RELS = {
    "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight",
    "linear_attn.in_proj_a.weight", "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
    "lm_head.weight",
}

# ---------------------------------------------------------------------------------------------
# Evidence table: tensor class -> SDK axes, SDK file:line (relative to $SP/furiosa/kernels/), basis
# basis_kind: sdk_binding = exact binding of an SDK kernel the design reuses (S/V units);
#             sdk_analog  = binding of a sibling SDK kernel, consumer unit is new code;
#             none_hf_layout = no SDK kernel exists, tensor kept as stored.
# ---------------------------------------------------------------------------------------------
_CONV_ES = "qwen3_5_moe/entrypoints/qwen3_5_moe_w8fa8fdkv16.py"
_AS = "qwen3_5_moe/activation_stationary_moe.py"
_BWM = "qwen3_5_moe/blockwise_moe.py"
_BWC = "common/moe/block_quantized_fp8/blockwise.py"
_ASC = "common/moe/block_quantized_fp8/activation_stationary.py"
_TOPO = "common/entrypoints/topology.py:43-48"
_LEAF = "qwen3_5/entrypoints/qwen3_5_w16a16/leaf.py"
_MOE_REFS_COMMON = [f"{_CONV_ES}:114-117", f"{_CONV_ES}:160", _TOPO]

CLASS_META: dict[str, dict] = {
    "expert_up_weight": dict(axes="E,FGroup.o,FGroup.i,GroupSizeF,DGroup,GroupSizeD", basis="sdk_binding",
                             refs=[f"{_AS}:28", f"{_BWM}:30", f"{_BWC}:29", f"{_ASC}:21"] + _MOE_REFS_COMMON),
    "expert_up_scale": dict(axes="E,FGroup.o,FGroup.i,DGroup", basis="sdk_binding",
                            refs=[f"{_AS}:29", f"{_BWM}:31", f"{_BWC}:30", f"{_ASC}:22", "common/contract.py:228-229"] + _MOE_REFS_COMMON),
    "expert_gate_weight": dict(axes="E,FGroup.o,FGroup.i,GroupSizeF,DGroup,GroupSizeD", basis="sdk_binding",
                               refs=[f"{_AS}:30", f"{_BWM}:32", f"{_BWC}:31", f"{_ASC}:23"] + _MOE_REFS_COMMON),
    "expert_gate_scale": dict(axes="E,FGroup.o,FGroup.i,DGroup", basis="sdk_binding",
                              refs=[f"{_AS}:31", f"{_BWM}:33", f"{_BWC}:32", f"{_ASC}:24", "common/contract.py:228-229"] + _MOE_REFS_COMMON),
    "expert_down_weight": dict(axes="E,DGroup,GroupSizeD,FGroup.o,FGroup.i,GroupSizeF", basis="sdk_binding",
                               refs=[f"{_AS}:32", f"{_BWM}:34", f"{_BWC}:33", f"{_ASC}:25"] + _MOE_REFS_COMMON),
    "expert_down_scale": dict(axes="E,DGroup,FGroup.o,FGroup.i", basis="sdk_binding",
                              refs=[f"{_AS}:33", f"{_BWM}:35", f"{_BWC}:34", f"{_ASC}:26", "common/contract.py:228-229"] + _MOE_REFS_COMMON),
    "router_weight": dict(axes="E,D", basis="sdk_binding", refs=[f"{_AS}:27", f"{_BWM}:29"]),
    "shared_expert_gate_weight": dict(axes="One,D", basis="sdk_binding", refs=[f"{_AS}:34", f"{_BWM}:36"]),
    "shared_expert_gate_proj_weight": dict(axes="F.o,F.i,D", basis="sdk_analog",
                                           refs=["qwen3_5/optimized/mlp_w16a16.py:20", "common/mlp.py:88-90", f"{_AS}:37", _TOPO]),
    "shared_expert_up_weight": dict(axes="F.o,F.i,D", basis="sdk_analog",
                                    refs=["qwen3_5/optimized/mlp_w16a16.py:21", "common/mlp.py:88-90", f"{_AS}:35", _TOPO]),
    "shared_expert_down_weight": dict(axes="D,F.o,F.i", basis="sdk_analog",
                                      refs=["qwen3_5/optimized/mlp_w16a16.py:22", "common/mlp.py:88-90", f"{_AS}:39", _TOPO]),
    "lin_in_qkvz_weight": dict(axes="QKVZ.o,QKVZ.i,D", basis="sdk_binding",
                               refs=["qwen3_5/optimized/lin_in_w16a16.py:18", "qwen3_5/optimized/lin_in_w16a16.py:43-44",
                                     f"{_LEAF}:702-721", "common/linear_attention/conv.py:187-205", _TOPO]),
    "lin_in_ba_weight": dict(axes="Two,Hv.o,Hv.i,D", basis="sdk_binding",
                             refs=["qwen3_5/optimized/lin_in_w16a16.py:19", "qwen3_5/optimized/lin_in_w16a16.py:50-51", f"{_LEAF}:702-721", _TOPO]),
    "lin_in_a_log": dict(axes="Hv.o,Hv.i", basis="sdk_binding", refs=["qwen3_5/optimized/lin_in_w16a16.py:20", f"{_LEAF}:720", _TOPO]),
    "lin_in_dt_bias": dict(axes="Hv.o,Hv.i", basis="sdk_binding", refs=["qwen3_5/optimized/lin_in_w16a16.py:21", f"{_LEAF}:720", _TOPO]),
    "gdn_conv_weight": dict(axes="Dconv(chip-major: Ho then [q_i|k_i|v_i]),W", basis="sdk_binding",
                            refs=["qwen3_5/optimized/gdn_prefill.py:71-72", "qwen3_5/optimized/gdn_prefill.py:97-101",
                                  "qwen3_5/optimized/gdn_prefill.py:123-125", "common/linear_attention/conv.py:191-192",
                                  "common/linear_attention/conv.py:199-205"]),
    "lin_out_norm_weight": dict(axes="Dhv", basis="sdk_binding", refs=["qwen3_5/optimized/lin_out_w16a16.py:19"]),
    "lin_out_o_proj_weight": dict(axes="D,Dv.o,Dv.i", basis="sdk_binding",
                                  refs=["qwen3_5/optimized/lin_out_w16a16.py:20", "qwen3_5/optimized/lin_out_w16a16.py:30", f"{_LEAF}:674-680", _TOPO]),
    "full_in_qkv_weight": dict(axes="FusedQKV.o,FusedQKV.i,D", basis="sdk_binding",
                               refs=["qwen3_5/optimized/full_in_w16a16.py:19", "qwen3_5/optimized/full_in_w16a16.py:57-59",
                                     "qwen3_5/optimized/full_in_w16a16.py:62-65", f"{_LEAF}:775", f"{_LEAF}:783", f"{_LEAF}:793-795",
                                     "qwen3_5/entrypoints/helpers.py:15-23", _TOPO]),
    "full_in_q_norm_weight": dict(axes="Dh", basis="sdk_binding", refs=["qwen3_5/optimized/full_in_w16a16.py:20"]),
    "full_in_k_norm_weight": dict(axes="Dh", basis="sdk_binding", refs=["qwen3_5/optimized/full_in_w16a16.py:21"]),
    "full_out_o_proj_weight": dict(axes="D,Dq.o,Dq.i", basis="sdk_binding",
                                   refs=["qwen3_5/optimized/full_out_w16a16.py:18", f"{_LEAF}:569-573", _TOPO]),
    "lm_head_weight": dict(axes="V.o,V.i,D", basis="sdk_binding", refs=["qwen3_5/optimized/lm_head.py:36", f"{_LEAF}:601-604", _TOPO]),
}
_NONE_REASONS = {
    "hc_param": "hyper-connection has no SDK kernel (P0_SDK_CAPS.md section 5 row hyper-connection, section 6); consumer units U2/U3 are new; kept as stored, axis order to be fixed when they are written",
    "indexer_param": "sparse indexer has no SDK kernel (P0_SDK_CAPS.md section 3.6); consumer units U9/U10 are new; kept as stored",
    "ple_param": "PLE / n-gram path has no SDK kernel (P0_SDK_CAPS.md section 5, section 6); consumer unit U14 is new; kept as stored (int64 buffers and weight_scale are host-side)",
    "mixer_param": "final hyper_connection_mixer has no SDK kernel (P0_SDK_CAPS.md section 5); consumer U15 is new; kept as stored",
    "mtp_param": "MTP input projection / norm / mixer differ from the SDK mtp_input_proj (hnorm over 8192 in 2048 groups, per-stream h_proj; P0_HF_READ.md (e)); consumer U17 is new; kept as stored",
    "embed": "design section 2.1 replicates embed_tokens on both chips; the SDK embedding kernel uses a D-split table bf16[V, Demb.o, Demb.i] (qwen3_5/optimized/first_lin_in_with_vision_w16a16.py:18) instead; U1 is not fixed, so this layout needs a decision",
}
for _c in _NONE_REASONS:
    CLASS_META[_c] = dict(axes="as stored (HF layout)", basis="none_hf_layout", refs=[], unverified_reason=_NONE_REASONS[_c])


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dtn(t: torch.Tensor) -> str:
    return str(t.dtype).replace("torch.", "")


def sha256_tensor(t: torch.Tensor) -> str:
    flat = t.detach().contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy()).hexdigest()


def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def human(n: float) -> str:
    return f"{n / 2**30:.2f} GiB"


class Snapshot:
    """HF snapshot index: unit -> {relative key: full key}, with safetensors header shapes."""

    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as f:
            self.wm: dict[str, str] = json.load(f)["weight_map"]
        self._hdr: dict[str, dict] = {}
        self.units: dict[str, dict[str, str]] = defaultdict(dict)
        for full in self.wm:
            if full.startswith("model.visual."):
                continue
            m = _LAYER_RE.match(full)
            if m:
                self.units[f"L{int(m.group(1)):02d}"][m.group(2)] = full
                continue
            m = _MTP_LAYER_RE.match(full)
            if m:
                if int(m.group(1)) != 0:
                    raise ValueError(f"only MTP layer 0 is supported, found {full}")
                self.units["MTP0"][m.group(2)] = full
                continue
            if full.startswith("mtp."):
                self.units["MTP0"]["mtp_top." + full[len("mtp."):]] = full
                continue
            if full == "model.language_model.embed_tokens.weight":
                self.units["shared"]["embed_tokens.weight"] = full
            elif full == "lm_head.weight":
                self.units["shared"]["lm_head.weight"] = full
            elif full.startswith(_MIXER_PREFIX):
                self.units["shared"]["hyper_connection_mixer." + full[len(_MIXER_PREFIX):]] = full
            else:
                raise ValueError(f"snapshot key not covered by any unit: {full}")
        n_layers = sum(1 for u in self.units if u.startswith("L"))
        if sorted(u for u in self.units if u.startswith("L")) != [f"L{i:02d}" for i in range(n_layers)]:
            raise ValueError("decoder layer indices are not contiguous")

    def unit_names(self) -> list[str]:
        layers = sorted(u for u in self.units if u.startswith("L"))
        return ["shared"] + layers + (["MTP0"] if "MTP0" in self.units else [])

    def info(self, full: str) -> tuple[str, tuple[int, ...]]:
        fn = self.wm[full]
        if fn not in self._hdr:
            self._hdr[fn] = read_header(os.path.join(self.root, fn))
        e = self._hdr[fn][full]
        return e["dtype"], tuple(e["shape"])

    @contextlib.contextmanager
    def open(self, fulls):
        """Yields get(full) -> tensor read from the file (caller may keep it; files are closed on exit)."""
        with contextlib.ExitStack() as stack:
            handles: dict[str, object] = {}
            for k in fulls:
                p = os.path.join(self.root, self.wm[k])
                if p not in handles:
                    handles[p] = stack.enter_context(safe_open(p, framework="pt", device="cpu"))

            def get(full: str) -> torch.Tensor:
                return handles[os.path.join(self.root, self.wm[full])].get_tensor(full)

            yield get


def classify(rel: str) -> str:
    if _NGRAM_SHARD_RE.match(rel):
        return "skip"
    m = _EXPERT_RE.match(rel)
    if m:
        return "expert_scale" if m.group(3) == "weight_scale_inv" else "expert_w"
    return "split" if rel in _SPLIT_RELS else "replicated"


def estimate_bytes(snap: Snapshot, unit: str) -> int:
    """Total bytes of both chip files (without safetensors headers)."""
    tot = 0
    for rel, full in snap.units[unit].items():
        kind = classify(rel)
        if kind == "skip":
            continue
        dt, shp = snap.info(full)
        n = math.prod(shp)
        nb = n * ITEMSIZE[dt]
        if kind == "expert_scale":
            tot += n * 2  # F32 -> bf16, split over the chips
        elif kind in ("expert_w", "split"):
            tot += nb
        else:
            tot += nb * NUM_CHIPS
    return tot


# ---------------------------------------------------------------------------------------------
# Emitter: collects the per-chip tensors and the manifest entries of one unit
# ---------------------------------------------------------------------------------------------
class Emitter:
    def __init__(self, unit: str):
        self.unit = unit
        self.chips: list[dict[str, torch.Tensor]] = [{} for _ in range(NUM_CHIPS)]
        self.entries: list[dict] = []
        self.axes: dict[str, int] = {}
        self.excluded: list[dict] = []
        self.scale_cast: list[dict] = []

    def _entry(self, chip: int, out_key: str, t: torch.Tensor, cls: str, global_shape, shard_axis, src, recipe: str, sha: str) -> dict:
        meta = CLASS_META[cls]
        e = {
            "unit": self.unit, "chip": chip, "file": file_name(self.unit, chip), "out_key": out_key, "class": cls,
            "dtype": dtn(t), "shape": list(t.shape), "global_shape": list(global_shape), "shard_axis": shard_axis,
            "sdk_axes": meta["axes"], "src_keys": src["keys"], "src_shapes": src["shapes"], "src_dtype": src["dtype"],
            "recipe": recipe, "sdk_refs": meta["refs"], "basis_kind": meta["basis"],
            "unverified": meta["basis"] == "none_hf_layout", "nbytes": t.numel() * t.element_size(), "sha256": sha,
        }
        if e["unverified"]:
            e["unverified_reason"] = meta["unverified_reason"]
        return e

    def replicated(self, out_key: str, t: torch.Tensor, cls: str, src: dict, recipe: str = "copied as stored, replicated on both chips") -> None:
        t = t.contiguous()
        sha = sha256_tensor(t)
        for c in range(NUM_CHIPS):
            if out_key in self.chips[c]:
                raise ValueError(f"duplicate output key {out_key}")
            self.chips[c][out_key] = t
            self.entries.append(self._entry(c, out_key, t, cls, t.shape, None, src, recipe, sha))

    def sharded(self, out_key: str, global_view: torch.Tensor, shard_axis: int, cls: str, src: dict, recipe: str) -> None:
        if global_view.shape[shard_axis] != NUM_CHIPS:
            raise ValueError(f"{out_key}: shard axis {shard_axis} has extent {global_view.shape[shard_axis]}, expected {NUM_CHIPS}")
        for c in range(NUM_CHIPS):
            piece = global_view.narrow(shard_axis, c, 1).clone(memory_format=torch.contiguous_format)
            if out_key in self.chips[c]:
                raise ValueError(f"duplicate output key {out_key}")
            self.chips[c][out_key] = piece
            self.entries.append(self._entry(c, out_key, piece, cls, global_view.shape, shard_axis, src, recipe, sha256_tensor(piece)))


def file_name(unit: str, chip: int) -> str:
    return f"{unit}_chip{chip}.safetensors"


class UnitCtx:
    def __init__(self, snap: Snapshot, unit: str, get):
        self.snap, self.unit, self._get = snap, unit, get
        self.rel2full = snap.units[unit]
        self.remaining = set(self.rel2full)

    def src(self, *rels: str) -> dict:
        infos = [self.snap.info(self.rel2full[r]) for r in rels]
        return {"keys": [self.rel2full[r] for r in rels], "shapes": [list(i[1]) for i in infos], "dtype": infos[0][0]}

    def take(self, rel: str, raw: bool = False) -> torch.Tensor:
        """Reads a source tensor. Unless raw, the result is a private copy (no reference to the mmap of the snapshot file)."""
        if rel not in self.remaining:
            raise KeyError(f"{self.unit}: source tensor {rel} missing or already consumed")
        self.remaining.discard(rel)
        t = self._get(self.rel2full[rel])
        return t if raw else t.clone()

    def peek_shape(self, rel: str) -> tuple[int, ...]:
        return self.snap.info(self.rel2full[rel])[1]


# ---------------------------------------------------------------------------------------------
# conversion of tensor groups
# ---------------------------------------------------------------------------------------------
def convert_experts(u: UnitCtx, em: Emitter) -> None:
    items: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    for rel in list(u.remaining):
        m = _EXPERT_RE.match(rel)
        if m:
            items[(m.group(2), m.group(3))][int(m.group(1))] = rel
    if not items:
        return
    prefix = u.rel2full[next(iter(items[("gate_proj", "weight")].values()))].split("mlp.experts.")[0]
    E = len(items[("gate_proj", "weight")])
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for kind in ("weight", "weight_scale_inv"):
            if sorted(items[(proj, kind)]) != list(range(E)):
                raise ValueError(f"{u.unit}: {proj}.{kind} experts do not cover 0..{E - 1}")
    # geometry from the first expert's header shapes
    gN, gK = u.peek_shape(items[("gate_proj", "weight")][0])  # [F, D]
    dN, dK = u.peek_shape(items[("down_proj", "weight")][0])  # [D, F]
    gs = u.peek_shape(items[("gate_proj", "weight_scale_inv")][0])
    ds = u.peek_shape(items[("down_proj", "weight_scale_inv")][0])
    F, D = gN, gK
    if (dN, dK) != (D, F):
        raise ValueError(f"{u.unit}: down_proj shape {(dN, dK)} is not the transpose of gate_proj {(gN, gK)}")
    block = F // gs[0]
    if F % gs[0] or D % gs[1] or D // gs[1] != block or gs != (F // block, D // block) or ds != (D // block, F // block):
        raise ValueError(f"{u.unit}: scale shapes {gs} / {ds} do not match {block}x{block} blocks of {(F, D)}")
    FGroup = F // block
    if FGroup % NUM_CHIPS:
        raise ValueError(f"FGroup {FGroup} is not divisible by {NUM_CHIPS} chips")
    fo, fi, dg = NUM_CHIPS, FGroup // NUM_CHIPS, D // block
    em.axes.update({"E": E, "FGroup.o": fo, "FGroup.i": fi, "GroupSizeF": block, "DGroup": dg, "GroupSizeD": block, "D": D, "F": F})

    for proj, name in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
        N, K = (gN, gK) if proj != "down_proj" else (dN, dK)
        payload = torch.empty((E, N, K), dtype=torch.float8_e4m3fn)
        scale32 = torch.empty((E,) + (gs if proj != "down_proj" else ds), dtype=torch.float32)
        for e in range(E):
            payload[e].copy_(u.take(items[(proj, "weight")][e], raw=True))
            scale32[e].copy_(u.take(items[(proj, "weight_scale_inv")][e], raw=True))
        scale_bf16 = scale32.to(torch.bfloat16)
        diff = (scale_bf16.to(torch.float32) - scale32).abs()
        max_err = float(diff.max())
        if not torch.equal(scale_bf16.to(torch.float32), scale32):
            raise ValueError(f"{u.unit} {proj}: weight_scale_inv is not exactly representable in bf16 (max |err| {max_err:g}); aborting")
        em.scale_cast.append({"proj": proj, "count": int(scale32.numel()), "bf16_exact": True, "max_abs_err": max_err})
        pattern_w = f"{prefix}mlp.experts.{{e}}.{proj}.weight"
        pattern_s = f"{prefix}mlp.experts.{{e}}.{proj}.weight_scale_inv"
        src_w = {"keys": {"pattern": pattern_w, "count": E, "stack_axis0": "expert index e"}, "shapes": [[N, K]], "dtype": "F8_E4M3"}
        src_s = {"keys": {"pattern": pattern_s, "count": E, "stack_axis0": "expert index e"}, "shapes": [list(scale32.shape[1:])], "dtype": "F32"}
        if proj != "down_proj":
            gv = payload.view(E, fo, fi, block, dg, block)
            sv = scale_bf16.view(E, fo, fi, dg)
            em.sharded(f"moe.expert_{name}_weight", gv, 1, f"expert_{name}_weight", src_w,
                       "stack experts on axis 0, view [E,F,D] -> [E,FGroup.o,FGroup.i,GroupSizeF,DGroup,GroupSizeD] (pure reshape), chip k = FGroup.o index k")
            em.sharded(f"moe.expert_{name}_scale", sv, 1, f"expert_{name}_scale", src_s,
                       "stack experts, F32 -> bf16 (exact, checked), view [E,F/128,D/128] -> [E,FGroup.o,FGroup.i,DGroup], chip k = FGroup.o index k")
        else:
            gv = payload.view(E, dg, block, fo, fi, block)
            sv = scale_bf16.view(E, dg, fo, fi)
            em.sharded("moe.expert_down_weight", gv, 3, "expert_down_weight", src_w,
                       "stack experts, view [E,D,F] -> [E,DGroup,GroupSizeD,FGroup.o,FGroup.i,GroupSizeF] (pure reshape), chip k = FGroup.o index k")
            em.sharded("moe.expert_down_scale", sv, 2, "expert_down_scale", src_s,
                       "stack experts, F32 -> bf16 (exact, checked), view [E,D/128,F/128] -> [E,DGroup,FGroup.o,FGroup.i], chip k = FGroup.o index k")
        del payload, scale32, scale_bf16, gv, sv


def convert_gdn(u: UnitCtx, em: Emitter) -> None:
    C = NUM_CHIPS
    r_qkv, r_z, r_b, r_a = "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"
    Dconv, D = u.peek_shape(r_qkv)
    zdim = u.peek_shape(r_z)[0]
    Hv = u.peek_shape("linear_attn.A_log")[0]
    Dhv = u.peek_shape("linear_attn.norm.weight")[0]
    if zdim != Hv * Dhv or Dconv < Hv * Dhv or (Dconv - Hv * Dhv) % (2 * Dhv):
        raise ValueError(f"{u.unit}: inconsistent GDN shapes Dconv={Dconv} z={zdim} Hv={Hv} Dhv={Dhv} (conv.py:121 requires Dhk == Dhv)")
    Hk = (Dconv - Hv * Dhv) // (2 * Dhv)
    if Hk % C or Hv % C:
        raise ValueError(f"{u.unit}: Hk={Hk}, Hv={Hv} must be divisible by {C} chips")
    Hk_i, Hv_i = Hk // C, Hv // C
    nq, nv = Hk * Dhv, Hv * Dhv
    rq, rv = nq // C, nv // C  # per-chip q (= k) rows and v (= z) rows
    rows_i = 2 * rq + 2 * rv
    em.axes.update({"D": D, "Hk": Hk, "Hv": Hv, "Dhk": Dhv, "Dhv": Dhv, "Hk_i": Hk_i, "Hv_i": Hv_i, "Dconv": Dconv,
                    "Dconv.i": Dconv // C, "QKVZ.o": C, "QKVZ.i": rows_i, "Dv.o": C, "Dv.i": rv, "W": u.peek_shape("linear_attn.conv1d.weight")[2]})
    if rows_i * C != Dconv + zdim:
        raise AssertionError("QKVZ row count mismatch")

    src_qkvz = u.src(r_qkv, r_z)
    qkv, z = u.take(r_qkv), u.take(r_z)
    q, k, v = qkv[:nq], qkv[nq:2 * nq], qkv[2 * nq:]
    chunks = []
    for c in range(C):
        chunks.append(torch.cat([q[c * rq:(c + 1) * rq], k[c * rq:(c + 1) * rq], v[c * rv:(c + 1) * rv], z[c * rv:(c + 1) * rv]], dim=0))
    em.sharded("lin_in.qkvz_weight", torch.stack(chunks, dim=0), 0, "lin_in_qkvz_weight", src_qkvz,
               "per chip c rows [in_proj_qkv q rows c*rq:(c+1)*rq | k rows | v rows c*rv:(c+1)*rv | in_proj_z rows c*rv:(c+1)*rv], stacked on a new chip axis 0")
    del q, k, v, z, chunks

    src_ba = u.src(r_b, r_a)
    b, a = u.take(r_b), u.take(r_a)
    em.sharded("lin_in.ba_weight", torch.stack([b, a], dim=0).view(2, C, Hv_i, D), 1, "lin_in_ba_weight", src_ba,
               "stack (in_proj_b, in_proj_a) on axis 0 (Two), view Hv -> [Hv.o, Hv.i]")
    for rel, cls, name in (("linear_attn.A_log", "lin_in_a_log", "lin_in.a_log"), ("linear_attn.dt_bias", "lin_in_dt_bias", "lin_in.dt_bias")):
        src = u.src(rel)
        em.sharded(name, u.take(rel).view(C, Hv_i), 0, cls, src, "view Hv -> [Hv.o, Hv.i]")

    # conv weight: HF channel order [q | k | v]; SDK chip-major [chip0: q_c|k_c|v_c, chip1: ...]
    src_conv = u.src("linear_attn.conv1d.weight")
    conv = u.take("linear_attn.conv1d.weight")
    if conv.shape[1] != 1:
        raise ValueError(f"{u.unit}: conv1d.weight shape {tuple(conv.shape)} is not depthwise")
    conv = conv.squeeze(1)
    cq, ck, cv = conv[:nq], conv[nq:2 * nq], conv[2 * nq:]
    perm = torch.cat([torch.cat([cq[c * rq:(c + 1) * rq], ck[c * rq:(c + 1) * rq], cv[c * rv:(c + 1) * rv]], dim=0) for c in range(C)], dim=0)
    em.replicated("gdn.conv_weight", perm, "gdn_conv_weight", src_conv,
                  "squeeze [Dconv,1,W] -> [Dconv,W]; rows regrouped chip-major: for c in chips [q rows c | k rows c | v rows c]; replicated (kernel argument is unsharded)")
    src_norm = u.src("linear_attn.norm.weight")
    em.replicated("lin_out.norm_weight", u.take("linear_attn.norm.weight"), "lin_out_norm_weight", src_norm)
    src_o = u.src("linear_attn.out_proj.weight")
    o = u.take("linear_attn.out_proj.weight")
    if o.shape != (D, nv):
        raise ValueError(f"{u.unit}: out_proj shape {tuple(o.shape)} != {(D, nv)}")
    em.sharded("lin_out.o_proj_weight", o.view(D, C, rv), 1, "lin_out_o_proj_weight", src_o,
               "view columns [D, Hv*Dhv] -> [D, Dv.o, Dv.i] (head-major columns, chip k = columns k*Hv*Dhv/2..)")


def convert_attn(u: UnitCtx, em: Emitter) -> None:
    C = NUM_CHIPS
    qn, kn = "self_attn.q_norm.weight", "self_attn.k_norm.weight"
    Dh = u.peek_shape(qn)[0]
    rq_total, D = u.peek_shape("self_attn.q_proj.weight")
    rk_total = u.peek_shape("self_attn.k_proj.weight")[0]
    Hq, Hkv = rq_total // (2 * Dh), rk_total // Dh
    if Hq * 2 * Dh != rq_total or Hkv * Dh != rk_total or u.peek_shape("self_attn.v_proj.weight")[0] != rk_total:
        raise ValueError(f"{u.unit}: inconsistent attention shapes q={rq_total} k={rk_total} Dh={Dh}")
    if Hq % C or Hkv % C:
        # helpers.py:15-23 would replicate KV heads when Hkv < chips; not implemented because Qwen4 has Hkv=2=chips
        raise ValueError(f"{u.unit}: Hq={Hq}, Hkv={Hkv} must be divisible by {C} chips (no KV replication implemented)")
    rq, rk = rq_total // C, rk_total // C
    rows_i = rq + 2 * rk
    if rows_i * C != rq_total + 2 * rk_total:
        raise AssertionError("FusedQKV row count mismatch")
    em.axes.update({"D": D, "Hq": Hq, "Hkv": Hkv, "Dh": Dh, "Hq_i": Hq // C, "Hkv_i": Hkv // C, "FusedQKV.o": C, "FusedQKV.i": rows_i,
                    "Dq.o": C, "Dq.i": Hq * Dh // C})
    src_qkv = u.src("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
    qp, kp, vp = u.take("self_attn.q_proj.weight"), u.take("self_attn.k_proj.weight"), u.take("self_attn.v_proj.weight")
    chunks = [torch.cat([qp[c * rq:(c + 1) * rq], kp[c * rk:(c + 1) * rk], vp[c * rk:(c + 1) * rk]], dim=0) for c in range(C)]
    em.sharded("full_in.qkv_weight", torch.stack(chunks, dim=0), 0, "full_in_qkv_weight", src_qkv,
               "per chip c rows [q_proj rows c*rq:(c+1)*rq (heads Hq/2*c.., per head q|gate as stored) | k_proj rows c*rk:(c+1)*rk | v_proj rows], stacked on a new chip axis 0")
    del qp, kp, vp, chunks
    em.replicated("full_in.q_norm_weight", u.take(qn), "full_in_q_norm_weight", u.src(qn))
    em.replicated("full_in.k_norm_weight", u.take(kn), "full_in_k_norm_weight", u.src(kn))
    src_o = u.src("self_attn.o_proj.weight")
    o = u.take("self_attn.o_proj.weight")
    if o.shape != (D, Hq * Dh):
        raise ValueError(f"{u.unit}: o_proj shape {tuple(o.shape)} != {(D, Hq * Dh)}")
    em.sharded("full_out.o_proj_weight", o.view(D, C, Hq * Dh // C), 1, "full_out_o_proj_weight", src_o,
               "view columns [D, Hq*Dh] -> [D, Dq.o, Dq.i] (head-major columns, chip k = heads k*Hq/2..)")


def convert_moe_dense(u: UnitCtx, em: Emitter) -> None:
    C = NUM_CHIPS
    em.replicated("moe.router_weight", u.take("mlp.gate.weight"), "router_weight", u.src("mlp.gate.weight"))
    em.replicated("moe.shared_expert_gate_weight", u.take("mlp.shared_expert_gate.weight"), "shared_expert_gate_weight",
                  u.src("mlp.shared_expert_gate.weight"))
    gp, up, dp = "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"
    Fs, D = u.peek_shape(gp)
    if u.peek_shape(up) != (Fs, D) or u.peek_shape(dp) != (D, Fs) or Fs % C:
        raise ValueError(f"{u.unit}: shared expert shapes inconsistent: {u.peek_shape(gp)} {u.peek_shape(up)} {u.peek_shape(dp)}")
    Fi = Fs // C
    em.axes.update({"Fs": Fs, "Fs.o": C, "Fs.i": Fi})
    em.sharded("moe.shared_expert_gate_proj_weight", u.take(gp).view(C, Fi, D), 0, "shared_expert_gate_proj_weight", u.src(gp),
               "view [F,D] -> [F.o,F.i,D]")
    em.sharded("moe.shared_expert_up_weight", u.take(up).view(C, Fi, D), 0, "shared_expert_up_weight", u.src(up), "view [F,D] -> [F.o,F.i,D]")
    em.sharded("moe.shared_expert_down_weight", u.take(dp).view(D, C, Fi), 1, "shared_expert_down_weight", u.src(dp), "view [D,F] -> [D,F.o,F.i]")


def convert_generic_replicated(u: UnitCtx, em: Emitter) -> None:
    excluded = sorted(r for r in u.remaining if _NGRAM_SHARD_RE.match(r))
    if excluded:
        em.excluded.append({"pattern": "ple.ple_embedding.ngram_embedding.shard_*.weight", "count": len(excluded),
                            "reason": "n-gram table is read on the host with pread from the snapshot (design section 6.2)"})
        u.remaining.difference_update(excluded)
    for rel in sorted(u.remaining):
        if rel.startswith(("attn_hyper_connection.", "mlp_hyper_connection.")):
            cls, out = "hc_param", rel
        elif rel.startswith("self_attn.indexer."):
            cls, out = "indexer_param", rel
        elif rel.startswith("ple."):
            cls, out = "ple_param", rel
        elif rel.startswith("mtp_top."):
            cls, out = "mtp_param", rel[len("mtp_top."):]
        elif rel.startswith("hyper_connection_mixer."):
            cls, out = "mixer_param", rel
        else:
            raise KeyError(f"{u.unit}: no conversion rule for source tensor {u.rel2full[rel]}")
        em.replicated(out, u.take(rel), cls, u.src(rel))


def convert_layer(u: UnitCtx, em: Emitter) -> None:
    if "linear_attn.in_proj_qkv.weight" in u.remaining:
        convert_gdn(u, em)
    elif "self_attn.q_proj.weight" in u.remaining:
        convert_attn(u, em)
    else:
        raise KeyError(f"{u.unit}: neither GDN nor attention projection found")
    convert_moe_dense(u, em)
    convert_experts(u, em)
    convert_generic_replicated(u, em)


def convert_shared(u: UnitCtx, em: Emitter) -> None:
    C = NUM_CHIPS
    em.replicated("embed_tokens.weight", u.take("embed_tokens.weight"), "embed", u.src("embed_tokens.weight"))
    V, D = u.peek_shape("lm_head.weight")
    if V % C:
        raise ValueError(f"vocab {V} not divisible by {C} chips")
    em.axes.update({"V": V, "V.o": C, "V.i": V // C, "D": D})
    em.sharded("lm_head.lm_head_weight", u.take("lm_head.weight").view(C, V // C, D), 0, "lm_head_weight", u.src("lm_head.weight"),
               "view [V,D] -> [V.o,V.i,D], chip k = vocab rows k*V/2..")
    convert_generic_replicated(u, em)


def convert_mtp(u: UnitCtx, em: Emitter) -> None:
    convert_layer(u, em)


# ---------------------------------------------------------------------------------------------
# unit driver
# ---------------------------------------------------------------------------------------------
def write_chip_file(path: str, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> int:
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata=metadata)
    if os.path.exists(path):
        raise FileExistsError(path)
    os.rename(tmp, path)
    return os.path.getsize(path)


def convert_unit(snap: Snapshot, unit: str, out_dir: str) -> dict:
    t0 = time.time()
    em = Emitter(unit)
    fulls = list(snap.units[unit].values())
    with snap.open(fulls) as get:
        u = UnitCtx(snap, unit, get)
        if unit == "shared":
            convert_shared(u, em)
        elif unit == "MTP0":
            convert_mtp(u, em)
        else:
            convert_layer(u, em)
        if u.remaining:
            raise KeyError(f"{unit}: unconsumed source tensors: {sorted(u.rel2full[r] for r in u.remaining)[:5]} ...")
    t_read = time.time() - t0
    files = {}
    for c in range(NUM_CHIPS):
        path = os.path.join(out_dir, file_name(unit, c))
        meta = {"format": f"qwen4_sdk_layout_v{FORMAT_VERSION}", "unit": unit, "chip": str(c), "num_chips": str(NUM_CHIPS), "sdk": SDK_NAME}
        size = write_chip_file(path, em.chips[c], meta)
        files[str(c)] = {"name": file_name(unit, c), "bytes": size, "tensors": len(em.chips[c])}
    est = estimate_bytes(snap, unit)
    actual = sum(f["bytes"] for f in files.values())
    payload = sum(e["nbytes"] for e in em.entries)
    part = {
        "unit": unit, "format_version": FORMAT_VERSION, "num_chips": NUM_CHIPS, "axes": em.axes, "files": files,
        "entries": em.entries, "excluded": em.excluded, "scale_cast": em.scale_cast,
        "bytes": {"estimated_payload": est, "actual_files": actual, "entries_payload": payload},
        "seconds": {"read_and_build": round(t_read, 1), "total": round(time.time() - t0, 1)},
    }
    if abs(payload - est) > max(1 << 20, 0.002 * est):
        part["warning"] = f"entries payload {payload} differs from estimate {est}: classification table and handlers disagree"
        log(f"WARNING {unit}: {part['warning']}")
    part_dir = os.path.join(out_dir, "manifest_parts")
    os.makedirs(part_dir, exist_ok=True)
    ppath = os.path.join(part_dir, f"{unit}.json")
    if os.path.exists(ppath):
        raise FileExistsError(ppath)
    with open(ppath + ".tmp", "w") as f:
        json.dump(part, f, indent=1)
    os.rename(ppath + ".tmp", ppath)
    return part


def unit_state(unit: str, out_dir: str) -> str:
    """done | none | partial (some of chip files / part present)."""
    paths = [os.path.join(out_dir, file_name(unit, c)) for c in range(NUM_CHIPS)] + [os.path.join(out_dir, "manifest_parts", f"{unit}.json")]
    have = [os.path.exists(p) for p in paths]
    return "done" if all(have) else "none" if not any(have) else "partial"


def build_manifest(out_dir: str, snapshot: str, units: list[str]) -> dict:
    parts = {}
    for unit in units:
        p = os.path.join(out_dir, "manifest_parts", f"{unit}.json")
        if os.path.exists(p):
            with open(p) as f:
                parts[unit] = json.load(f)
    entries = [e for part in parts.values() for e in part["entries"]]
    return {
        "format_version": FORMAT_VERSION, "sdk": SDK_NAME, "sdk_root": SDK_ROOT_NOTE, "num_chips": NUM_CHIPS, "snapshot": snapshot,
        "shard_convention": "chip file holds narrow(shard_axis, chip, 1) of the SDK global array; cat over chips along shard_axis restores it; "
                            "shard_axis null = replicated whole tensor (chip_split: furiosa/kernels/common/entrypoints/topology.py:43-48)",
        "units_done": sorted(parts), "unit_order": units,
        "totals": {"tensors": len(entries), "bytes": sum(e["nbytes"] for e in entries),
                   "unverified_tensors": sum(1 for e in entries if e["unverified"]),
                   "scale_cast_exact_tensors": sum(len(p["scale_cast"]) for p in parts.values())},
        "units": parts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--units", default="", help="comma list (shared,L00,...,L39,MTP0); default all")
    ap.add_argument("--resume", action="store_true", help="skip units whose chip files and part file exist")
    ap.add_argument("--estimate-only", action="store_true", help="print the disk estimate and exit (reads safetensors headers only)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    snap = Snapshot(args.snapshot)
    all_units = snap.unit_names()
    units = [x for x in args.units.split(",") if x] or all_units
    bad = [x for x in units if x not in snap.units]
    if bad:
        raise SystemExit(f"unknown units: {bad}; valid: {all_units}")
    log(f"snapshot {args.snapshot}: {len(snap.wm)} keys, units {len(all_units)} ({all_units[0]}, {all_units[1]}..{all_units[-2]}, {all_units[-1]})")

    est = {x: estimate_bytes(snap, x) for x in units}
    log(f"disk estimate (chip files, without safetensors headers): total {human(sum(est.values()))} for {len(units)} units; "
        f"per chip about {human(sum(est.values()) / NUM_CHIPS)}")
    for x in units[:3]:
        log(f"  {x}: {human(est[x])}")
    os.makedirs(args.out_dir, exist_ok=True)
    states = {x: unit_state(x, args.out_dir) for x in units}
    todo = [x for x in units if states[x] == "none"]
    done = [x for x in units if states[x] == "done"]
    partial = [x for x in units if states[x] == "partial"]
    need = sum(est[x] for x in todo)
    free = shutil.disk_usage(args.out_dir).free
    log(f"units: todo {len(todo)}, done {len(done)}, partial {len(partial)}; need {human(need)}, free {human(free)} at {args.out_dir}")
    if args.estimate_only:
        return 0
    if partial:
        raise SystemExit(f"units with only some output files present (nothing is overwritten or deleted by this script): {partial}")
    if done and not args.resume:
        raise SystemExit(f"outputs already exist for {done[:3]}...; use --resume to skip finished units")
    if need * 1.02 > free:
        raise SystemExit(f"not enough free disk: need {human(need)} (+2%), free {human(free)}")

    for i, unit in enumerate(todo):
        part = convert_unit(snap, unit, args.out_dir)
        log(f"{unit} ({i + 1}/{len(todo)}): {len(part['entries']) // NUM_CHIPS} tensors/chip, {human(part['bytes']['actual_files'])}, "
            f"{part['seconds']['total']} s, scale casts exact: {len(part['scale_cast'])}")
    log(f"skipped (done): {len(done)} units")

    manifest = build_manifest(args.out_dir, args.snapshot, all_units)
    mpath = os.path.join(args.out_dir, "layout_manifest.json")
    with open(mpath + ".tmp", "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(mpath + ".tmp", mpath)
    missing = [x for x in all_units if x not in manifest["units_done"]]
    log(f"layout_manifest.json: {manifest['totals']['tensors']} entries, {human(manifest['totals']['bytes'])}, unverified {manifest['totals']['unverified_tensors']}; "
        f"units not done: {missing if missing else 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
