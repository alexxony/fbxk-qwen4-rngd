"""TASK-107 DEC-090 section 2 migration kernels: after a request's prefill on the staging state (the sealed B=1 residents, engine.py:1070-1083) its state is copied on
the device into region b of the decode pool (DEC-090 section 1, batch_units.py docstring). Region b is overwritten entirely, so the pool needs no reset.

Three kernels (the fewest that keep every tensor in the DRAM layout of the kernel that owns it; one call per attention layer for KV and ck+tail, one call for GDN):
  ``kv_migrate``       k/v staging ``[32769, 1, Hkv, 256]`` -> k/v pool ``[B*32769, 1, Hkv, 256]`` rows b*32769 .. b*32769+32768 (DUMMY row included). Operands
                       declared like U8 ``full_in_broadcast`` (bf16_variants.py:302-304, ``.shard(Hkv.o)``); copy = SDK ``kv_cache_scatter_naive``
                       (furiosa/kernels/common/naive/cache_scatter.py:7-18, the ``init=`` + ``copy_`` idiom indexer.py:25-26 cites), the call U8 makes (bf16_variants.py:371-372).
  ``ck_tail_migrate``  ck staging ``[8193, 128]`` -> ck pool ``[B*8193, 128]`` rows b*8193 .. (trash row included) and tail staging ``[4, 128]`` -> tail pool ``[B*4, 128]`` rows
                       4b .. 4b+3. Operands declared like U9 / U9b (indexer.py:251-252, indexer_batch.py:150-151: ck without distribution suffix, tail ``.broadcast()``).
  ``gdn_migrate``      ssm staging ``[95, Hv, 128, 128]`` f32 / conv staging ``[95, 3, 8192]`` bf16, persistent slots 1..30 (state.gdn_slot) -> pool ``[1+30B, ...]`` slots
                       1 + 30b + ordinal (batch_units.gdn_pool_slot). gather + scatter as U5 ``gdn_decode_hv_shard`` (sdk_units.py:484, 492, 496-500): ssm ``.shard(Hv.o)``
                       without hint, conv ``.broadcast()`` with ``compiler_hints(layout={Chip: Broadcast})``.
Destination / source rows are host index vectors (batch_groups.mig_indices), so one compiled program per (kernel, B) serves every region b.
Every kernel returns the first destination row ``i32[1]`` (the runner needs an output, runner/run_unit.py:373-382 flatten_outputs; the judge checks it equals the
region base). Compiler config: tokenwise config for KV and ck+tail (get_tp_compiler_config with key 'T', as U8 / U9 decode), GDN config with
hierarchical_tactic_population=False for GDN (as U5, sdk_units.py:697).
[미확인] (no NPU run): compile / RSS, whether the scatter writes in place or copies the whole pool (DEC-090 Risks), the DRAM layout the Dfg gives the read-only
staging operands compared with the owning kernel's (recorded by the runner stage "built" input_layouts).
"""
from __future__ import annotations

import os
import sys

import furiosa.tcl as tcl
from furiosa.tcl import Chip, bf16, f32, i32

from furiosa.kernels.common.entrypoints.topology import chip_split
from furiosa.kernels.common.naive.cache_scatter import kv_cache_scatter_naive
from furiosa.kernels.qwen3_5.entrypoints.config import get_tp_compiler_config
from furiosa.kernels.qwen3_5.entrypoints.helpers import replicated_kv_heads

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import Shape  # noqa: E402  (kernels/spec.py, same directory)

# ruff: noqa: F821  (axis symbols parsed by TCL)
NUM_CHIPS = 2
NS = 32769  # KV slots per region (state.NB)
GC = 8193  # ck rows per region (state.GCAP + 1)
GROUP = 4  # tail rows per region
DIX = 128
MS = 95  # staging GDN slots (state.MC)
GDN_LAYERS = 30
HKV, DH = 2, 256
HV, DHK, DHV, WM1, DCONV = 32, 128, 128, 3, 8192


@tcl.kernel
def kv_migrate(
    k_stage: bf16[Ns, Bs, Hkv.o, Hkv.i, Dh].shard(Hkv.o),
    v_stage: bf16[Ns, Bs, Hkv.o, Hkv.i, Dh].shard(Hkv.o),
    k_pool: tcl.MutTensor[tcl.bf16, [Nb, Bs, Hkv.o, Hkv.i, Dh]].shard(Hkv.o),
    v_pool: tcl.MutTensor[tcl.bf16, [Nb, Bs, Hkv.o, Hkv.i, Dh]].shard(Hkv.o),
    dst_index: i32[Ns].broadcast(),  # b*32769 + s for staging slot s
    Hkv: tcl.SplitAxis,
    One: tcl.Axis,  # output-only axis
) -> i32[One].broadcast():
    tcl.static_assert(Bs.size == 1)
    tcl.static_assert(Nb.size % Ns.size == 0)
    kv_cache_scatter_naive(k_stage, dst_index, k_pool, tcl.bf16)
    kv_cache_scatter_naive(v_stage, dst_index, v_pool, tcl.bf16)
    first: i32[One].broadcast() = tcl.slice(dst_index, Ns, 0, output_axis=One)
    return first


@tcl.kernel
def ck_tail_migrate(
    ck_stage: tcl.Tensor[tcl.bf16, [Gc, Dix]],  # no distribution suffix, like U9 ck_cache (indexer.py:252)
    tail_stage: bf16[Gs, Dix].broadcast(),
    ck_pool: tcl.MutTensor[bf16, [Gp, Dix]],
    tail_pool: tcl.MutTensor[bf16, [Bt, Dix]].broadcast(),
    ck_dst: i32[Gc].broadcast(),  # b*8193 + g
    tail_dst: i32[Gs].broadcast(),  # 4b + j
    One: tcl.Axis,
) -> i32[One].broadcast():
    tcl.static_assert(Gp.size % Gc.size == 0)
    tcl.static_assert(Bt.size % Gs.size == 0)
    bc = tcl.compiler_hints(layout={Chip: tcl.Broadcast})
    ck_new = tcl.scatter(ck_stage, ck_dst, Gp, init=ck_pool)
    ck_pool.copy_(ck_new)
    tail_new: bf16[Bt, Dix].broadcast() = tcl.scatter(tail_stage, tail_dst, Bt, init=tail_pool, compiler_hints=bc)
    tail_pool.copy_(tail_new)
    first: i32[One].broadcast() = tcl.slice(ck_dst, Gc, 0, output_axis=One)
    return first


@tcl.kernel
def gdn_migrate(
    ssm_stage: f32[Ms, Hv.o, Hv.i, Dhk, Dhv].shard(Hv.o),
    conv_stage: bf16[Ms, Wm1, Dconv].broadcast(),
    ssm_pool: tcl.MutTensor[tcl.f32, [Mc, Hv.o, Hv.i, Dhk, Dhv]].shard(Hv.o),
    conv_pool: tcl.MutTensor[tcl.bf16, [Mc, Wm1, Dconv]].broadcast(),
    src_index: i32[L].broadcast(),  # staging persistent slots 1 + ordinal
    dst_index: i32[L].broadcast(),  # pool slots 1 + 30b + ordinal
    Hv: tcl.SplitAxis,
    One: tcl.Axis,
) -> i32[One].broadcast():
    bc = tcl.compiler_hints(layout={Chip: tcl.Broadcast})
    ssm_rows: f32[L, Hv.o, Hv.i, Dhk, Dhv].shard(Hv.o) = tcl.gather(ssm_stage, src_index, Ms)
    ssm_new: f32[Mc, Hv.o, Hv.i, Dhk, Dhv].shard(Hv.o) = tcl.scatter(ssm_rows, dst_index, Mc, init=ssm_pool)
    ssm_pool.copy_(ssm_new)
    conv_rows: bf16[L, Wm1, Dconv].broadcast() = tcl.gather(conv_stage, src_index, Ms, compiler_hints=bc)
    conv_new: bf16[Mc, Wm1, Dconv].broadcast() = tcl.scatter(conv_rows, dst_index, Mc, init=conv_pool, compiler_hints=bc)
    conv_pool.copy_(conv_new)
    first: i32[One].broadcast() = tcl.slice(dst_index, L, 0, output_axis=One)
    return first


# ====================================================================================================== build (shape.params: B = pool rows)
def _tokenwise_config() -> dict:
    return get_tp_compiler_config({"T": 1}, {})  # 'T' -> tokenwise config (config.py:66-92 reads only the keys), as U8 / U9 decode


def build_kv(shape: Shape):
    B = int(shape.params["B"])
    b = {"Ns": NS, "Nb": B * NS, "Bs": 1, "Hkv": chip_split(replicated_kv_heads(HKV, NUM_CHIPS), NUM_CHIPS, "Hkv"), "Dh": DH, "One": 1}  # Hkv as build_u8
    return kv_migrate.instantiate(bindings=b, strict=True, config=_tokenwise_config())


def build_ck(shape: Shape):
    B = int(shape.params["B"])
    b = {"Gc": GC, "Gp": B * GC, "Gs": GROUP, "Bt": B * GROUP, "Dix": DIX, "One": 1}
    return ck_tail_migrate.instantiate(bindings=b, strict=True, config=_tokenwise_config())


def build_gdn(shape: Shape):
    B = int(shape.params["B"])
    mc = 1 + GDN_LAYERS * B
    b = {"Ms": MS, "Mc": mc, "L": GDN_LAYERS, "Hv": chip_split(HV, NUM_CHIPS, "Hv"), "Dhk": DHK, "Dhv": DHV, "Wm1": WM1, "Dconv": DCONV, "One": 1}
    return gdn_migrate.instantiate(bindings=b, strict=True, config=get_tp_compiler_config({"Mc": mc}, {}, hierarchical_tactic_population=False))
