"""Device-only migration kernels for the two-chip dynamic B4 pool."""
from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.tcl import bf16, i32
from furiosa.kernels.common.entrypoints.topology import chip_split
from furiosa.kernels.common.naive.cache_scatter import kv_cache_scatter_naive
from furiosa.kernels.qwen3_5.entrypoints.helpers import replicated_kv_heads

import spec
from geometry import BATCH, BLOCK, GCAP, NB, RE

_mig = spec.load_kernel_module("migrate_batch")
build_gdn = _mig.build_gdn


# ruff: noqa: F821  (axis symbols parsed by TCL)
@tcl.kernel
def kv_block_migrate(
    k_stage: bf16[Ns, Bs, Hkv.o, Hkv.i, Dh].shard(Hkv.o),
    v_stage: bf16[Ns, Bs, Hkv.o, Hkv.i, Dh].shard(Hkv.o),
    k_pool: tcl.MutTensor[tcl.bf16, [Nb, Bs, Hkv.o, Hkv.i, Dh]].shard(Hkv.o),
    v_pool: tcl.MutTensor[tcl.bf16, [Nb, Bs, Hkv.o, Hkv.i, Dh]].shard(Hkv.o),
    src_index: i32[L].broadcast(),
    dst_index: i32[L].broadcast(),
    Hkv: tcl.SplitAxis,
    One: tcl.Axis,
) -> i32[One].broadcast():
    k_rows: bf16[L, Bs, Hkv.o, Hkv.i, Dh].shard(Hkv.o) = tcl.gather(k_stage, src_index, Ns)
    v_rows: bf16[L, Bs, Hkv.o, Hkv.i, Dh].shard(Hkv.o) = tcl.gather(v_stage, src_index, Ns)
    kv_cache_scatter_naive(k_rows, dst_index, k_pool, tcl.bf16)
    kv_cache_scatter_naive(v_rows, dst_index, v_pool, tcl.bf16)
    first: i32[One].broadcast() = tcl.slice(dst_index, L, 0, output_axis=One)
    return first


def _check_shape(shape: spec.Shape) -> None:
    if shape.params["B"] != BATCH or shape.params.get("chips", 2) != 2:
        raise ValueError("dynamic migration requires B4 and two chips")


def build_kv(shape: spec.Shape):
    _check_shape(shape)
    heads = chip_split(replicated_kv_heads(_mig.HKV, _mig.NUM_CHIPS), _mig.NUM_CHIPS, "Hkv")
    bindings = {"Ns": RE, "Nb": NB, "Bs": 1, "Hkv": heads, "Dh": _mig.DH, "L": BLOCK, "One": 1}
    return kv_block_migrate.instantiate(bindings=bindings, strict=True, config=_mig._tokenwise_config())


def build_ck(shape: spec.Shape):
    _check_shape(shape)
    gc = GCAP + 1
    bindings = {"Gc": gc, "Gp": BATCH * gc, "Gs": _mig.GROUP, "Bt": BATCH * _mig.GROUP, "Dix": _mig.DIX, "One": 1}
    return _mig.ck_tail_migrate.instantiate(bindings=bindings, strict=True, config=_mig._tokenwise_config())
