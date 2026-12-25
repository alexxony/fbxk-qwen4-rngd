"""TASK-105 relayout kernels. R2 (kv_valid_mask, T105_VMASK) builds U11a's sparse-decode mask on the device. R1 moves an activation between the chip layouts of two sealed kernels on the device instead of `furiosa.torch.copy_from_tensor`.

The sealed engine (DEC-082) hands U4 lin_in outputs mixed_qkv bf16[T,8192], g f32[T,32], beta f32[T,32] (chip-sharded on dim 1) to U5 gdn_decode / U6 gdn_prefill,
which ask for them replicated; `engine.Kern._arg` then gathers them with `copy_from_tensor` (3 per GDN layer: 90 per decode token and per prefill chunk;
TASK-105 out/prof/p2.json). R1 gathers the three on the device (3 all_gather) in one call. Values are only copied, so U5 / U6 see the same bytes and the sealed
kernels are not rebuilt. Unit check on the NPU (TASK-105 out/relayout/t1.json, t105_relayout_test.py): bytes and consumer layout equal for decode / P256 / P1024 /
P2048; hot call 0.21 / 0.19 / 0.44 / 0.80 ms against the three copy_from_tensor 0.88 / 3.1 / 11.5 / 34.6 ms.
The replicated -> sharded direction (U5/U6 core -> U7, U8 q / gate -> U11 / U12) is NOT here: copy_from_tensor of those costs about 0.1 ms, the same as a kernel call.
"""
from __future__ import annotations

import os
import sys

import furiosa.tcl as tcl
from furiosa.tcl import bf16, f32

from furiosa.kernels.qwen3_5.entrypoints.config import get_tp_compiler_config

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import KernelInputs, Shape, UnitSpec  # noqa: E402

NUM_CHIPS = 2
DCONV, HV = 8192, 32
SHAPES = (Shape("decode", {"T": 1, "chips": NUM_CHIPS}),) + tuple(Shape(f"P{p}", {"T": p, "chips": NUM_CHIPS}) for p in (256, 1024, 2048))
HF_CONFIG = {"text_config": {"hidden_size": 2048}}


def _split(size: int, name: str) -> tcl.SplitAxis:
    from furiosa.kernels.common.entrypoints.topology import chip_split

    return chip_split(size, NUM_CHIPS, name)


@tcl.kernel
def gdn_in_gather(
    mixed: bf16[T, Dconv.o, Dconv.i].shard(Dconv.o),
    g: f32[T, Hv.o, Hv.i].shard(Hv.o),
    beta: f32[T, Hv.o, Hv.i].shard(Hv.o),
    Dconv: tcl.SplitAxis,
    Hv: tcl.SplitAxis,
) -> (bf16[T, Dconv.o, Dconv.i].broadcast(), f32[T, Hv.o, Hv.i].broadcast(), f32[T, Hv.o, Hv.i].broadcast()):
    m: bf16[T, Dconv.o, Dconv.i].broadcast() = tcl.all_gather(mixed, Dconv.o)
    gg: f32[T, Hv.o, Hv.i].broadcast() = tcl.all_gather(g, Hv.o)
    bb: f32[T, Hv.o, Hv.i].broadcast() = tcl.all_gather(beta, Hv.o)
    return m, gg, bb


def build_r1(shape: Shape):
    bindings = {"T": int(shape.params["T"]), "Dconv": _split(DCONV, "Dconv"), "Hv": _split(HV, "Hv")}
    return gdn_in_gather.instantiate(bindings=bindings, strict=True, config=get_tp_compiler_config(bindings, HF_CONFIG))


def make_inputs_r1(shape, layer_state=None, golden=None, seed: int = 1234):
    """Seeded mixed bf16 [T,8192], g f32 [T,32], beta f32 [T,32] (host; placed in R1's sharded input layout by the caller)."""
    import torch

    T = int(shape.params["T"])
    gens = [torch.Generator().manual_seed(seed + i) for i in range(3)]
    return KernelInputs((torch.randn(T, DCONV, generator=gens[0]).to(torch.bfloat16), torch.randn(T, HV, generator=gens[1]), torch.randn(T, HV, generator=gens[2])))


def reference_r1(shape, inputs):
    """R1 copies values: output i is input i byte for byte."""
    return {f"out{i}": t for i, t in enumerate(inputs)}


@tcl.tensor_operation
def _to_i8(x):
    return tcl.commit.typecast(x, tcl.i8)  # kv_valid is 0 / 1: exact in i8


@tcl.kernel
def kv_valid_mask(
    kv_valid: tcl.Tensor[tcl.i32, [T, A]],  # U10 output 1 (1 live / 0 DUMMY)
    One: tcl.Axis,
) -> tcl.Tensor[tcl.boolean, [T, One, A]]:
    """R2: U11a's attention mask [T, 1, A] = kv_valid != 0 on the device (sealed: D2H of kv_valid, host `> 0`, H2D of the mask; one host sync per attention layer)."""
    tcl.static_assert(One.size == 1)
    m8 = _to_i8(kv_valid)
    m: tcl.Tensor[tcl.boolean, [T, A]] = tcl.transmute(m8, element_type=tcl.boolean)  # 1-byte 0 / 1 -> False / True (a direct i32 -> boolean commit is rejected)
    out: tcl.Tensor[tcl.boolean, [T, One, A]] = tcl.reshape(m, to=[T, One, A])
    return out


def build_r2(shape: Shape):
    bindings = {"T": int(shape.params["T"]), "A": int(shape.params["A"]), "One": 1}
    return kv_valid_mask.instantiate(bindings=bindings, strict=True, config=get_tp_compiler_config(bindings, {}, hierarchical_tactic_population=True))  # = U10's config


def make_inputs_r2(shape, layer_state=None, golden=None, seed: int = 1234):
    """Seeded 0/1 kv_valid i32 [T, A]."""
    import torch

    g = torch.Generator().manual_seed(seed)
    return KernelInputs((torch.randint(0, 2, (int(shape.params["T"]), int(shape.params["A"])), generator=g, dtype=torch.int32),))


def reference_r2(shape, inputs):
    return {"out0": (inputs[0] > 0).reshape(int(shape.params["T"]), 1, int(shape.params["A"]))}


A_PAD = 2056  # state.A_PAD (decode gather width); the engine passes U10's real output, a different A fails the layout check
UNITS: dict[str, UnitSpec] = {
    "R1": UnitSpec(unit="R1", kind="N", shapes=SHAPES, build=build_r1, make_inputs=make_inputs_r1, reference=reference_r1, tol_keys=(),
                   collectives_per_call=3, collectives_by_shape={s.name: 3 for s in SHAPES},
                   sources=("engine conform log U5/U6 args 0,2,3 (task103 out/p5_runs/greedy__20261208T130512Z npu_meta.json run.report.conform_log)",)),
    "R2": UnitSpec(unit="R2", kind="N", shapes=(Shape("decode", {"T": 1, "chips": NUM_CHIPS, "A": A_PAD}),), build=build_r2, make_inputs=make_inputs_r2,
                   reference=reference_r2, tol_keys=(), collectives_per_call=0, collectives_by_shape={"decode": 0},
                   sources=("engine.py _block_attn sparse decode: valid = to_host(sel[1]) > 0",)),
}
