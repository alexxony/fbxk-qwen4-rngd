"""TASK-109 DEC-094 Selected Approach 2 (L1): device U22 reset of the staging residents (the sealed B=1 state, engine.py:1070-1083) instead of the host
zeros H2D of Runtime.zero (engine.py:321-327). One unit 'U22D', three shapes, one program each; the engine calls them 21 times per reset (10 attention
layers x (kv + ck), 1 x gdn_hv) and then builds the RequestState as engine.py:1092 does (batch_engine_a.NpuBackend._device_reset).

  kv      zero_kv_cache (TASK-103 P3, sdk_units.py:260-271) at Nb 32769: k / v bf16[32769, 1, 2, 256], `.shard(Hkv.o)` = the declaration of U8 full_in
          (bf16_variants.py U8 args 6 / 7), which places the staging KV residents (engine.py:1075-1076). build = sdk_units.build_u22 shape 'kv'.
  ck      zero_indexer_state (P3, sdk_units.py:274-285): ck bf16[8193, 128] (no distribution suffix, U9 arg 10) + tail bf16[4, 128] `.broadcast()` (U9 arg 9),
          the residents of engine.py:1077-1078. build = sdk_units.build_u22 shape 'ck'.
  gdn_hv  zero_gdn_state_hv (new): ssm f32[95, Hv.o, Hv.i, 128, 128] `.shard(Hv.o)` and conv bf16[95, 3, 8192] `.broadcast()`, the declarations of
          U5 gdn_decode_hv_shard (sdk_units.py:453-454; U5 decode args 4 / 5 place engine.py:1080-1081) and of gdn_migrate (migrate_batch.py:91-94).
          The P3 zero_gdn_state (sdk_units.py:288-299) declares ssm without suffix (Broadcast, P3 gdn run_log stage 'built' is_broadcast true), which the
          engine's Hv-sharded ssm resident refuses (Kern._arg LayoutMismatch, engine.py:533-535). Distribution of the zeros comes from the local annotation:
          tcl.full takes no compiler_hints (furiosa/tcl/_kernel_function/_kernel_ops.py:1793-1798 signature fill_value, axes, element_type; "Distribution
          ... is inferred from how the result is used"), so the conv zeros are annotated `.broadcast()` as the P3 tail zeros are. No compiler config, as
          build_u22 (tp_config=False) for the P3 kernels that passed.
Every kernel returns `done` i32[1] = 0 (the runner needs an output, sdk_units.py:36-37); the judged values are the mutated inputs (mut__<name>), which
must be byte-equal to host zeros (run_g2_zero.sh byte check: +0.0 only, a -0.0 write differs in the sign bit).
make_inputs / reference: sdk_units.make_inputs_u22 (seeded NONZERO state, a no-op kernel fails) / reference_u22 (zeros_like), gdn_hv with the 'gdn'
shapes (ssm f32[95, 32, 128, 128] host = the engine resident's host shape, conv bf16[95, 3, 8192]).
[미확인] (no NPU run): compile / RSS of gdn_hv, device time of the three programs, layout equality with the engine residents (checked at run time by
Kern._arg in the engine and by the G2 runner's input layouts).
"""
from __future__ import annotations

import os
import sys

import furiosa.tcl as tcl
from furiosa.tcl import bf16, f32, i32

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import Shape, UnitSpec, load_kernel_module  # noqa: E402  (kernels/spec.py, same directory)

SU = load_kernel_module("sdk_units", _KERNELS_DIR)  # the engine's own copy when Runtime loaded it (same file path -> same module, spec.py:84-92)

# ruff: noqa: F821  (axis symbols parsed by TCL)
NAMES = {"kv": ("k_cache", "v_cache"), "ck": ("ck_cache", "tail_k"), "gdn_hv": ("ssm_cache", "conv_cache")}  # kernel argument order = engine call order
SHAPES = (Shape("kv", {"Nb": SU.NB_DEFAULT, "chips": SU.NUM_CHIPS}), Shape("ck", {"Gcap": SU.GCAP, "chips": SU.NUM_CHIPS}),
          Shape("gdn_hv", {"Mc": SU.GDN_MC, "chips": SU.NUM_CHIPS}))
CALLS_PER_RESET = {"kv": 10, "ck": 10, "gdn_hv": 1}  # 10 attention layers of 0..39 (state.is_attention), one GDN pool


@tcl.kernel
def zero_gdn_state_hv(
    ssm_cache: tcl.MutTensor[tcl.f32, [Mc, Hv.o, Hv.i, Dhk, Dhv]].shard(Hv.o),  # = gdn_decode_hv_shard arg 4 (sdk_units.py:453), gdn_migrate (migrate_batch.py:93)
    conv_cache: tcl.MutTensor[tcl.bf16, [Mc, Wm1, Dconv]].broadcast(),  # = gdn_decode_hv_shard arg 5 (sdk_units.py:454), gdn_migrate (migrate_batch.py:94)
    Hv: tcl.SplitAxis,
    One: tcl.Axis,  # output-only axis of the `done` token
) -> i32[One]:
    ssm_zeros: f32[Mc, Hv.o, Hv.i, Dhk, Dhv].shard(Hv.o) = tcl.full(0.0)
    ssm_cache.copy_(ssm_zeros)
    conv_zeros: bf16[Mc, Wm1, Dconv].broadcast() = tcl.full(0.0)
    conv_cache.copy_(conv_zeros)
    done: i32[One] = tcl.full(0)
    return done


def build(shape: Shape):
    if shape.name in ("kv", "ck"):
        return SU.build_u22(shape)  # P3 kernels, P3 bindings (sdk_units.py:315-322)
    if shape.name == "gdn_hv":
        b = {"Mc": int(shape.params.get("Mc", SU.GDN_MC)), "Hv": SU.BV._split(SU.HV, "Hv"), "Dhk": SU.DHK, "Dhv": SU.DHV, "Wm1": SU.GDN_CONV_FRAMES,
             "Dconv": SU.DCONV, "One": 1}  # Hv as _gdn_bindings for U5 (sdk_units.py:685)
        return zero_gdn_state_hv.instantiate(bindings=b, strict=True)
    raise ValueError(f"U22D has no shape {shape.name!r}; shapes: {sorted(NAMES)}")


def _p3(shape: Shape) -> Shape:
    return Shape("gdn", shape.params) if shape.name == "gdn_hv" else shape


def make_inputs(shape: Shape, layer_state, golden, seed: int = 1234):
    return SU.make_inputs_u22(_p3(shape), layer_state, golden, seed)


def reference(shape: Shape, inputs):
    out = SU.reference_u22(_p3(shape), inputs)  # zeros_like per state tensor, done 0 (keys mut__<P3 names>; the names are the same)
    return {"out0": out["out0"], **{f"mut__{n}": out[f"mut__{n}"] for n in NAMES[shape.name]}}


UNITS: dict[str, UnitSpec] = {
    "U22D": UnitSpec(
        unit="U22D", kind="N", shapes=SHAPES, build=build, make_inputs=make_inputs, reference=reference, tol_keys=(("exact_checks",),),
        collectives_per_call=0, collectives_by_shape={s.name: 0 for s in SHAPES},
        weight_layout_notes="no weights; operands = the staging residents of engine.py:1070-1083 (kv per attention layer, ck + tail per attention layer, one GDN pool)",
        sources=("sdk_units.py:257-330 (P3 U22 kernels and build_u22)", "sdk_units.py:449-454 (U5 gdn_decode_hv_shard cache declarations)",
                 "migrate_batch.py:89-108 (gdn_migrate declarations)", "furiosa/tcl/_kernel_function/_kernel_ops.py:1793-1798 (tcl.full signature)"),
    ),
}
