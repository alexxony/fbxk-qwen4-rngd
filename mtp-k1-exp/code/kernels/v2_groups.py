"""TASK-172 slice 1 (DEC-143 plan A): merged groups of the V2 verify call (ONE sequence, [t0 @ p0, d1 @ p0+1] as T=2), the group layer of
engine/mtp_v2_engine.py `_merged_v2` (design handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md sections 3-4, gate handoff/serving/task172/PREREG_slice1.md section 2
table E). Structure of kernels/batch_groups.py (BG): no kernel code is copied or written here; every member is a sealed kernel re-bound at T=2 by
kernels/v2_units.py (VU) or the sealed 'decode' kernel of kernels/bf16_variants.py.

ONE furiosa program per group, built like Engine.GroupKern (engine.py:789-830): every member ``furiosa.torch.kernel(built)``, the body
``lambda *t: fn(mods, *t)`` compiled with ``furiosa.torch.compile(..., single_program=True)``; every group operand sits in the DRAM layout of the member argument that
consumes it (GROUPS[name]['src']). Bodies = engine.py:158-180 with (1, n) -> (2, n):
  M_GDN_B2c_s 'V2'  [U7 'V2' U3 U2 U13a U3]   engine.py:165-167 at T=2 (= batch_groups.body_gdn_b(2)); ONE core operand [2, 32, 128] = the rows of the two sealed U5
                    'decode' calls joined BEFORE the group by V2Engine._join_cores (eager aten::cat on the device or a host join, counters core_join_*). Variant s: plain
                    U7, the joined core is conformed once per layer to the SHARDED argument-0 layout of U7 'V2' (copy_from_tensor, engine.py:1168-1170).
  M_GDN_B2c_r 'V2'  the same body with U7 'V2r' (the conform_skip kernel, bf16_variants.py:939-945): the joined core stays REPLICATED as U5 hands it over (layout of
                    U7 'V2r' argument 0, no conform). V2-only exception to the on14 site selection (v3 section 3).
  History: the first form took two core rows and joined them with torch.cat INSIDE the single_program body; its G2 jobs passed with runner-placed operands, but in the
  engine (U5 outputs of two separate calls) the merged GDN layer was wrong at n=2 (diag d1: culprit M_GDN_B2c, off_gdn fixed it). The single-operand signature is the one
  G2 validated through the reference side (BG M_GDN_B inputs); its G2 jobs must be re-run (the program changed).
  M_ATT_A 'V2'      [U2 U8 U9]                engine.py:170-175, called at :1189-1190; U8 at Nb = 32769 and the sealed U9 (kernels/indexer.py), not the pool U9b of BG.
  M_ATT_B 'V2~cs'   [U12~cs U3 U2 U13a U3]    engine.py:178-180, called at :1209 (body = BG.body_attn_b(2)).
Group shape names = engine/mtp_v2_host.py v2_shape(<group name>) on the on14 lever set (GROUP_SHAPE; M_ATT_B carries the U12 site, engine.py:67).
Layout-only members (GROUPS[name]['layout']) are unused now (every group is empty there); the engine code keeps the hook.

n=1 rounds join the row-0 core with itself (v3 section 1).

Runner interface (kernels/run_group_unit.py: UNITS[unit].build -> BG.GroupBuild, make_inputs, RUNNER_KIND, MUT_ARGS; G2_ARGS = the golden run arguments):
  M_GDN_B2c_*  BG M_GDN_B inputs at rows V2_ROWS (golden S0 layer 0, MoE rows by batch_units.gap_rows), core [2, 32, 128].
  M_ATT_B      BG M_ATT_B inputs / reference at rows V2_ROWS (golden S0 layer 3).
  M_ATT_A      golden only (layer 3, input set L0): h = golden stream rows [V2_P0_IX, V2_P0_IX + 2), U8 operands of VU.make_inputs_u8 at those positions (seeded foreign
               caches, slot = position + 1), U9 operands of VU.make_inputs_u9 (tail / ck state of the request, V2 tail_idx). The synthetic U9 call at T=2 does not end
               a group (indexer.py:607-608), so there is no synthetic mode.
Reference (KN-002): per row the composition of the B=1 references of the members, as BG: MLP groups = BG._reference_mlp_group; M_ATT_A = hc U2 reference per row ->
batch_units.reference_u8b on that x -> the sealed U9 runner reference on the HF values of the golden rows (indexer.py:600-605: q, ck_cache, tail_k after the call).
There is no per-row judge for this module yet (kernels/judge_g2_batch.py knows the batch modules only).

[unverified] nothing here has run (simulator or NPU). Open points of the group compile, from the furiosa-torch 2026.6.0b0 source on the server
(/root/ksh/env/conda_torch2606b0/lib/python3.12/site-packages/furiosa/torch):
  - compile RSS of the two U13a groups (one single_program with the MoE kernel) is unmeasured for the new program.

Import: no furiosa import at module level (as BG); VU and the sealed kernel modules are loaded on first use, after engine.Runtime in an engine process (engine.py:192-197).
"""
from __future__ import annotations

import os
import sys

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import KernelInputs, Shape, UnitSpec, load_kernel_module  # noqa: E402  (kernels/spec.py; no furiosa import)

BG = load_kernel_module("batch_groups", _KERNELS_DIR)  # no furiosa import at module level; fit, _mlp_b, GroupBuild and the MLP-group inputs / references are reused
BU = BG.BU

T = 2
V2, V2R, CS_TAG = "V2", "V2r", "~cs"  # = v2_units.V2 / V2R / CS_TAG
V2_ROWS = (96, 97)  # = v2_units.V2_ROWS (checked in _vu)
V2_P0_IX = 4098  # = v2_units.V2_P0_IX (checked in _vu): L0 rows 4098, 4099 of the U9 golden call
NB = BU.REGION_SLOTS  # 32769 KV slots of the single request
HV, DV = 32, 128  # GDN core [T, 32, 128]
HIDDEN, HC_COUNT, HC_WIDTH = BG.HIDDEN, BG.HC_COUNT, BG.HC_WIDTH
fit = BG.fit


def _m(name: str):
    return load_kernel_module(name, _KERNELS_DIR)


def _vu():
    vu = _m("v2_units")
    if tuple(vu.V2_ROWS) != V2_ROWS or int(vu.V2_P0_IX) != V2_P0_IX or (vu.V2, vu.V2R, vu.CS_TAG) != (V2, V2R, CS_TAG):
        raise RuntimeError(f"v2_groups constants differ from {vu.__file__}: rows {vu.V2_ROWS}, p0 {vu.V2_P0_IX}, names {(vu.V2, vu.V2R, vu.CS_TAG)}")
    return vu


# ====================================================================================================== group bodies (engine.py:158-180 at T = 2)
_grp_gdn_b2c = BG.body_gdn_b(T)  # (m, core [2, 32, 128], z, norm_w, o_proj, h, inj, hn, hd, hu, hi, *moe_w)


def _grp_attn_a(m, h, an, ad, au, ai, qkv, qn, kn, rope, pos3, kc, vc, slots, iw1, iw2, iw3, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail, ck):
    x, inj = m["U2"](h, an, ad, au, ai)
    x = fit(x, (T, HIDDEN))
    q, gate = m["U8"](x, qkv, qn, kn, rope, pos3, kc, vc, slots)
    qi = m["U9"](x, iw1, iw2, iw3, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail, ck)  # updates tail / ck in place; qi is unused on the dense path
    return fit(inj, (T, HC_COUNT)), fit(q, (T, 4096)), fit(gate, (T, 4096)), qi


_MLP_CALLS = ("U3", "U2", "U13a", "U3")
_GDN_ARGS = ("core", "z", "norm_w", "o_proj") + BG._MLP_NAMES
_GDN_SRC = tuple(("U7", i) for i in range(4)) + BG._MLP_SRC


def _mlp_members(head: str, head_shape: str) -> dict:
    return {head: (head, head_shape), "U3": ("U3", V2), "U2": ("U2", V2), "U13a": ("U13a", V2)}


# members: body key -> (v2_units unit, shape name); layout: key -> (bf16_variants unit, sealed shape name) built for its argument layouts only;
# src: per group argument (member key, member argument index) whose DRAM layout the operand is placed in (the consumer)
GROUPS = {
    "M_GDN_B2c_s": {"body": _grp_gdn_b2c, "calls": ("U7",) + _MLP_CALLS, "members": _mlp_members("U7", V2), "layout": {},
                    "args": _GDN_ARGS, "src": _GDN_SRC, "engine": "engine.py:165-167, 1163-1171"},
    "M_GDN_B2c_r": {"body": _grp_gdn_b2c, "calls": ("U7",) + _MLP_CALLS, "members": _mlp_members("U7", V2R), "layout": {},
                    "args": _GDN_ARGS, "src": _GDN_SRC, "engine": "engine.py:165-167, 1163-1171"},
    "M_ATT_A": {"body": _grp_attn_a, "calls": ("U2", "U8", "U9"), "members": {"U2": ("U2", V2), "U8": ("U8", V2), "U9": ("U9", V2)}, "layout": {},
                "args": ("h", "an", "ad", "au", "ai", "qkv", "qn", "kn", "rope", "pos3", "kc", "vc", "slots", "iw_qk", "iw_qn", "iw_kn", "rope_q", "rope_g",
                         "slot_idx", "group_idx", "tail_idx", "tail", "ck"),
                "src": tuple(("U2", i) for i in range(5)) + tuple(("U8", i) for i in range(1, 9)) + tuple(("U9", i) for i in range(1, 11)),
                "engine": "engine.py:170-175, 1189-1190"},
    "M_ATT_B": {"body": BG.body_attn_b(T), "calls": ("U12",) + _MLP_CALLS, "members": _mlp_members("U12", V2 + CS_TAG), "layout": {},
                "args": ("ctx", "gate", "o_proj") + BG._MLP_NAMES, "src": tuple(("U12", i) for i in range(3)) + BG._MLP_SRC, "engine": "engine.py:178-180, 1203-1209"},
}
GROUP_SHAPE = {"M_GDN_B2c_s": V2, "M_GDN_B2c_r": V2, "M_ATT_A": V2, "M_ATT_B": V2 + CS_TAG}  # = mtp_v2_host.v2_shape(name) on on14
# static collectives per call = the decode value of the same kernel (v2_units docstring "Collectives per call"; U9: indexer.py:728-729)
MEMBER_COLLECTIVES = {**{u: BU.COLLECTIVES[u] for u in ("U2", "U3", "U7", "U8", "U12", "U13a")}, "U9": 0}


def group_collectives(name: str) -> int:
    return sum(MEMBER_COLLECTIVES[u] for u in GROUPS[name]["calls"])  # Engine.GroupKern static_per_call = sum over the calls (engine.py:807-808)


def _member_builder(unit: str, shape_name: str):
    def build():
        spec = _vu().UNITS[unit]
        return spec.build(BG._shape_named(spec, shape_name))

    return build


def _sealed_builder(unit: str, shape_name: str):
    """Sealed bf16_variants kernel at its sealed shape; a name with CS_TAG = the same Shape with conform_skip set (what engine.Kern builds, engine.py:411-416)."""

    def build():
        spec = _m("bf16_variants").UNITS[unit]
        cs = shape_name.endswith(CS_TAG)
        sh = BG._shape_named(spec, shape_name[:-len(CS_TAG)] if cs else shape_name)
        return spec.build(Shape(sh.name, {**sh.params, "conform_skip": True}) if cs else sh)

    return build


def _group_build(name: str):
    g = GROUPS[name]

    def build(shape: Shape):
        members = {k: _member_builder(*us) for k, us in g["members"].items()} | {k: _sealed_builder(*us) for k, us in g["layout"].items()}
        return BG.GroupBuild(members, g["body"], g["src"], g["calls"])

    return build


# ====================================================================================================== group inputs / references (runner golden mode)
make_inputs_gdn_b2c = BG._make_mlp_group("M_GDN_B")  # group order _GDN_ARGS: core [2, 32, 128], z, norm_w, o_proj, h, inj, mlp-HC weights, U13a weights
reference_gdn_b2c = BG._reference_mlp_group("M_GDN_B")


def router_gaps(name: str, inputs) -> list[float]:
    """Reference router gap (8th - 9th logit of x2) of every row (BG.router_gaps); rows at or under batch_units.ROUTER_GAP_BAND are recorded, not judged."""
    return BG.router_gaps("M_ATT_B" if name == "M_ATT_B" else "M_GDN_B", inputs)


def make_inputs_att_a(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
    """Group order (GROUPS['M_ATT_A']['args']): h [2, 8192] = golden stream rows of the shape, attn-HC weights, U8 arguments 1..8 (weights of the layer, rope table,
    position_ids [3, 2] = the two positions, seeded foreign k / v caches [32769, 1, 2, 256], kv_scatter_index [1, 2] = position + 1), U9 arguments 1..10 of
    VU.make_inputs_u9 on the same rows. The kernel's x = U2(h); VU.make_inputs_u9 derives its HF values from the HF attn-HC output of the same stream
    (indexer._golden_capture), so they are the expected U9 results."""
    if golden is None:
        raise ValueError("M_ATT_A V2: golden inputs only (--layer 3 --golden --input-set L0); the synthetic U9 call at T=2 does not end a group")
    torch = BG._torch()
    VU, H = _vu(), _m("hc")
    rows = tuple(int(r) for r in shape.params["rows"])
    if rows != (V2_P0_IX, V2_P0_IX + 1):
        raise ValueError(f"M_ATT_A {shape.name}: rows {rows} != the U9 golden call rows {(V2_P0_IX, V2_P0_IX + 1)}")
    tg = BU._golden_len(golden)
    if rows[-1] >= tg:
        raise ValueError(f"M_ATT_A {shape.name}: golden has {tg} rows, rows {rows} (input set L0)")
    u9 = VU.make_inputs_u9(BG._shape_named(VU.UNITS["U9"], V2), layer_state, golden)
    if int(u9.reference_extra["p0"]) != rows[0]:
        raise ValueError(f"M_ATT_A {shape.name}: U9 golden call starts at {u9.reference_extra['p0']}, rows {rows}")
    u8 = VU.make_inputs_u8(BG._shape_named(VU.UNITS["U8"], V2), layer_state, None, seed)  # weights, rope table, caches; x / positions of its own rows are not used
    h = H._golden_layer_stream(golden, tg)[list(rows)].to(torch.bfloat16).contiguous()
    aw = BG._hc_args(H._hc_weights(layer_state, H.ATTN_HC, True))
    pos = torch.tensor(rows, dtype=torch.int32)
    slots = pos + 1
    return KernelInputs((h, *aw, u8[1], u8[2], u8[3], u8[4], pos.reshape(1, T).expand(3, T).contiguous(), u8[6], u8[7], slots.reshape(1, T).contiguous(), *u9[1:11]),
                        reference_extra={"input_source": "golden", "rows": rows, "kv_slots": slots.tolist(), "u9": u9.reference_extra})


def reference_att_a(shape: Shape, inputs) -> dict:
    torch = BG._torch()
    ex = getattr(inputs, "reference_extra", None)
    if not ex or "u9" not in ex:
        raise RuntimeError("reference_att_a: inputs must be the KernelInputs returned by make_inputs_att_a")
    HU = _m("hc").UNITS
    xs, injs = [], []
    for b in range(T):
        r = BG._ref_one(HU["U2"], (inputs[0][b:b + 1], *inputs[1:5]))
        xs.append(r["out0"].reshape(1, HIDDEN).to(torch.bfloat16))
        injs.append(r["out1"].reshape(1, HC_COUNT).to(torch.bfloat16))
    x = torch.cat(xs, 0)
    r8 = BU.reference_u8b(Shape(shape.name, {"T": T}), KernelInputs((x, *inputs[5:13])))
    VU = _vu()
    with torch.no_grad():
        r9 = BU._flatten(VU.UNITS["U9"].reference(BG._shape_named(VU.UNITS["U9"], V2), KernelInputs((x, *inputs[13:23]), reference_extra=ex["u9"])))
    return {"out0": torch.cat(injs, 0).contiguous(), "out1": r8["out0"], "out2": r8["out1"], "out3": r9["out0"],
            "mut__k_cache": r8["mut__k_cache"], "mut__v_cache": r8["mut__v_cache"], "mut__tail_k": r9["mut__tail_k"], "mut__ck_cache": r9["mut__ck_cache"]}


# ====================================================================================================== runner tables / UNITS
RUNNER_KIND = dict.fromkeys(GROUPS, "group")
MUT_ARGS = {"M_ATT_A": {"k_cache": 10, "v_cache": 11, "tail_k": 21, "ck_cache": 22}}  # member parameter names (bf16_variants.py:302-303 U8, indexer.py:251-252 U9)
G2_ARGS = {  # golden G2 run: layer / input set of the B2 group runs (BG.G2_ARGS); M_ATT_A on L0 (the U9 golden rows)
    "M_GDN_B2c_s": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "M_GDN_B2c_r": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "M_ATT_A": {"layer": "3", "golden_kind": "layer", "input_set": "L0", "state_prefix": "", "layer_type": None},
    "M_ATT_B": {"layer": "3", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
}
_SRC = ("handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md section 4 (new groups / group shapes)", "handoff/serving/task172/PREREG_slice1.md section 2 table E")
_TOL = {"M_GDN_B2c_s": BU._HC_TOL, "M_GDN_B2c_r": BU._HC_TOL, "M_ATT_B": BU._HC_TOL, "M_ATT_A": BU._HC_TOL + BU.TOL_KEYS["U8"]}
_IO = {"M_GDN_B2c_s": (make_inputs_gdn_b2c, reference_gdn_b2c), "M_GDN_B2c_r": (make_inputs_gdn_b2c, reference_gdn_b2c),
       "M_ATT_A": (make_inputs_att_a, reference_att_a), "M_ATT_B": (BG._make_mlp_group("M_ATT_B"), BG._reference_mlp_group("M_ATT_B"))}


def _group_shape(name: str) -> Shape:
    base = {"T": T, "B": T, "chips": BU.NUM_CHIPS}
    if name == "M_ATT_A":
        return Shape(GROUP_SHAPE[name], {**base, "rows": (V2_P0_IX, V2_P0_IX + 1), "Nb": NB, "Re": BU.RE})
    return Shape(GROUP_SHAPE[name], {**base, "rows": V2_ROWS, **({"conform_skip": True} if name == "M_ATT_B" else {})})


def _group_spec(name: str) -> UnitSpec:
    g, shape, n = GROUPS[name], _group_shape(name), group_collectives(name)
    members = " ".join(f"{u}:{g['members'][u][1]}" for u in g["calls"])
    return UnitSpec(unit=name, kind="N", shapes=(shape,), build=_group_build(name), make_inputs=_IO[name][0], reference=_IO[name][1], tol_keys=_TOL[name],
                    collectives_per_call=n, collectives_by_shape={shape.name: n},
                    weight_layout_notes=f"one single_program of [{members}] ({g['engine']}); operands placed in the layout of their consuming member argument"
                                        + ".",
                    sources=(g["engine"],) + _SRC)


UNITS: dict[str, UnitSpec] = {name: _group_spec(name) for name in GROUPS}
