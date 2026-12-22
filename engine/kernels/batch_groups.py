"""TASK-107 batched decode (DEC-090 alternative A, B in {2, 4}): the on14 merged decode groups at T=B on the request-state pool, and the staging -> pool migration
kernels (DEC-090 sections 1-3; structure of kernels/batch_units.py and kernels/indexer_batch.py). No kernel code is copied: group members are the batch_units /
indexer_batch builds, migration kernels are kernels/migrate_batch.py.

Groups (T105_MERGE_*, on in on14 = handoff/serving/task107/on14.env): ONE furiosa program per group built like Engine.GroupKern (engine.py:789-843): every member kernel
``furiosa.torch.kernel(built)`` (engine.py:442), the body ``lambda *t: fn(mods, *t)`` compiled with ``furiosa.torch.compile(..., single_program=True)`` (engine.py:827-829);
every group operand sits in the DRAM layout of the member argument that consumes it (residents placed by that member's Kern.resident, engine.py:990-992, 1036-1052;
U7 core / U12 gate conformed by that member's Kern._arg, engine.py:1168-1170, 1206-1208). Bodies = engine.py:158-180 with (1, n) -> (B, n):
  M_GDN_B  [U7 U3 U2 U13a U3]            engine.py:165-167, called at :1171 (on14: U7 is not a CS site, so the plain group, engine.py:67, 341)
  M_ATT_A  [U2 U8 U9b]                   engine.py:170-175, called at :1189-1190; U8 at Nb = B*32769 (batch_units U8), U9 -> U9b (indexer_batch, pool indices)
  M_ATT_B~cs [U12~cs U3 U2 U13a U3]      engine.py:178-180, called at :1209; on14 site U12:decode -> the ~cs group (engine.py:341, CS_GROUP_UNIT :67)
Shapes: M_GDN_B / M_ATT_B rows = batch_units.S0_ROWS as anchors (golden S0, the B=1 G2 input of U7 / U12 / U13a): the golden rows are batch_units.gap_rows of the
anchors over the per-position router gap of x2 (batch_units docstring "MoE rows"); M_ATT_A rows = batch_units.L0_ROWS (= indexer_batch.POOL_ROWS: a dense
and sparse rows, *_swap = reversed rows, golden L0).
Reference (KN-002): row b = the composition of the B=1 per-row references of the members (HF on that row alone), each intermediate cast to bf16 (the kernel interfaces):
  M_GDN_B / M_ATT_B  blk = U7 / U12 reference -> h2 = U3 ref(h, inj, blk) -> x2, inj2 = U2 ref(h2) -> mlp = U13a ref(x2) (HF MoE block) -> out = U3 ref(h2, inj2, mlp).
  M_ATT_A  x, inj = U2 ref(h); U8 part = batch_units.reference_u8b with x; U9b part = indexer_batch.reference_u9b on HF indexer captures recomputed per row from the row's
           sequence with its current token replaced by x (indexer.hf_indexer_run, causal: positions < p keep the state the inputs were built from).
Judge (judge_g2_batch.judge_rows, row_rule here): per output and per row. Group outputs that end a layer (M_GDN_B, M_ATT_B) use the hc_out tolerance of the layer type
(batch_units._HC_TOL, as U2 / U3); rows whose reference router gap (8th - 9th logit of x2) <= 0.0625 are recorded, not judged (tol p3_op.router band, as batch_units U13a);
golden rows are chosen above the band, so only a synthetic draw could be excluded.
M_ATT_A: inj by the HC tolerance, q / gate and the KV pools by the U8 rules (own slot numeric, every other slot bit-identical), qi + ck / tail pools by judge_u9b.

Migration (DEC-090 section 2; one call per attention layer for MIG_KV / MIG_CK, one call for MIG_GDN): shapes ``B{B}_r{b}`` for the first and the last row b (R-B6). Inputs
seeded: staging = this request, pool = foreign content of earlier requests. Reference = the input pool with region b replaced by the staging rows (host torch copy).
Judge (R-B6): region b bit-identical to staging, every other region's sha256 unchanged (and GDN slot 0), whole pool == reference, out0 == first destination row.
[미확인] (no NPU run): group compile / RSS (one single_program with U13a), the group G2 runner (run_group_unit.py) placement vs the engine's operand layouts for
operands that come from another program (h, inj: the previous group's output layout in the engine, the consumer's layout here).
"""
from __future__ import annotations

import hashlib
import inspect
import os
import sys
from types import SimpleNamespace
from typing import Callable, NamedTuple

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import KernelInputs, Shape, UnitSpec, load_kernel_module  # noqa: E402  (kernels/spec.py; no furiosa import)

BU = load_kernel_module("batch_units", _KERNELS_DIR)  # no furiosa import at module level

NUM_CHIPS = BU.NUM_CHIPS
R = BU.REGION_SLOTS  # 32769 KV slots per region
GCAP = 8192
GC = GCAP + 1  # ck rows per region
GROUP = 4  # tail rows per region
MS = 95  # staging GDN slots (engine/state.py:28)
GDN_LAYERS = BU.GDN_LAYERS
HIDDEN, HC_COUNT, HC_WIDTH = 2048, 4, 8192
ROUTER_GAP_BAND = BU.ROUTER_GAP_BAND
MOE_KEYS = ("moe.router_weight", "moe.expert_up_weight", "moe.expert_up_scale", "moe.expert_gate_weight", "moe.expert_gate_scale", "moe.expert_down_weight",
            "moe.expert_down_scale", "moe.shared_expert_gate_weight", "moe.shared_expert_up_weight", "moe.shared_expert_gate_proj_weight",
            "moe.shared_expert_down_weight")  # U13a argument order 1..11 (bf16_variants.make_inputs_u13, engine.py:904 MOE_KEYS)


def _m(name: str):
    return load_kernel_module(name, _KERNELS_DIR)


def _torch():
    import torch

    return torch


def _rows(shape: Shape) -> tuple:
    return tuple(int(p) for p in shape.params["rows"])


def fit(t, shape):
    """engine.py:146-149: reshape only when the shape differs (simulator outputs may carry the chip-split form)."""
    shape = tuple(shape)
    return t if tuple(t.shape) == shape else t.reshape(shape)


# ====================================================================================================== group bodies (engine.py:158-180 at T = B)
def _mlp_b(m, B, h, inj, blk, hn, hd, hu, hi, moe_w):
    h2 = fit(m["U3"](h, inj, blk), (B, HC_WIDTH))
    x2, inj2 = m["U2"](h2, hn, hd, hu, hi)
    moe = m["U13a"](fit(x2, (B, HIDDEN)), *moe_w)
    return fit(m["U3"](h2, fit(inj2, (B, HC_COUNT)), fit(moe[0], (B, HIDDEN))), (B, HC_WIDTH))


def body_gdn_b(B: int):
    def _grp_gdn_b(m, core, z, norm_w, o_proj, h, inj, hn, hd, hu, hi, *moe_w):
        blk = m["U7"](core, z, norm_w, o_proj)
        return _mlp_b(m, B, h, inj, fit(blk, (B, HIDDEN)), hn, hd, hu, hi, moe_w)

    return _grp_gdn_b


def body_attn_a(B: int):
    def _grp_attn_a(m, h, an, ad, au, ai, qkv, qn, kn, rope, pos3, kc, vc, slots, iw1, iw2, iw3, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail, ck):
        x, inj = m["U2"](h, an, ad, au, ai)
        x = fit(x, (B, HIDDEN))
        q, gate = m["U8"](x, qkv, qn, kn, rope, pos3, kc, vc, slots)
        qi = m["U9b"](x, iw1, iw2, iw3, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail, ck)  # updates tail / ck pools in place
        return fit(inj, (B, HC_COUNT)), fit(q, (B, 4096)), fit(gate, (B, 4096)), qi

    return _grp_attn_a


def body_attn_b(B: int):
    def _grp_attn_b(m, ctx, gate, o_proj, h, inj, hn, hd, hu, hi, *moe_w):
        blk = m["U12"](ctx, gate, o_proj)
        return _mlp_b(m, B, h, inj, fit(blk, (B, HIDDEN)), hn, hd, hu, hi, moe_w)

    return _grp_attn_b


# group argument -> (member unit, member argument index) whose DRAM layout it is placed in (the consumer, as the engine's residents / conforms)
_MOE_NAMES = tuple(k.split(".", 1)[1] for k in MOE_KEYS)
_MLP_NAMES = ("h", "inj", "hc_norm", "hc_down", "hc_up", "hc_inject") + _MOE_NAMES
_MLP_SRC = (("U3", 0), ("U3", 1), ("U2", 1), ("U2", 2), ("U2", 3), ("U2", 4)) + tuple(("U13a", 1 + i) for i in range(len(MOE_KEYS)))
GROUPS = {
    "M_GDN_B": {"body": body_gdn_b, "calls": ("U7", "U3", "U2", "U13a", "U3"), "engine": "engine.py:165-167, 1171",
                "args": ("core", "z", "norm_w", "o_proj") + _MLP_NAMES, "src": tuple(("U7", i) for i in range(4)) + _MLP_SRC},
    "M_ATT_A": {"body": body_attn_a, "calls": ("U2", "U8", "U9b"), "engine": "engine.py:170-175, 1189-1190",
                "args": ("h", "an", "ad", "au", "ai", "qkv", "qn", "kn", "rope", "pos3", "kc", "vc", "slots", "iw_qk", "iw_qn", "iw_kn", "rope_q", "rope_g",
                         "slot_idx", "group_idx", "tail_idx", "tail", "ck"),
                "src": tuple(("U2", i) for i in range(5)) + tuple(("U8", i) for i in range(1, 9)) + tuple(("U9b", i) for i in range(1, 11))},
    "M_ATT_B": {"body": body_attn_b, "calls": ("U12", "U3", "U2", "U13a", "U3"), "engine": "engine.py:178-180, 1209",
                "args": ("ctx", "gate", "o_proj") + _MLP_NAMES, "src": tuple(("U12", i) for i in range(3)) + _MLP_SRC},
}
MEMBER_ARITY = {"U2": 5, "U3": 3, "U7": 4, "U12": 3, "U13a": 12, "U8": 9, "U9b": 11}  # kernel argument counts (make_inputs order of each B=1 / batch unit)
MEMBER_COLLECTIVES = {**BU.COLLECTIVES, "U9b": 0}  # B=1 decode values; U9b 0 (indexer_batch UNITS)


class GroupBuild(NamedTuple):
    members: dict  # member unit -> () -> built tcl kernel (furiosa imported only when called)
    fn: Callable  # fn(mods, *group_args), mods: member unit -> furiosa kernel module
    arg_src: tuple  # per group argument (member unit, member argument index)
    calls: tuple  # member units in call order (U3 twice in the MLP groups)


def _shape_named(spec: UnitSpec, name: str) -> Shape:
    return next(s for s in spec.shapes if s.name == name)


def _member_builder(unit: str, shape_name: str):
    if unit == "U9b":
        return lambda: _m("indexer_batch").UNITS["U9b"].build(_shape_named(_m("indexer_batch").UNITS["U9b"], shape_name))
    spec = BU.UNITS[unit]
    return lambda: spec.build(_shape_named(spec, shape_name))


def _member_shape_name(unit: str, B: int) -> str:
    return f"B{B}~cs" if unit == "U12" else f"B{B}"  # on14: U12 is the conform_skip variant (batch_units U12 shapes B*~cs); every other member plain


def _group_build(unit: str):
    g = GROUPS[unit]

    def build(shape: Shape) -> GroupBuild:
        B = int(shape.params["B"])
        members = {u: _member_builder(u, _member_shape_name(u, B)) for u in dict.fromkeys(g["calls"])}
        return GroupBuild(members, g["body"](B), g["src"], g["calls"])

    return build


def group_arity(unit: str) -> int:
    """Positional group arguments of the body (fixed parameters after `m` + the 11 MoE weights of a *moe_w body)."""
    sig = inspect.signature(GROUPS[unit]["body"](1))
    ps = list(sig.parameters.values())[1:]
    fixed = sum(p.kind == p.POSITIONAL_OR_KEYWORD for p in ps)
    return fixed + (len(MOE_KEYS) if any(p.kind == p.VAR_POSITIONAL for p in ps) else 0)


# ====================================================================================================== group inputs
_SYN_MOE: dict = {}


def _moe_weights(layer_state, seed: int) -> tuple:
    """U13a weights in kernel order: the layer's sdk_layout arrays, or the seeded synthetic set (built once per seed: 256 experts)."""
    BV = _m("bf16_variants")
    if layer_state is None:
        if seed not in _SYN_MOE:
            _SYN_MOE[seed] = BV._weights("moe", None, seed)
        w = _SYN_MOE[seed]
    else:
        w = layer_state
    return tuple(BV._host(w[k], k) for k in MOE_KEYS)


def _hc_args(w: dict) -> tuple:
    return (w["norm"].reshape(HC_COUNT, HIDDEN).contiguous(), w["down"], w["up"], w["inject"])


def _check_golden_rows(unit: str, shape: Shape, golden) -> int:
    tg = BU._golden_len(golden)
    if max(_rows(shape)) >= tg:
        raise ValueError(f"{unit} {shape.name}: golden has {tg} rows, rows {_rows(shape)}")
    return tg


def _head_inputs(unit: str, shape: Shape, layer_state, golden, seed: int) -> tuple:
    """U7 (core, z, norm_w, o_proj) or U12 (weighted_v, gate, o_proj) rows: golden = bf16_variants make_inputs over the whole golden sequence (_derive_golden: HF
    GatedDeltaNet / HF attention with the golden selection), rows selected; synthetic = the B=1 make_inputs at T=B."""
    BV = _m("bf16_variants")
    make = BV.make_inputs_u7 if unit == "M_GDN_B" else BV.make_inputs_u12
    n_act = 2
    rows = list(_rows(shape))
    if golden is None:
        return tuple(make(Shape("syn", {"T": len(rows)}), None, None, seed))
    tg = _check_golden_rows(unit, shape, golden)
    full = make(Shape("all", {"T": tg}), layer_state, golden, seed)
    return tuple(t[rows].contiguous() if i < n_act else t for i, t in enumerate(full))


def _ref_one(spec: UnitSpec, inputs: tuple, **kw) -> dict:
    torch = _torch()
    with torch.no_grad():
        return BU._flatten(spec.reference(Shape("row", {"T": 1}), inputs, **kw))


def _head_blk(unit: str, head: tuple):
    """Per-row block output [B, 2048] bf16: U7 / U12 B=1 reference on each row alone."""
    torch = _torch()
    BVU = _m("bf16_variants").UNITS
    spec = BVU["U7"] if unit == "M_GDN_B" else BVU["U12"]
    n_act = 2
    out = []
    for b in range(head[0].shape[0]):
        ri = tuple(t[b:b + 1].contiguous() if i < n_act else t for i, t in enumerate(head))
        out.append(_ref_one(spec, ri)["out0"].reshape(1, HIDDEN).to(torch.bfloat16))
    return torch.cat(out, 0)


def _mlp_head_row(h, inj, blk, mlp: tuple):
    """h2 = U3 ref(h, inj, blk); x2, inj2 = U2 ref(h2) for ONE row (hc.py reference_u3 / reference_u2)."""
    torch = _torch()
    HU = _m("hc").UNITS
    h2 = _ref_one(HU["U3"], (h, inj, blk))["out0"].reshape(1, HC_WIDTH).to(torch.bfloat16)
    r = _ref_one(HU["U2"], (h2, *mlp))
    return h2, r["out0"].reshape(1, HIDDEN).to(torch.bfloat16), r["out1"].reshape(1, HC_COUNT).to(torch.bfloat16)


def _router_gap(x2, router_w) -> float:
    return float(_m("bf16_variants").router_gap_u13(Shape("gap", {"T": 1}), (x2, router_w))[0])


def _split_mlp_group(unit: str, inputs) -> tuple:
    n = 4 if unit == "M_GDN_B" else 3
    return inputs[:n], inputs[n], inputs[n + 1], tuple(inputs[n + 2:n + 6]), tuple(inputs[n + 6:])


def _make_mlp_group(unit: str):
    def make_inputs(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
        """Group order (GROUPS[unit]['args']): block head (U7: core, z [B,32,128], norm_w, o_proj | U12: weighted_v, gate [B,4096], o_proj), h [B,8192] (stream entering
        the layer), inj [B,4] (attn-HC inject coefficients), mlp-HC weights (norm [4,2048], down, up, inject), U13a weights. Golden: every golden position is built
        (head = _head_inputs over all rows, h = golden layer stream, inj = HF attn GatedResidual of h, hc.reference_u2), then the rows are batch_units.gap_rows of the
        shape's anchor positions over the per-position router gap of x2 (router_gaps' definition, per row as row_rule), so every golden row is judged. Synthetic:
        seeded; a row whose reference router gap is inside the band gets a new h row (as bf16_variants.ensure_router_gap), so every synthetic row is judged."""
        torch = _torch()
        H, BV = _m("hc"), _m("bf16_variants")
        rows = _rows(shape)
        B = len(rows)
        if B != int(shape.params["B"]) or B != int(shape.params["T"]):
            raise ValueError(f"{unit} {shape.name}: B / T != rows")
        moe = _moe_weights(layer_state, seed)
        extra = {"rows": rows}
        if golden is not None:
            tg = _check_golden_rows(unit, shape, golden)
            head_all = _head_inputs(unit, Shape(f"{shape.name}_all", {**shape.params, "rows": tuple(range(tg))}), layer_state, golden, seed)
            h_all = H._golden_layer_stream(golden, tg).contiguous()
            _, inj_all = H.reference_u2(None, (h_all, *_hc_args(H._hc_weights(layer_state, H.ATTN_HC, True))))
            inj_all = inj_all.to(torch.bfloat16)
            mlp = _hc_args(H._hc_weights(layer_state, H.MLP_HC, True))
            blk_all = _head_blk(unit, head_all)
            gaps = [_router_gap(_mlp_head_row(h_all[q:q + 1], inj_all[q:q + 1], blk_all[q:q + 1], mlp)[1], moe[0]) for q in range(tg)]
            sel = list(BU.gap_rows(rows, gaps))
            head = tuple(t[sel].contiguous() if i < 2 else t for i, t in enumerate(head_all))
            h, inj = h_all[sel], inj_all[sel]
            extra.update(rows=tuple(sel), anchor_rows=rows, router_gap=[gaps[q] for q in sel], golden_rows=tg)
            src = "golden"
        else:
            head = _head_inputs(unit, shape, layer_state, None, seed)
            g = BV._gen(seed + 77)
            h = H._synthetic_stream(g, B)
            inj = (2.0 * torch.sigmoid(torch.randn(B, HC_COUNT, generator=g))).to(torch.bfloat16)
            mlp = _hc_args(H._synthetic_weights(g, True))
            blk = _head_blk(unit, head)
            for b in range(B):
                for _ in range(64):
                    _, x2, _ = _mlp_head_row(h[b:b + 1], inj[b:b + 1], blk[b:b + 1], mlp)
                    if _router_gap(x2, moe[0]) > ROUTER_GAP_BAND:
                        break
                    h[b] = H._synthetic_stream(g, 1)[0]
                else:
                    raise RuntimeError(f"{unit} {shape.name}: no synthetic row {b} with a router gap above the band")
            src = "synthetic"
        return KernelInputs((*head, h.contiguous(), inj.to(torch.bfloat16).contiguous(), *mlp, *moe), reference_extra={"input_source": src, **extra})

    return make_inputs


def _reference_mlp_group(unit: str):
    def reference(shape: Shape, inputs) -> dict:
        torch = _torch()
        BV = _m("bf16_variants")
        head, h, inj, mlp, moe = _split_mlp_group(unit, inputs)
        blk = _head_blk(unit, head)
        hf = SimpleNamespace(mlp=BV._hf_moe(BV._moe_state_from_inputs((None, *moe))))  # one HF MoE block for every row (bf16_variants.py:1659-1670)
        out = []
        for b in range(h.shape[0]):
            h2, x2, inj2 = _mlp_head_row(h[b:b + 1], inj[b:b + 1], blk[b:b + 1], mlp)
            mo = _ref_one(BV.UNITS["U13a"], (x2, *moe), hf_layer=hf)["out0"].reshape(1, HIDDEN).to(torch.bfloat16)
            out.append(_ref_one(_m("hc").UNITS["U3"], (h2, inj2, mo))["out0"].reshape(1, HC_WIDTH))
        return {"out0": torch.cat(out, 0).contiguous()}

    return reference


def router_gaps(unit: str, inputs) -> list[float]:
    head, h, inj, mlp, moe = _split_mlp_group(unit, inputs)
    blk = _head_blk(unit, head)
    return [_router_gap(_mlp_head_row(h[b:b + 1], inj[b:b + 1], blk[b:b + 1], mlp)[1], moe[0]) for b in range(h.shape[0])]


# M_ATT_A ----------------------------------------------------------------------------------------------
def _u8_shape(shape: Shape) -> Shape:
    B = len(_rows(shape))
    return Shape(shape.name, {"T": B, "chips": NUM_CHIPS, "Nb": B * R, "Re": BU.RE, "rows": _rows(shape)})


def _u9_shape(shape: Shape) -> Shape:
    B = len(_rows(shape))
    return Shape(shape.name, {"B": B, "rows": _rows(shape), "Gcap": GCAP, "Nb": B * R})  # = indexer_batch._pool_shape


def make_inputs_att_a(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
    """Group order (GROUPS['M_ATT_A']['args']): h [B,8192], attn-HC weights, U8 arguments 1..8 of batch_units.make_inputs_u8b (KV pools [B*32769,1,2,256] with foreign
    content, kv_scatter_index [1,B] = b*32769 + p + 1, position_ids [3,B]), U9b arguments 1..10 of indexer_batch.make_inputs_u9b (pools with each row's prefix state).
    The kernel's x = U2(h); the reference recomputes the U8 / U9b rows from it. Golden (--layer 3 --input-set L0): h = golden layer stream rows; the sequence prefix of
    row b is the HF attn-HC output of the golden stream (as indexer._golden_capture). Synthetic: h / HC weights seeded, row prefixes = indexer_batch._row_captures'."""
    torch = _torch()
    H, BV, IB = _m("hc"), _m("bf16_variants"), _m("indexer_batch")
    rows = _rows(shape)
    B = len(rows)
    if int(shape.params["Nb"]) != B * R:
        raise ValueError(f"M_ATT_A {shape.name}: Nb != B*32769")
    u8 = BU.make_inputs_u8b(_u8_shape(shape), layer_state, golden, seed)
    u9 = IB.make_inputs_u9b(_u9_shape(shape), layer_state, golden)
    if golden is not None:
        tg = _check_golden_rows("M_ATT_A", shape, golden)
        h_all = H._golden_layer_stream(golden, tg)
        aw = _hc_args(H._hc_weights(layer_state, H.ATTN_HC, True))
        x_all = H.reference_u2(None, (h_all.to(torch.bfloat16), *aw))[0].reshape(tg, HIDDEN).to(torch.bfloat16)
        prefixes = [x_all[:q] for q in rows]
        h, src = h_all[list(rows)].contiguous(), "golden"
    else:
        g = BV._gen(seed + 91)
        h = H._synthetic_stream(g, B)
        aw = _hc_args(H._synthetic_weights(g, True))
        prefixes = [torch.randn(q + 1, HIDDEN, generator=torch.Generator().manual_seed(7000 + q)).to(torch.bfloat16)[:q] for q in rows]  # indexer_batch.py:305
        src = "synthetic"
    pos = [{"p": r["p"], "g0": r["g0"], "r0": r["r0"], "done": r["done"]} for r in u9.reference_extra["rows"]]
    return KernelInputs((h, *aw, *u8[1:9], *u9[1:11]),
                        reference_extra={"input_source": src, "rows": rows, "x_prefix": prefixes, "ix_weights": u9.reference_extra["weights"], "u9b_pos": pos,
                                         "kv_slots": [int(s) for s in u8[8].reshape(-1)]})


def _u9b_row(c: dict, q: int) -> dict:
    """indexer_batch._row_captures row dict (indexer_batch.py:312-317) of position q from one HF indexer capture."""
    torch = _torch()
    g0, r0 = q // GROUP, q % GROUP
    return {"p": q, "g0": g0, "r0": r0, "done": r0 == GROUP - 1, "complete": (q + 1) // GROUP, "cos": c["cos"][q], "sin": c["sin"][q],
            "gcos": c["cos"][g0 * GROUP], "gsin": c["sin"][g0 * GROUP], "q_rot": c["q_rot"][q].to(torch.bfloat16),
            "k_rot": c["k_rot"][: (q + 1) // GROUP].to(torch.bfloat16), "raw_k": c["raw_k"][g0 * GROUP: q + 1].to(torch.bfloat16)}


def reference_att_a(shape: Shape, inputs) -> dict:
    torch = _torch()
    IB = _m("indexer_batch")
    ex = getattr(inputs, "reference_extra", None)
    if not ex or "x_prefix" not in ex:
        raise RuntimeError("reference_att_a: inputs must be the KernelInputs returned by make_inputs_att_a")
    rows = _rows(shape)
    HU = _m("hc").UNITS
    xs, injs = [], []
    for b in range(len(rows)):
        r = _ref_one(HU["U2"], (inputs[0][b:b + 1], *inputs[1:5]))
        xs.append(r["out0"].reshape(1, HIDDEN).to(torch.bfloat16))
        injs.append(r["out1"].reshape(1, HC_COUNT).to(torch.bfloat16))
    x = torch.cat(xs, 0)
    r8 = BU.reference_u8b(_u8_shape(shape), KernelInputs((x, *inputs[5:13])))
    w = ex["ix_weights"]
    qk_w = w["self_attn.indexer.index_qk_proj.weight"]
    cfg = IB._ix._hf_config(IB.KGROUPS * IB.GROUP)
    rows9 = []
    for b, q in enumerate(rows):
        seq = torch.cat([ex["x_prefix"][b], x[b:b + 1]], 0).to(torch.bfloat16)
        c = IB._ix.hf_indexer_run(cfg, w, seq)
        with torch.no_grad():
            c["raw_k"] = torch.nn.functional.linear(seq, qk_w)[:, IB.HQ * IB.DIX: IB.HN * IB.DIX].contiguous()
        rows9.append(_u9b_row(c, q))
    r9 = IB.reference_u9b(_u9_shape(shape), KernelInputs((x, *inputs[13:23]), reference_extra={"rows": rows9, "weights": w}))
    return {"out0": torch.cat(injs, 0).contiguous(), "out1": r8["out0"], "out2": r8["out1"], "out3": r9["out0"],
            "mut__k_cache": r8["mut__k_cache"], "mut__v_cache": r8["mut__v_cache"], "mut__tail_pool": r9["mut__tail_pool"], "mut__ck_pool": r9["mut__ck_pool"]}


# ====================================================================================================== migration (host side, no torch)
def _gdn_layers() -> list[int]:
    return [l for l in range(40) if (l + 1) % 4 != 0]  # engine/state.py:37-45 (attention layers (l + 1) % 4 == 0 skipped)


def mig_regions(unit: str, B: int) -> dict:
    """{pool runner key: (stage arg, pool arg, staging rows [lo, hi), [pool rows [lo, hi) of region b for b < B])} (DEC-090 section 1)."""
    if unit == "MIG_KV":
        reg = [(b * R, (b + 1) * R) for b in range(B)]
        return {"mut__k_pool": (0, 2, (0, R), reg), "mut__v_pool": (1, 3, (0, R), reg)}
    if unit == "MIG_CK":
        return {"mut__ck_pool": (0, 2, (0, GC), [(b * GC, (b + 1) * GC) for b in range(B)]),
                "mut__tail_pool": (1, 3, (0, GROUP), [(b * GROUP, (b + 1) * GROUP) for b in range(B)])}
    if unit == "MIG_GDN":
        reg = [(1 + GDN_LAYERS * b, 1 + GDN_LAYERS * (b + 1)) for b in range(B)]
        return {"mut__ssm_pool": (0, 2, (1, 1 + GDN_LAYERS), reg), "mut__conv_pool": (1, 3, (1, 1 + GDN_LAYERS), reg)}
    raise KeyError(unit)


def mig_indices(unit: str, B: int, b: int) -> dict:
    """Host index vectors (python lists) of one migration call into region b: KV dst b*32769 + s; ck dst b*8193 + g, tail dst 4b + j; GDN src = staging persistent
    slot 1 + ordinal (state.gdn_slot), dst = 1 + 30b + ordinal (batch_units.gdn_pool_slot), in layer order."""
    if not 0 <= b < B:
        raise ValueError(f"region {b} outside [0, {B})")
    if unit == "MIG_KV":
        return {"dst_index": [b * R + s for s in range(R)]}
    if unit == "MIG_CK":
        return {"ck_dst": [b * GC + g for g in range(GC)], "tail_dst": [b * GROUP + j for j in range(GROUP)]}
    if unit == "MIG_GDN":
        ls = _gdn_layers()
        return {"src_index": [1 + BU.gdn_ordinal(l) for l in ls], "dst_index": [BU.gdn_pool_slot(b, l, B) for l in ls]}
    raise KeyError(unit)


def _mig_shapes() -> tuple:
    return tuple(Shape(f"B{B}_r{b}", {"B": B, "b": b, "rows": (b,), "chips": NUM_CHIPS}) for B in BU.BATCH_SIZES for b in (0, B - 1))


def _make_mig(unit: str):
    def make_inputs(shape: Shape, layer_state, golden, seed: int = 4321) -> KernelInputs:
        """Seeded staging (this request) and pool (foreign content of earlier requests in every region, GDN slot 0 included) + the host index vectors of region b.
        Kernel order: MIG_KV (k_stage, v_stage, k_pool, v_pool, dst_index); MIG_CK (ck_stage, tail_stage, ck_pool, tail_pool, ck_dst, tail_dst);
        MIG_GDN (ssm_stage f32, conv_stage, ssm_pool f32, conv_pool, src_index, dst_index)."""
        if golden is not None:
            raise ValueError(f"{unit}: synthetic inputs only (a copy kernel)")
        torch = _torch()
        B, b = int(shape.params["B"]), int(shape.params["b"])
        gs, gp = torch.Generator().manual_seed(seed + 17 * b), torch.Generator().manual_seed(seed + 1000 + B)
        rnd = lambda g, *s, dt=torch.bfloat16: torch.randn(*s, generator=g).to(dt)  # noqa: E731
        idx = {k: torch.tensor(v, dtype=torch.int32) for k, v in mig_indices(unit, B, b).items()}
        if unit == "MIG_KV":
            t = (rnd(gs, R, 1, 2, 256), rnd(gs, R, 1, 2, 256), rnd(gp, B * R, 1, 2, 256), rnd(gp, B * R, 1, 2, 256), idx["dst_index"])
        elif unit == "MIG_CK":
            t = (rnd(gs, GC, 128), rnd(gs, GROUP, 128), rnd(gp, B * GC, 128), rnd(gp, B * GROUP, 128), idx["ck_dst"], idx["tail_dst"])
        else:
            mc = BU.gdn_pool_size(B)
            t = (rnd(gs, MS, 32, 128, 128, dt=torch.float32), rnd(gs, MS, 3, 8192), rnd(gp, mc, 32, 128, 128, dt=torch.float32), rnd(gp, mc, 3, 8192),
                 idx["src_index"], idx["dst_index"])
        return KernelInputs(t, reference_extra={"input_source": "synthetic", "rows": (b,), "region": b})

    return make_inputs


def _reference_mig(unit: str):
    def reference(shape: Shape, inputs) -> dict:
        """Input pools with region b replaced by the staging rows (ranges from mig_regions, not from the kernel's index inputs); out0 = first destination row."""
        torch = _torch()
        B, b = int(shape.params["B"]), int(shape.params["b"])
        out = {}
        first = None
        for key, (si, pi, (slo, shi), reg) in mig_regions(unit, B).items():
            lo, hi = reg[b]
            t = inputs[pi].clone()
            t[lo:hi] = inputs[si][slo:shi]
            out[key] = t
            first = lo if first is None else first
        out["out0"] = torch.tensor([first], dtype=torch.int32)
        return out

    return reference


def _build_mig(unit: str):
    name = {"MIG_KV": "build_kv", "MIG_CK": "build_ck", "MIG_GDN": "build_gdn"}[unit]
    return lambda shape: getattr(_m("migrate_batch"), name)(shape)


def region_sha(t, lo: int, hi: int) -> str:
    torch = _torch()
    return hashlib.sha256(t[lo:hi].contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


# ====================================================================================================== runner / judge tables
RUNNER_KIND = {"M_GDN_B": "group", "M_ATT_A": "group", "M_ATT_B": "group", "MIG_KV": "unit", "MIG_CK": "unit", "MIG_GDN": "unit"}
MUT_ARGS = {"M_ATT_A": {"k_cache": 10, "v_cache": 11, "tail_pool": 21, "ck_pool": 22},  # member parameter names (U8 k_cache / v_cache, U9b tail_pool / ck_pool)
            "MIG_KV": {"k_pool": 2, "v_pool": 3}, "MIG_CK": {"ck_pool": 2, "tail_pool": 3}, "MIG_GDN": {"ssm_pool": 2, "conv_pool": 3}}
G2_ARGS = {  # golden G2 run (runner arguments, run_g2_bu.sh via sim_batch_units.py --g2-shell); None = synthetic only
    "M_GDN_B": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "M_ATT_A": {"layer": "3", "golden_kind": "layer", "input_set": "L0", "state_prefix": "", "layer_type": None},
    "M_ATT_B": {"layer": "3", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "MIG_KV": None, "MIG_CK": None, "MIG_GDN": None,
}


def g2_layer_type(unit: str) -> str | None:
    a = G2_ARGS[unit]
    return None if a is None else (a["layer_type"] or BU.layer_type_of(a["layer"]))


def row_rule(unit: str, shape: Shape, inputs) -> dict:
    """judge_g2_batch rules. kind 'parts': outputs grouped by the member whose tolerance judges them (tol_keys resolved for the run's layer type), pools {runner key:
    (own slot of every row, numeric)} as batch_units, a 'u9b' part = judge_u9b on the U9b outputs / pools; excluded_rows = router-gap band rows (MLP groups).
    kind 'migration': R-B6 on every pool of mig_regions."""
    if unit in ("M_GDN_B", "M_ATT_B"):
        gaps = router_gaps(unit, inputs)
        return {"kind": "parts", "parts": [{"name": "layer_out", "keys": ["out0"], "tol_keys": BU._HC_TOL, "pools": {}}],
                "excluded_rows": [b for b, v in enumerate(gaps) if v <= ROUTER_GAP_BAND], "router_gap": gaps}
    if unit == "M_ATT_A":
        ex = inputs.reference_extra
        slots = list(ex["kv_slots"])
        return {"kind": "parts", "excluded_rows": [], "parts": [
            {"name": "hc_inj", "keys": ["out0"], "tol_keys": BU._HC_TOL, "pools": {}},
            {"name": "full_in", "keys": ["out1", "out2"], "tol_keys": BU.TOL_KEYS["U8"], "pools": {"mut__k_cache": (slots, "numeric"), "mut__v_cache": (slots, "numeric")}},
            {"name": "indexer", "u9b": {"out0": "out3", "mut__ck_pool": "mut__ck_pool", "mut__tail_pool": "mut__tail_pool"}, "tail_arg": 21, "ck_arg": 22,
             "rows": list(ex["u9b_pos"])}]}
    B, b = int(shape.params["B"]), int(shape.params["b"])
    return {"kind": "migration", "B": B, "b": b, "pools": mig_regions(unit, B), "first_dst": mig_regions(unit, B)[next(iter(mig_regions(unit, B)))][3][b][0]}


# ====================================================================================================== UNITS
def _group_shapes(unit: str) -> tuple:
    if unit == "M_ATT_A":
        return tuple(Shape(n, {"T": len(r), "B": len(r), "chips": NUM_CHIPS, "rows": r, "Nb": len(r) * R, "Re": BU.RE, "Gcap": GCAP}) for n, r in BU.L0_ROWS.items())
    cs = unit == "M_ATT_B"
    return tuple(Shape(f"{n}~cs" if cs else n, {"T": len(r), "B": len(r), "chips": NUM_CHIPS, "rows": r, **({"conform_skip": True} if cs else {})})
                 for n, r in BU.S0_ROWS.items())


def group_collectives(unit: str) -> int:
    return sum(MEMBER_COLLECTIVES[u] for u in GROUPS[unit]["calls"])  # Engine.GroupKern static_per_call = sum over the units tuple (engine.py:807-808)


_SRC = ("DEC-090 sections 1-3", "handoff/serving/task107/BATCH_DESIGN_DRAFT.md sections 1, 3, 6")
_GROUP_TOL = {"M_GDN_B": BU._HC_TOL, "M_ATT_B": BU._HC_TOL, "M_ATT_A": BU._HC_TOL + BU.TOL_KEYS["U8"]}  # M_ATT_A: union; the judge resolves each part separately


def _group_spec(unit: str, make, ref) -> UnitSpec:
    shapes = _group_shapes(unit)
    n = group_collectives(unit)
    g = GROUPS[unit]
    return UnitSpec(unit=unit, kind="N", shapes=shapes, build=_group_build(unit), make_inputs=make, reference=ref, tol_keys=_GROUP_TOL[unit], collectives_per_call=n,
                    collectives_by_shape={s.name: n for s in shapes},
                    weight_layout_notes=f"one single_program of [{' '.join(g['calls'])}] ({g['engine']}); operands placed in the layout of their consuming member argument.",
                    sources=(g["engine"],) + _SRC)


def _mig_spec(unit: str, notes: str, src: str) -> UnitSpec:
    shapes = _mig_shapes()
    return UnitSpec(unit=unit, kind="N", shapes=shapes, build=_build_mig(unit), make_inputs=_make_mig(unit), reference=_reference_mig(unit), tol_keys=(),
                    collectives_per_call=0, collectives_by_shape={s.name: 0 for s in shapes}, weight_layout_notes=notes, sources=(src, "DEC-090 section 2, R-B6"))


UNITS: dict[str, UnitSpec] = {
    "M_GDN_B": _group_spec("M_GDN_B", _make_mlp_group("M_GDN_B"), _reference_mlp_group("M_GDN_B")),
    "M_ATT_A": _group_spec("M_ATT_A", make_inputs_att_a, reference_att_a),
    "M_ATT_B": _group_spec("M_ATT_B", _make_mlp_group("M_ATT_B"), _reference_mlp_group("M_ATT_B")),
    "MIG_KV": _mig_spec("MIG_KV", "k/v staging bf16[32769,1,2,256] (U8 layout .shard(Hkv.o)) -> pool [B*32769,1,2,256] region b; dst_index i32[32769]; one call per attention layer.",
                        "kernels/migrate_batch.py kv_migrate"),
    "MIG_CK": _mig_spec("MIG_CK", "ck staging bf16[8193,128] / tail bf16[4,128] (U9 layouts) -> ck pool [B*8193,128] / tail pool [B*4,128] region b; one call per attention layer.",
                        "kernels/migrate_batch.py ck_tail_migrate"),
    "MIG_GDN": _mig_spec("MIG_GDN", "ssm f32[95,32,128,128] (.shard(Hv.o)) / conv bf16[95,3,8192] slots 1..30 -> pool [1+30B,...] slots 1+30b+ordinal; one call per request.",
                         "kernels/migrate_batch.py gdn_migrate"),
}
