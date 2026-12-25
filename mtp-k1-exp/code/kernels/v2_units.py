"""TASK-172 slice 1 (DEC-143 plan A): shape registrations of the V2 verify call (ONE sequence, two consecutive positions [t0 @ p0, d1 @ p0+1] as T=2;
design handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md section 4 table "new shapes"). Structure of kernels/batch_units.py (BU): one UnitSpec per unit, every kernel is a
sealed one re-bound at T=2 through its sealed builder; no kernel code is copied or written here.

Shape names = engine/mtp_v2_host.py v2_shape() on the on14 lever set (V2 / V2r there, CS_TAG engine.py:68): 'V2', 'V2~cs' for the on14 conform-skip sites (U12,
U11a; engine.py:59-68, T106_CS_SITES of on14), 'V2r' = the U7~cs kernel of variant r (v3 section 3). engine/mtp_v2_engine.py creates every Kern at load, so a name that differs fails there.

  token-wise (the BU spec re-bound: builder, make_inputs and reference are BU's, written for any shape with T rows = `rows` positions of one golden sequence, BU:199-281):
    U2 U3 (hc_pre / hc_post broadcast, hc.py:256-263), U15 (BU.build_u15b = hc_mixer_broadcast at T != 1, BU:219-221), U4 U7 U12 U13a U16 (bf16_variants.py:930-999,
    T < 129 -> the *_broadcast kernels, U13a T <= 4), R1 R2 (relayout.py:51-53, 88-90). U7 has 'V2' (plain, variant s) and 'V2r' (conform_skip -> lin_out_broadcast_bcore,
    bf16_variants.py:939-945); U12 'V2~cs' (full_out_broadcast_bgate, :960-966).
  U13a_inj  bf16_variants.build_u13a_inj at T=2 (:982-985): the golden-routing kernel of the P4 injection path (engine.py:1132-1134).
  U8   bf16_variants.build_u8 at T=2 with Nb = 32769, Re = 32769 (:948-957; the single-request cache, not the BU pool Nb = B*32769).
  U9   indexer.build_u9 with T=2, chips=1 -> indexer_qk_broadcast (indexer.py:359-363); window 8 rows / 2 groups as T=1 (window_geometry indexer.py:104-107).
  U10  indexer.build_u10 with T=2 (indexer.py:366-370).
  U11a attention.build with B=2, I=1, A=2056, Nb=32769, conform_skip (attention.py:77-88; B != 1 compiler-config branch, BU:26-32).
  U5   the sealed 'decode' spec (same Shape object and builder: the sealed program) with the gather != scatter operand values of the d1 call (make_inputs_u5_gs): the
       G2 "new usage" run of PREREG_slice1 section 2 group D, not a V2 shape. The engine never reads this entry (mtp_v2_engine.V2_UNITS; it calls rt.kern('U5', 'decode')).
  U5v  kernels/u5v.py gdn_decode_v2_hv_shard (TASK-172 plan B slice 1b, DEC-145, PREREG_U5V.md): the ONE new kernel of this module: both GDN steps of the V2 verify call in one
       program (operands = sealed U5 'decode' with [2] rows and scatter_index i32[2]). Shape 'V2' = n = 2, current slot = the persistent slot; 'V2p' = n = 2 role of the
       other slot as current; 'V2n1' / 'V2pn1' = n = 1 (scatter [cur, 0], row 1 = the next real row) and 'V2n1x' = n = 1 with an extreme-scale finite row 1: ONE compiled program,
       the shapes differ in make_inputs only (index values / row 1). 'V2fb1' / 'V2fb2' = the two retry builds of the kernel (u5v.py docstring). make_inputs_u5v / reference_u5v below;
       reference = the sealed U5 'decode' reference (sdk_units.reference_u5, HF) called twice in sequence: call 1 gathers the current slot and scatters it, call 2 gathers the current
       slot (after call 1) and scatters scatter_index[1].
  U14 (called twice) keeps the sealed 'decode' spec of kernels/ple.py: no entry here.
Collectives per call = the decode value of the same kernel (BU.COLLECTIVES; U8 / U9 / U10 / U11a 0, U13a_inj 1: bf16_variants.py:1774, 1843, indexer.py:728-729, 740, attention.py:228).

make_inputs / reference of the runner's golden mode (handoff/serving/task172/run_g2_v2.sh; shapes and builders are untouched by them):
  U11a      sealed base: mode 'sparse' = B consecutive golden rows from `row0`, one batch entry each, one KV region (attention.py:178-185).
  U13a_inj  sealed base at T=2: the first 2 golden rows with their golden routing (bf16_variants.py:1375-1384 select_rows, 1690-1717).
  U8        make_inputs_u8 below; the sealed default at T != 1 is the prefill chunk-0 form (positions 0..T-1, kv slot = position, zero caches, bf16_variants.py:1544-1565),
            not two decode positions of one request. Reference = BU.reference_u8b (B=1 HF reference per row, KN-002).
  U9 / U10  make_inputs_u9 / make_inputs_u10 below; the sealed golden call at T=2 raises (rows [0, 2) do not end a group, indexer.py:512-513). Rows [V2_P0_IX,
            V2_P0_IX + 2) of the golden sequence (input set L0), which end a group, so the HF compressed key of that group is the exact expected ck row. References =
            the sealed runner references on the HF values carried in reference_extra (indexer.py:600-611, 653-684).
[unverified] no run was made with these shapes or functions (simulator or NPU); the G2 golden mode at T=2 is not exercised by slice 1 G1.

Import: after engine.Runtime (the kernel modules import furiosa.tcl; engine.py:192-197 refuses a process that imported furiosa before its profile check), from the kernels
directory of the code root (spec.load_kernel_module: one module copy per kernel).
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import KernelInputs, Shape, UnitSpec, load_kernel_module  # noqa: E402  (kernels/spec.py)

BU = load_kernel_module("batch_units", _KERNELS_DIR)
BV = load_kernel_module("bf16_variants", _KERNELS_DIR)
IX = load_kernel_module("indexer", _KERNELS_DIR)
AT = load_kernel_module("attention", _KERNELS_DIR)
SU = load_kernel_module("sdk_units", _KERNELS_DIR)
U5V = load_kernel_module("u5v", _KERNELS_DIR)

T = 2
V2, V2R, CS_TAG = "V2", "V2r", "~cs"  # = mtp_v2_host.V2 / V2R, engine.CS_TAG
NB = BU.REGION_SLOTS  # 32769 KV slots of the single request (state.NB)
V2_ROWS = (96, 97)  # golden rows of the runner's golden mode: S0 p0 = 96 (PREREG_slice1 section 1, dense positions)
V2_P0_IX = 4098  # U9 / U10 golden call: L0 rows 4098, 4099 (r0 = 2, completes group 1024; sparse, 1024 complete groups > K 512; PREREG_slice1 section 1 p0 4096..4099)
GDN_PARTNER_OFFSET = 30  # partner slot - persistent slot of a GDN layer: (GDN_TEMP0 31 + ordinal) - (1 + ordinal), state.py:29, 48; mtp_v2_host.GdnRoles
_SRC = ("handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md section 4 (V2 shapes)", "handoff/serving/task172/PREREG_slice1.md section 2 table B")


def _tokenwise_shape(unit: str, name: str, **extra) -> Shape:
    return Shape(name, {"T": T, "chips": BU.NUM_CHIPS, "rows": V2_ROWS, **BU.TOKENWISE[unit][3], **extra})


def _rebind(spec: UnitSpec, shapes: tuple, collectives: int, **functions) -> UnitSpec:
    return replace(spec, shapes=shapes, collectives_per_call=collectives, collectives_by_shape={s.name: collectives for s in shapes}, sources=spec.sources + _SRC,
                   **functions)


def make_inputs_u8(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
    """Kernel order of bf16_variants.make_inputs_u8, as BU.make_inputs_u8b with ONE region: x [2, 2048] = HF attn-HC mixed output of the golden rows V2_ROWS (synthetic:
    seeded rows), position_ids [3, 2] = the two positions, kv_scatter_index [1, 2] = position + 1 (state.py:24; the n=2 `kv_scatter` of mtp_v2_host.host_indices_v2),
    k / v cache [32769, 1, 2, 256] with seeded foreign content that the scatter must keep."""
    import torch

    n, nb, re_rows = int(shape.params["T"]), int(shape.params["Nb"]), int(shape.params["Re"])
    rows = V2_ROWS
    if golden is not None:
        tg = BU._golden_len(golden)
        if max(rows) >= tg:
            raise ValueError(f"U8 {shape.name}: golden has {tg} rows, rows {rows}")
        full = BV.make_inputs_u8(Shape("all", {"T": tg, "chips": BU.NUM_CHIPS, "Nb": 1, "Re": re_rows}), layer_state, golden, seed)
        x, src = full[0][list(rows)].contiguous(), "golden"
    else:
        full = BV.make_inputs_u8(Shape("syn", {"T": n, "chips": BU.NUM_CHIPS, "Nb": 1, "Re": re_rows}), layer_state, None, seed)
        x, src = full[0], "synthetic"
    pos = torch.tensor(rows, dtype=torch.int32)
    gf = BV._gen(seed + 808)
    kc = BV._randn(gf, nb, 1, BU.HKV, BU.DH)
    vc = BV._randn(gf, nb, 1, BU.HKV, BU.DH)
    slots = pos + 1
    return KernelInputs((x, full[1], full[2], full[3], full[4], pos.reshape(1, n).expand(3, n).contiguous(), kc, vc, slots.reshape(1, n).contiguous()),
                        reference_extra={"input_source": src, "rows": rows, "slots": slots.tolist()})


def _ix_golden(golden) -> bool:
    return golden is not None and "prev_hc_out" in golden  # the runner golden of an indexed layer (indexer.py:546); else the sealed synthetic / simulator form


def _ix_shape(shape: Shape) -> Shape:
    return Shape(shape.name, {**shape.params, "p0": V2_P0_IX})  # make_inputs only: `p0` selects the golden rows (indexer.py:504-507), the builders do not read it


def make_inputs_u9(shape: Shape, layer_state, golden) -> KernelInputs:
    """Runner golden: the sealed make_inputs_u9 on rows [V2_P0_IX, V2_P0_IX + 2) (tail_k = raw keys of the 2 earlier tokens of the group, ck_cache = HF compressed keys
    of the groups before it), with tail_idx of the V2 host rule: 4 * ((r0 + 1) // 4) + [0, 1, 2, 3] = [0, 1, 2, 3] at r0 = 2 (mtp_v2_host.host_indices_v2; the sealed rule
    indexer.py:118 gives [4, 5, 6, 7] there). Expected tail_k after the call = window rows 0..3 (indexer.py:226-228, 235-236) = the raw keys of the 4 tokens of the
    group (HF index_qk_proj rows, indexer.py:477); expected q and ck_cache are the sealed HF values."""
    if not _ix_golden(golden):
        return IX.make_inputs_u9(shape, layer_state, golden)
    import torch

    inp = IX.make_inputs_u9(_ix_shape(shape), layer_state, golden)
    extra = dict(inp.reference_extra)
    p0, group = int(extra["p0"]), IX.GROUP
    if p0 % group != 2 or int(extra["n"]) != T:
        raise ValueError(f"U9 {shape.name}: golden call p0={p0}, n={extra['n']}: the expected tail is written for r0 = 2, n = 2")
    g4 = p0 // group * group
    args = list(inp)
    args[8] = torch.arange(group, dtype=torch.int32)
    extra["tail_ref"] = extra["capture"]["raw_k"][g4:g4 + group].to(torch.bfloat16).contiguous()
    return KernelInputs(tuple(args), reference_extra=extra)


def make_inputs_u10(shape: Shape, layer_state, golden) -> KernelInputs:
    """Runner golden: the sealed make_inputs_u10 on rows [V2_P0_IX, V2_P0_IX + 2): q = HF queries of the two rows, ck_cache = HF compressed keys of every group
    complete after the call, query_counts [p0 + 1, p0 + 2] (indexer.py:121 = host_indices_v2 n=2); reference_extra carries the HF selection of the two rows."""
    return IX.make_inputs_u10(_ix_shape(shape) if _ix_golden(golden) else shape, layer_state, golden)


def make_inputs_u5_gs(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
    """The sealed make_inputs_u5 (state of the request in the test slot, gather = scatter) with scatter_index moved to the partner slot: the d1 call of
    mtp_v2_host.GdnRoles.call1 (reads the current slot, writes the other one). sdk_units.reference_u5 reads slot gather_index and writes slot scatter_index
    (sdk_units.py:843-851), so the expected pools keep the gather slot and hold the new state in the partner slot."""
    import torch

    inp = SU.make_inputs_u5(shape, layer_state, golden, seed)
    gather = inp[6]
    scatter = (gather + GDN_PARTNER_OFFSET).to(torch.int32)
    if int(scatter.max()) >= int(inp[4].shape[0]):
        raise ValueError(f"U5 {shape.name}: partner slot {scatter.tolist()} outside the pool of {inp[4].shape[0]} slots")
    return KernelInputs((*inp[:7], scatter), reference_extra={"gather": gather.tolist(), "scatter": scatter.tolist()})


_U5V_STREAM: list = []  # [(layer_state, golden, stream, {p0: state})]: one golden layer stream and its chunk-rule states, reused by the cases of one layer (single entry)


def _u5v_golden(layer_state, golden, conv_w, p0: int):
    """(stream, ssm f32 [32,128,128], conv chip-major bf16 [3, 8192]) of the golden GDN layer after the first p0 tokens (sdk_units._golden_gdn_stream / _hf_state_after, HF)."""
    if not (_U5V_STREAM and _U5V_STREAM[0][0] is layer_state and _U5V_STREAM[0][1] is golden):
        _U5V_STREAM[:] = [(layer_state, golden, SU._golden_gdn_stream(layer_state, golden), {})]
    _ls, _g, stream, states = _U5V_STREAM[0]
    if p0 not in states:
        states[p0] = SU._hf_state_after(stream, SU.conv_weight_hf(conv_w), p0)
    return (stream, *states[p0])


def make_inputs_u5v(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
    """Kernel order: mixed_qkv [2, 8192], conv_weight, g [2, 32], beta [2, 32], ssm_cache, conv_cache, gather_index i32[1], scatter_index i32[2] (u5v.gdn_decode_v2_hv_shard).
    Rows = [t0, d1] = golden rows p0, p0 + 1 (shape.params p0, default V2_ROWS[0] = 96; the state of the first p0 tokens by the HF chunk rule) or seeded synthetic rows
    (decay_scale, state_std as make_inputs_u5). Slots: persistent `slot`, partner `slot + 30` (GDN_PARTNER_OFFSET); `flip` 0 = the persistent slot is current, 1 = the partner
    slot (the role after an accepted round, mtp_v2_host.GdnRoles); the state of the request sits in the current slot, every other slot of the pool (partner, slot 0 sentinel,
    the 90+ others) holds seeded NONZERO junk (pool 'junk', default; 'zero' = zeros) so that an untouched slot and an overwritten slot are distinguishable.
    n = 2: scatter [cur, other]; n = 1: scatter [cur, 0]. `row1` (default 'real'): 'real' = the second row as built, 'copy' = row 0 repeated (the engine's padding row), 'extreme' =
    finite row 1 scaled up (mixed x 64, g x 16, beta 1), 'tiny' = finite row 1 scaled down (mixed x 2^-24, g x 2^-20, beta 2^-20); only meaningful with n = 1 (an n = 2 call
    judges both rows)."""
    import torch

    p = shape.params
    Mc, slot, flip, n = int(p.get("Mc", SU.GDN_MC)), int(p.get("slot", SU.GDN_LAYER_SLOT)), int(p.get("flip", 0)), int(p.get("n", 2))
    if n not in (1, 2) or flip not in (0, 1):
        raise ValueError(f"U5v {shape.name}: n={n} flip={flip}")
    slots = (slot, slot + GDN_PARTNER_OFFSET)
    if slots[1] >= Mc:
        raise ValueError(f"U5v {shape.name}: partner slot {slots[1]} outside the pool of {Mc} slots")
    cur, other = slots[flip], slots[1 - flip]
    conv_w = SU._conv_weight(layer_state, seed)
    g = BV._gen(seed + 7)
    if golden is not None:
        p0 = int(p.get("p0", V2_ROWS[0]))
        stream, ssm0, conv0 = _u5v_golden(layer_state, golden, conv_w, p0)
        if p0 + T > stream["tg"]:
            raise ValueError(f"U5v {shape.name}: golden rows {p0}, {p0 + 1} but the golden stream has {stream['tg']} rows")
        mixed = SU.hf_to_chip(stream["mixed"][p0:p0 + T]).contiguous()
        gg, beta = stream["g"][p0:p0 + T].contiguous().clone(), stream["beta"][p0:p0 + T].contiguous().clone()
    else:
        p0 = None
        mixed = BV._randn(g, T, SU.DCONV)
        gg, beta = SU._synthetic_gates(g, T, float(p.get("decay_scale", 1.0)))
        ssm0 = (float(p.get("state_std", 0.1)) * torch.randn(SU.HV, SU.DHK, SU.DHV, generator=g)).float()
        conv0 = BV._randn(g, SU.GDN_CONV_FRAMES, SU.DCONV)
    row1 = str(p.get("row1", "real"))
    if row1 == "copy":
        mixed[1], gg[1], beta[1] = mixed[0].clone(), gg[0].clone(), beta[0].clone()
    elif row1 == "extreme":
        mixed[1], gg[1], beta[1] = (mixed[1].float() * 64).to(torch.bfloat16), gg[1] * 16, torch.ones_like(beta[1])
    elif row1 == "tiny":
        mixed[1], gg[1], beta[1] = (mixed[1].float() * 2.0 ** -24).to(torch.bfloat16), gg[1] * 2.0 ** -20, beta[1] * 2.0 ** -20
    elif row1 != "real":
        raise ValueError(f"U5v {shape.name}: row1 {row1!r}")
    if str(p.get("pool", "junk")) == "junk":
        ssm_cache = (0.05 * torch.randn(Mc, SU.HV, SU.DHK, SU.DHV, generator=g)).float()
        conv_cache = BV._randn(g, Mc, SU.GDN_CONV_FRAMES, SU.DCONV)
    else:
        ssm_cache = torch.zeros(Mc, SU.HV, SU.DHK, SU.DHV, dtype=torch.float32)
        conv_cache = torch.zeros(Mc, SU.GDN_CONV_FRAMES, SU.DCONV, dtype=torch.bfloat16)
    ssm_cache[cur], conv_cache[cur] = ssm0, conv0
    gather, scatter = U5V.u5v_indices(cur, (cur, other if n == 2 else 0), Mc)
    return KernelInputs((mixed.contiguous(), conv_w, gg.contiguous(), beta.contiguous(), ssm_cache, conv_cache, gather, scatter),
                        reference_extra={"n": n, "flip": flip, "cur": cur, "other": other, "p0": p0, "row1": row1, "gather": gather.tolist(), "scatter": scatter.tolist()})


def reference_u5v(shape: Shape, inputs) -> dict:
    """KN-002: the reference of the sealed U5 'decode' (sdk_units.reference_u5: HF causal_conv1d + torch_recurrent_gated_delta_rule) called TWICE in sequence on the same
    inputs: call 1 = row 0, gather cur, scatter scatter_index[0]; call 2 = row 1 on the pools call 1 produced, gather cur, scatter scatter_index[1] (n = 1: slot 0, the discard
    slot, so that the whole pool has a defined expectation). Returns out0 [2, 32, 128] and the pools of the runner keys."""
    import torch

    mixed, conv_w, g, beta, ssm, conv, gather, scatter = inputs
    r1 = SU.reference_u5(shape, (mixed[0:1], conv_w, g[0:1], beta[0:1], ssm, conv, gather, scatter[0:1]))
    r2 = SU.reference_u5(shape, (mixed[1:2], conv_w, g[1:2], beta[1:2], r1["mut__ssm_cache"], r1["mut__conv_cache"], gather, scatter[1:2]))
    return {"out0": torch.cat([r1["out0"], r2["out0"]]), "mut__ssm_cache": r2["mut__ssm_cache"], "mut__conv_cache": r2["mut__conv_cache"]}


_U5V_BASE = {"T": T, "chips": BU.NUM_CHIPS, "Mc": SU.GDN_MC, "slot": SU.GDN_LAYER_SLOT, "p0": V2_ROWS[0]}
_U5V_SHAPES = (
    Shape(U5V.U5V_SHAPE_NAME, {**_U5V_BASE, "n": 2, "flip": 0}),  # G2-1 u1: n = 2, persistent slot current, scatter [slot, slot + 30]
    Shape("V2p", {**_U5V_BASE, "n": 2, "flip": 1}),  # G2-3 role (partner, [partner, cur])
    Shape("V2n1", {**_U5V_BASE, "n": 1, "flip": 0, "row1": "real"}),  # G2-2 u2: scatter [cur, 0], row 1 = the next real row (differs from row 0)
    Shape("V2n1x", {**_U5V_BASE, "n": 1, "flip": 0, "row1": "extreme"}),  # G2-2 u2: finite extreme-scale row 1
    Shape("V2pn1", {**_U5V_BASE, "n": 1, "flip": 1, "row1": "real"}),  # G2-3 role (partner, [partner, 0])
    Shape("V2fb1", {**_U5V_BASE, "n": 2, "flip": 0, "fallback": "core_ho"}),  # retry build 1 (core concat in the (Ho, Hi) form)
    Shape("V2fb2", {**_U5V_BASE, "n": 2, "flip": 0, "fallback": "core_ho+ssm1_snap"}),  # retry build 2 (+ own buffer of step 1's stored state)
)

_TOKENWISE_SHAPES = {u: (_tokenwise_shape(u, V2),) for u in ("U2", "U3", "U4", "U13a", "U15", "U16", "R1", "R2")}
_TOKENWISE_SHAPES["U7"] = (_tokenwise_shape("U7", V2), _tokenwise_shape("U7", V2R, conform_skip=True))
_TOKENWISE_SHAPES["U12"] = (_tokenwise_shape("U12", V2 + CS_TAG),)  # BU.TOKENWISE['U12'] carries conform_skip

UNITS: dict[str, UnitSpec] = {u: _rebind(BU.UNITS[u], shapes, BU.COLLECTIVES[u]) for u, shapes in _TOKENWISE_SHAPES.items()}
UNITS["U13a_inj"] = _rebind(BV.UNITS["U13a_inj"], (Shape(V2, {"T": T, "chips": BU.NUM_CHIPS}),), 1)
UNITS["U8"] = _rebind(BV.UNITS["U8"], (Shape(V2, {"T": T, "chips": BU.NUM_CHIPS, "Nb": NB, "Re": BU.RE}),), 0, make_inputs=make_inputs_u8, reference=BU.reference_u8b)
UNITS["U9"] = _rebind(IX.UNITS["U9"], (Shape(V2, {"T": T, "chips": 1}),), 0, make_inputs=make_inputs_u9)
UNITS["U10"] = _rebind(IX.UNITS["U10"], (Shape(V2, {"T": T}),), 0, make_inputs=make_inputs_u10)
UNITS["U11a"] = _rebind(AT.UNITS["U11a"], (Shape(V2 + CS_TAG, {"B": T, "I": 1, "T": T, "A": BU.A_PAD, "Nb": NB, "mode": "sparse", "row0": V2_ROWS[0],
                                                               "conform_skip": True}),), 0)
UNITS["U5"] = replace(SU.UNITS["U5"], make_inputs=make_inputs_u5_gs, sources=SU.UNITS["U5"].sources + ("handoff/serving/task172/PREREG_slice1.md section 2 table D",))
# TASK-172 slice 2 (PREREG_slice2_DRAFT.md 1.1 / 1.4 F2): U17 at T = 128 = the MTP prompt fill's input projection, ceil(nm / 128) calls per chunk. T < TOKEN_SHARD_THRESHOLD (129), so the sealed
# builder `build_u17` (replicated kernel, SU:222-230) builds it unchanged; make_inputs / reference are the sealed ones (they read `T` from the shape: golden rows [0, 128) of the
# (embed_out[t + 1], hc_out[t]) pairs, HF MtpLayerHC with pass-through block and mixer, SU:1015-1067). Only the shape name is new (the engine calls it as ('U17', 'T128')).
UNITS["U17"] = replace(SU.UNITS["U17"], shapes=(Shape("T128", {"T": 128, "chips": BU.NUM_CHIPS}),), collectives_by_shape={"T128": 0},
                       sources=SU.UNITS["U17"].sources + ("handoff/serving/task172/PREREG_slice2_DRAFT.md section 1.1 / 1.4 F2",))
UNITS["U5v"] = UnitSpec(
    unit="U5v", kind="N", shapes=_U5V_SHAPES, build=U5V.build_u5v, make_inputs=make_inputs_u5v, reference=reference_u5v, tol_keys=SU.UNITS["U5"].tol_keys,
    collectives_per_call=1, collectives_by_shape={s.name: 1 for s in _U5V_SHAPES},  # one all_gather of the stacked core (u5v.py)
    weight_layout_notes=SU._GDN_NOTES,
    sources=SU.UNITS["U5"].sources + ("kernels/u5v.py", "handoff/serving/task172/PREREG_U5V.md", "handoff/serving/task172/mailbox/ARCH_RES_U5V.md questions 1-3"),
)
