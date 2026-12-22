"""TASK-107 batched decode (DEC-090 alternative A, B in {2, 4}): UNITS of the existing decode kernels re-bound to B rows on the request-state pool of DEC-090
section 1 (design handoff/serving/task107/BATCH_DESIGN_DRAFT.md sections 1-3, 6). Structure of kernels/indexer_batch.py (U9b / U10b): one UnitSpec per unit,
shapes ``B2``/``B4`` (+ ``*_swap`` = the same rows in reverse order where a row owns a pool region), make_inputs builds every row from the golden_v1 captures
(rows = positions of ONE golden sequence, ``rows`` in the shape) or seeded synthetic rows, reference = the B=1 HF reference of each row on its own (KN-002).

Pool layout (DEC-090 section 1; row b <-> region b):
  KV        ``[B*32769, 1, 2, 256]``: slot of position p of row b = b*32769 + p + 1, region DUMMY = b*32769 (``kv_slot``).
  GDN       ssm ``[Mc', 32, 128, 128]`` / conv ``[Mc', 3, 8192]`` with Mc' = 1 + 30*B; slot of GDN layer l of row b = 1 + 30*b + gdn_ordinal(l) (``gdn_pool_slot``;
            the ordinal rule is engine/state.py:41-45, the canonical slot rule per DEC-090 section 1, not the sdk_units.py:1211-1212 comment). Slot 0 is never addressed.

Units (all kernels are the sealed ones, imported; no kernel code is copied):
  T = B re-binding (token-wise kernels; decode token rows are independent):
    U2 / U3  hc.build_u2 / build_u3 (hc.py:256-263), shape mode "broadcast" -> hc_pre_broadcast / hc_post_broadcast (hc.py:133-188, T is a plain axis).
    U15      hc.build_u15 rejects T != 1 (hc.py:266-269, a builder guard); ``build_u15b`` instantiates the same kernel hc_mixer_broadcast (hc.py:206-223, token-wise)
             with the same bindings / config / eps (hc._bindings, hc._instantiate hc.py:237-253). No kernel change.
    U4 U7 U8 U12  bf16_variants.build_u4 / u7 / u8 / u12 (bf16_variants.py:930-966): T=B < TOKEN_SHARD_THRESHOLD 129 (bf16_variants.py:119, token_sharded :892-897)
             -> the *_broadcast kernels (lin_in_broadcast, lin_out_broadcast, full_in_broadcast, full_out_broadcast*), the decode path of B=1.
    U13a     bf16_variants.build_u13a: assert T <= ACTIVATION_STATIONARY_MAX_T 4 (bf16_variants.py:120, 969-972) -> T in {2, 4} allowed (B=8 needs the WS variant, DEC-090).
    U16      bf16_variants.build_u16: assert not token_sharded(T) (bf16_variants.py:995-999) -> T in {2, 4} allowed.
    R1 / R2  relayout.build_r1 / build_r2 (relayout.py:51-53, 88-90): T is a plain axis (R1 gathers Dconv / Hv only).
  Lever variants of the on14 arm (handoff/serving/task107/on14.env T106_CONFORM_SKIP=1, T106_CS_SITES=U12:decode,ATT:decode; engine.py:63-68, 71-94):
    U12      shapes ``B*~cs`` (conform_skip -> full_out_broadcast_bgate, bf16_variants.py:859, 960-966); U11a shapes ``B*~cs`` (attention.py:86 attention_dq_sharded_bq).
    U7 is not a CS site in on14 -> plain U7 (M_GDN_B stays the plain group, engine.py:67 CS_GROUP_UNIT). NOTE: the sites are shape-limited to the name "decode"
    (engine.py:78-85); a batch engine with shape names B2/B4 must map them, else on14 batch silently runs the non-cs kernels.
  U5   sdk_units.build_u5 with B and Mc' (sdk_units.py:449-505, 691-697: ``gather_index`` / ``scatter_index`` i32[B]); every row reads and writes its own slot.
  U8   bf16_variants.build_u8 with Nb = B*32769 (bindings :951-955); ``kv_scatter_index`` [1, B] = b*32769 + p + 1, ``position_ids`` [3, B] = p of each row.
  U11a attention.build with (B, I=1, A=2056, Nb=B*32769) (attention.py:77-88); ``kv_gather_index`` row b = HF selection + 1 + b*32769, invalid -> b*32769 (the U10b
       contract, indexer_batch.py:235-238), mask [B,1,A]. B-dependent branch: attention.py:85 constexpr ``..._constexpr_by_sizes(batch_size=B, ...)``
       -> SDK decode_use_sparse_gather (common/attention/config.py:60-79: B <= 256, I == 1, A >= 256) stays True for B in {2, 4}; the compiler config
       (qwen3_5/entrypoints/config.py:77-79 'I' in bindings -> update_attention_config -> update_decode_attention_config, common/attention/config.py:47-56) sets
       ALLOW_REDUCE_BY_VE_CLUSTER_CHIP_REDUCE = (batch_size == 1) (config.py:55): the implicit chip reduce of B=1 (P1_DESIGN_DRAFT.md:267) is OFF for B=2/4
       (the base TP config default is False, qwen3_5/entrypoints/config.py:106-119 _tp_base_config) -> explicit collectives stay 0, the implicit count is counted in the B2 trace.
  U13a re-bound at T in {2, 4} (see above).
Collectives per call = the B=1 decode value of the same kernel (sizes x B): COLLECTIVES below.

Golden rows (runner ``--golden``): token-wise units and U5 / U8 take rows of S0 (128 tokens, the B=1 G2 input set); U11a takes L0 rows (4608 tokens) so that a dense row
(c <= 2051) and sparse rows share one batch (DEC-090 R-B2), the same positions as indexer_batch.POOL_ROWS. One golden sequence gives every row, so regions of
different rows hold the same prefix: a gather into a wrong region with an equal position is invisible in golden mode; the simulator check (sim_batch_units.py) uses
distinct synthetic rows for the region faults of DEC-090 R-B4 (a)-(c).
MoE rows (U13a here, M_GDN_B / M_ATT_B~cs in batch_groups): the S0 positions of the shape are ANCHORS. The golden make_inputs takes, for each anchor in row order,
the nearest position (p, p-1, p+1, p-2, ...) not taken by an earlier row whose reference router gap (8th - 9th router logit of the row's MoE input, bf16_variants.py:1673-1679,
= judge.judge_router gap judge.py:269-270) is above ROUTER_GAP_BAND (judge.py:85, tol p3_op.router.selection checked judge.py:427): gap_rows. Every row is then judged
(TASK-107 G2: all anchor rows of U13a / M_GDN_B / M_ATT_B B2~cs had gaps 0 / 0.03125 and were excluded). The gap is computed per row at T=1 in the selection and in
row_rule (the same call on the same row bits). The chosen positions are reference_extra['rows'] (anchors: 'anchor_rows'); the judge labels rows with them.
S0 has 128 tokens, so every S0 row is dense (c <= 2051): the dense / sparse mix of DEC-090 R-B2 does not apply to these token-wise MoE rows.
[미확인] (no NPU run): compile / RSS of every shape here, U5 scatter on Mc' 61 / 121, U8 / U11a on Nb 65538 / 131076.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

_KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNELS_DIR not in sys.path:
    sys.path.insert(0, _KERNELS_DIR)
from spec import KernelInputs, Shape, UnitSpec, load_kernel_module  # noqa: E402  (kernels/spec.py; no furiosa import)

NUM_CHIPS = 2
CTX = 32768
REGION_SLOTS = CTX + 1  # KV slots per region (slot 0 of the region = DUMMY)
GDN_LAYERS = 30  # persistent GDN slots per request
GROUP = 4
KGROUPS = 512
A_PAD = 2056  # state.A_PAD
RE = 32769  # RoPE table rows (state.RE)
HQ, HKV, DH = 16, 2, 256  # attention.py:44
BATCH_SIZES = (2, 4)
GDN_LAYER = 2  # GDN layer of the U5 golden run (the B=1 U5 G2 ran --layer 2)
ROUTER_GAP_BAND = 0.0625  # tol p3_op.router band (judge.ROUTER_GAP_BAND)

# rows (decode position of every row) per shape name; *_swap = the same requests in reverse row order (row 0 <-> highest row)
S0_ROWS = {"B2": (40, 127), "B4": (127, 5, 64, 100)}  # token-wise units, S0 (128 rows)
STATE_ROWS = {"B2": (60, 127), "B2_swap": (127, 60), "B4": (127, 20, 90, 45), "B4_swap": (45, 90, 20, 127)}  # U5 / U8, S0
L0_ROWS = {"B2": (1500, 4351), "B2_swap": (4351, 1500), "B4": (2047, 4351, 3001, 4094), "B4_swap": (4094, 3001, 4351, 2047)}  # U11a, L0 (= indexer_batch.POOL_ROWS)

# runner arguments of the golden G2 run per unit (run_g2_bu.sh reads them through sim_batch_units.py --g2-shell): the layer / input set / state prefix the B=1 G2 run of
# the same kernel used (task103 out/p3_runs/<unit>__decode__*/npu_meta.json run.args: U2 U3 U4 U7 U13a layer 0 S0, U8 U12 layer 3 S0, U5 layer 2 S0 with this prefix,
# U15 U16 shared final S0), except U11a: L0 (dense and sparse rows in one batch). None = no golden mode (R1 / R2 copy values, relayout.py:56, 93).
G2_ARGS = {
    "U2": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "U3": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "U4": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "U7": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "U13a": {"layer": "0", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "U12": {"layer": "3", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "U15": {"layer": "shared", "golden_kind": "final", "input_set": "S0", "state_prefix": "", "layer_type": "indexed_attention"},  # runner/README.md:19
    "U16": {"layer": "shared", "golden_kind": "final", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "R1": None,
    "R2": None,
    "U5": {"layer": str(GDN_LAYER), "golden_kind": "layer", "input_set": "S0", "state_prefix": "lin_in.,lin_out.,gdn.,attn_hyper_connection.,mlp_hyper_connection.",
           "layer_type": None},
    "U8": {"layer": "3", "golden_kind": "layer", "input_set": "S0", "state_prefix": "", "layer_type": None},
    "U11a": {"layer": "3", "golden_kind": "layer", "input_set": "L0", "state_prefix": "", "layer_type": None},
}


def layer_type_of(layer) -> str | None:
    """Runner rule (runner/run_unit.py:181-189): idx 1 -> linear_attention_ple, (idx + 1) % 4 == 0 -> indexed_attention, else linear_attention; None for shared."""
    if layer is None or not str(layer).isdigit():
        return None
    i = int(layer)
    return "linear_attention_ple" if i == 1 else ("indexed_attention" if (i + 1) % 4 == 0 else "linear_attention")


def g2_layer_type(unit: str) -> str | None:
    """Layer type whose tol keys judge the unit: the explicit G2 value, else the runner rule on the G2 layer; synthetic-only units by their block."""
    a = G2_ARGS[unit]
    if a is None:
        return "linear_attention" if unit == "R1" else "indexed_attention"
    return a["layer_type"] or layer_type_of(a["layer"])


# ====================================================================================================== host side (pool geometry, no torch)
def kv_slot(b: int, p: int) -> int:
    """Physical KV slot of position p of row b (DEC-090 section 1)."""
    if not 0 <= p < CTX:
        raise ValueError(f"position {p} outside [0, {CTX - 1}]")
    return b * REGION_SLOTS + p + 1


def kv_dummy(b: int) -> int:
    return b * REGION_SLOTS


def gdn_ordinal(layer: int) -> int:
    """0..29 among the GDN layers (engine/state.py:41-45: attention layers (l + 1) % 4 == 0 are skipped)."""
    if (layer + 1) % 4 == 0 or not 0 <= layer < 40:
        raise ValueError(f"layer {layer} is not a GDN layer of the 40-layer stack")
    return layer - layer // 4


def gdn_pool_size(B: int) -> int:
    """Mc' = 1 + 30*B (DEC-090 section 1)."""
    return 1 + GDN_LAYERS * B


def gdn_pool_slot(b: int, layer: int, B: int) -> int:
    """GDN pool slot of `layer` for row b: 1 + 30*b + gdn_ordinal(layer)."""
    if not 0 <= b < B:
        raise ValueError(f"row {b} outside a batch of {B}")
    return 1 + GDN_LAYERS * b + gdn_ordinal(layer)


def swap_rows(rows: tuple) -> tuple:
    return tuple(reversed(rows))


# ====================================================================================================== lazy kernel modules (furiosa.tcl only when a kernel module is needed)
def _m(name: str):
    return load_kernel_module(name, _KERNELS_DIR)


def _torch():
    import torch

    return torch


def _rows(shape: Shape) -> tuple:
    return tuple(int(p) for p in shape.params["rows"])


def _flatten(result) -> dict:
    """Same key rule as runner/run_unit.py flatten_outputs: tensor -> out0, tuple -> out{i}, dict as is."""
    torch = _torch()
    if isinstance(result, torch.Tensor):
        return {"out0": result}
    if isinstance(result, dict):
        return {str(k): v for k, v in result.items() if isinstance(v, torch.Tensor)}
    return {f"out{i}": v for i, v in enumerate(result) if isinstance(v, torch.Tensor)}


def _golden_len(golden: dict) -> int:
    return int(golden["embed_out"].shape[-2])  # runner load_golden always adds embed_out


def u13_row_gaps(x, router_w) -> list[float]:
    """Reference router gap (8th - 9th logit) of every row of x [T, 2048], one T=1 call per row (bf16_variants.router_gap_u13), so the value of a row does not
    depend on the other rows of the call (selection over the golden sequence and row_rule over the B chosen rows give the same number)."""
    rg = _m("bf16_variants").router_gap_u13
    return [float(rg(Shape("gap", {"T": 1}), (x[q:q + 1].contiguous(), router_w))[0]) for q in range(x.shape[0])]


def gap_rows(anchors: tuple, gaps: list[float], band: float = ROUTER_GAP_BAND) -> tuple:
    """Deterministic MoE row positions: for each anchor in row order the nearest position p, p-1, p+1, p-2, p+2, ... inside [0, len(gaps)), not taken by an earlier
    row, whose gap > band. Raises if an anchor finds none."""
    n, taken = len(gaps), []
    for p in anchors:
        q = next((q for d in range(n) for q in ((p,) if d == 0 else (p - d, p + d)) if 0 <= q < n and q not in taken and gaps[q] > band), None)
        if q is None:
            raise ValueError(f"no position with router gap > {band} left for anchor {p} (taken {taken}, {n} positions)")
        taken.append(q)
    return tuple(taken)


# ====================================================================================================== token-wise re-bound units
# unit -> (module, base unit, argument indices with a leading row axis, extra shape params)
TOKENWISE = {
    "U2": ("hc", "U2", (0,), {"mode": "broadcast"}),
    "U3": ("hc", "U3", (0, 1, 2), {"mode": "broadcast"}),
    "U4": ("bf16_variants", "U4", (0,), {}),
    "U7": ("bf16_variants", "U7", (0, 1), {}),
    "U12": ("bf16_variants", "U12", (0, 1), {"conform_skip": True}),
    "U13a": ("bf16_variants", "U13a", (0,), {}),
    "U15": ("hc", "U15", (0,), {"mode": "broadcast"}),
    "U16": ("bf16_variants", "U16", (0,), {}),
    "R1": ("relayout", "R1", (0, 1, 2), {}),
    "R2": ("relayout", "R2", (0,), {"A": A_PAD}),
}


def _tokenwise_shapes(unit: str) -> tuple:
    extra = TOKENWISE[unit][3]
    tag = "~cs" if extra.get("conform_skip") else ""
    return tuple(Shape(f"{n}{tag}", {"T": len(r), "chips": NUM_CHIPS, "rows": r, **extra}) for n, r in S0_ROWS.items())


def build_u15b(shape: Shape):
    hc = _m("hc")
    return hc._instantiate(hc.hc_mixer_broadcast, hc._bindings(shape, True), {"eps": hc.EPS})


def _tokenwise_build(unit: str):
    def build(shape: Shape):
        if unit == "U15":
            return build_u15b(shape)
        mod, base, _, _ = TOKENWISE[unit]
        return _m(mod).UNITS[base].build(shape)

    return build


def _tokenwise_make(unit: str):
    def make_inputs(shape: Shape, layer_state, golden) -> KernelInputs:
        """Synthetic: the B=1 make_inputs at T=B (seeded, every row distinct). Golden: the B=1 make_inputs at T=Tg (every golden row through the same HF derivation),
        then the rows ``shape.params['rows']`` of every row-axis argument (positions of the golden sequence)."""
        mod, base, act, _ = TOKENWISE[unit]
        spec = _m(mod).UNITS[base]
        rows = _rows(shape)
        if golden is None or unit in ("R1", "R2"):  # relayout units have no golden mode (relayout.py:56, 93)
            return KernelInputs(tuple(spec.make_inputs(shape, layer_state, None)), reference_extra={"input_source": "synthetic", "rows": rows})
        tg = _golden_len(golden)
        if max(rows) >= tg:
            raise ValueError(f"{unit} {shape.name}: golden has {tg} rows, rows {rows}")
        full = spec.make_inputs(Shape(f"{shape.name}_all", {**shape.params, "T": tg}), layer_state, golden)
        extra = {"input_source": "golden", "rows": rows, "golden_rows": tg}
        if unit == "U13a":  # MoE rows above the router band (module docstring, gap_rows)
            gaps = u13_row_gaps(full[0], full[1])
            sel = list(gap_rows(rows, gaps))
            extra.update(rows=tuple(sel), anchor_rows=rows, router_gap=[gaps[q] for q in sel])
        else:
            sel = list(rows)
        inp = tuple(t[sel].contiguous() if i in act else t for i, t in enumerate(full))
        return KernelInputs(inp, reference_extra=extra)

    return make_inputs


def _tokenwise_reference(unit: str):
    def reference(shape: Shape, inputs) -> dict:
        """Row b = the B=1 reference of the unit (HF modules, KN-002) on row b alone (T=1), concatenated along the row axis."""
        torch = _torch()
        mod, base, act, _ = TOKENWISE[unit]
        spec = _m(mod).UNITS[base]
        kw = {}
        if unit == "U13a":  # one HF MoE block for every row (dequantisation once); reference_u13 takes hf_layer.mlp (bf16_variants.py:1666-1670)
            BV = _m("bf16_variants")
            kw["hf_layer"] = SimpleNamespace(mlp=BV._hf_moe(BV._moe_state_from_inputs(inputs)))
        one = Shape(f"{shape.name}_row", {**shape.params, "T": 1})
        parts = []
        for b in range(len(_rows(shape))):
            ri = tuple(t[b:b + 1].contiguous() if i in act else t for i, t in enumerate(inputs))
            with torch.no_grad():
                parts.append(_flatten(spec.reference(one, ri, **kw)))
        return {k: torch.cat([p[k] for p in parts], 0).contiguous() for k in parts[0]}

    return reference


# ====================================================================================================== U5 gdn_decode (B rows, Mc')
def _u5_shapes() -> tuple:
    return tuple(Shape(n, {"T": len(r), "B": len(r), "Mc": gdn_pool_size(len(r)), "chips": NUM_CHIPS, "rows": r, "layer": GDN_LAYER}) for n, r in STATE_ROWS.items())


def build_u5b(shape: Shape):
    return _m("sdk_units").build_u5(shape)  # reads B and Mc (sdk_units.py:691-697)


def make_inputs_u5b(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
    """Kernel order (sdk_units.make_inputs_u5): mixed_qkv [B,8192], conv_weight, g [B,32], beta [B,32], ssm_cache [Mc',32,128,128], conv_cache [Mc',3,8192],
    gather_index = scatter_index = i32[B] own slots 1 + 30b + ordinal. Golden: row b = golden token p_b with the HF state after tokens 0..p_b-1 (sdk_units._hf_state_after,
    HF chunk rule) in its slot. Synthetic: seeded per row (params decay_scale, state_std as sdk_units.make_inputs_u5). Every other slot holds seeded foreign state
    (slot 0 zero), so a read or write of a wrong slot changes the judged values."""
    torch = _torch()
    SU, BV = _m("sdk_units"), _m("bf16_variants")
    p, rows = shape.params, _rows(shape)
    B, Mc, layer = len(rows), int(p["Mc"]), int(p.get("layer", GDN_LAYER))
    if B != int(p["B"]) or Mc != gdn_pool_size(B):
        raise ValueError(f"U5 {shape.name}: B {p['B']} / Mc {Mc} != rows {B} / 1 + 30B")
    conv_w = SU._conv_weight(layer_state, seed)
    g = BV._gen(seed + 7)
    if golden is not None:
        st = SU._golden_gdn_stream(layer_state, golden)
        if max(rows) >= st["tg"]:
            raise ValueError(f"U5 {shape.name}: golden has {st['tg']} rows, rows {rows}")
        w_hf = SU.conv_weight_hf(conv_w)
        states = [SU._hf_state_after(st, w_hf, q) for q in rows]
        sel = list(rows)
        mixed, gg, beta = SU.hf_to_chip(st["mixed"][sel]).contiguous(), st["g"][sel].contiguous(), st["beta"][sel].contiguous()
        src = "golden"
    else:
        mixed = BV._randn(g, B, SU.DCONV)
        gg, beta = SU._synthetic_gates(g, B, float(p.get("decay_scale", 1.0)))
        std = float(p.get("state_std", 0.1))
        states = [((std * torch.randn(SU.HV, SU.DHK, SU.DHV, generator=g)).float(), BV._randn(g, SU.GDN_CONV_FRAMES, SU.DCONV)) for _ in rows]
        src = "synthetic"
    gf = BV._gen(seed + 4242)
    ssm_cache = (0.1 * torch.randn(Mc, SU.HV, SU.DHK, SU.DHV, generator=gf)).float()
    conv_cache = BV._randn(gf, Mc, SU.GDN_CONV_FRAMES, SU.DCONV)
    ssm_cache[0], conv_cache[0] = 0, 0
    slots = [gdn_pool_slot(b, layer, B) for b in range(B)]
    for s, (ssm0, conv0) in zip(slots, states):
        ssm_cache[s], conv_cache[s] = ssm0, conv0
    idx = torch.tensor(slots, dtype=torch.int32)
    return KernelInputs((mixed, conv_w, gg, beta, ssm_cache, conv_cache, idx, idx.clone()),
                        reference_extra={"input_source": src, "rows": rows, "slots": slots})


def reference_u5b(shape: Shape, inputs) -> dict:
    """Row b = sdk_units.reference_u5 (HF causal_conv1d + torch_recurrent_gated_delta_rule, M:243-449, 575-586) on row b alone with its gather / scatter slot;
    the pools = the input pools with every row's scatter slot replaced by that row's HF result."""
    torch = _torch()
    SU = _m("sdk_units")
    mixed, conv_w, g, beta, ssm, conv, gidx, sidx = inputs
    one = Shape(f"{shape.name}_row", {"T": 1, "B": 1, "Mc": int(shape.params["Mc"]), "chips": NUM_CHIPS})
    ssm_out, conv_out, cores = ssm.clone(), conv.clone(), []
    for b in range(int(gidx.numel())):
        r = SU.reference_u5(one, (mixed[b:b + 1], conv_w, g[b:b + 1], beta[b:b + 1], ssm, conv, gidx[b:b + 1], sidx[b:b + 1]))
        s = int(sidx[b])
        ssm_out[s], conv_out[s] = r["mut__ssm_cache"][s], r["mut__conv_cache"][s]
        cores.append(r["out0"])
        del r
    return {"out0": torch.cat(cores, 0).contiguous(), "mut__ssm_cache": ssm_out, "mut__conv_cache": conv_out}


# ====================================================================================================== U8 full_in (Nb = B*32769)
def _u8_shapes() -> tuple:
    return tuple(Shape(n, {"T": len(r), "chips": NUM_CHIPS, "Nb": len(r) * REGION_SLOTS, "Re": RE, "rows": r}) for n, r in STATE_ROWS.items())


def build_u8b(shape: Shape):
    return _m("bf16_variants").build_u8(shape)  # T=B < 129 -> full_in_broadcast, Nb from the shape (bf16_variants.py:948-957)


def make_inputs_u8b(shape: Shape, layer_state, golden, seed: int = 1234) -> KernelInputs:
    """Kernel order (bf16_variants.make_inputs_u8): x [B,2048], qkv / q_norm / k_norm weights, rope table [Re,32,2,2], position_ids [3,B] (= p_b), k_cache / v_cache
    [B*32769,1,2,256] (seeded foreign content: the scatter must keep it), kv_scatter_index [1,B] = b*32769 + p_b + 1. Golden: x rows = HF attn-HC mixed output of the
    golden rows p_b (bf16_variants._derive_golden); synthetic: seeded rows."""
    torch = _torch()
    BV = _m("bf16_variants")
    rows = _rows(shape)
    B, Nb = len(rows), int(shape.params["Nb"])
    if Nb != B * REGION_SLOTS:
        raise ValueError(f"U8 {shape.name}: Nb {Nb} != B*32769")
    if golden is not None:
        tg = _golden_len(golden)
        if max(rows) >= tg:
            raise ValueError(f"U8 {shape.name}: golden has {tg} rows, rows {rows}")
        full = BV.make_inputs_u8(Shape("all", {"T": tg, "chips": NUM_CHIPS, "Nb": 1, "Re": int(shape.params["Re"])}), layer_state, golden, seed)
        x, src = full[0][list(rows)].contiguous(), "golden"
    else:
        full = BV.make_inputs_u8(Shape("syn", {"T": B, "chips": NUM_CHIPS, "Nb": 1, "Re": int(shape.params["Re"])}), layer_state, None, seed)
        x, src = full[0], "synthetic"
    pos = torch.tensor(rows, dtype=torch.int32)
    gf = BV._gen(seed + 808)
    kc = BV._randn(gf, Nb, 1, HKV, DH)
    vc = BV._randn(gf, Nb, 1, HKV, DH)
    slots = torch.tensor([kv_slot(b, q) for b, q in enumerate(rows)], dtype=torch.int32)
    return KernelInputs((x, full[1], full[2], full[3], full[4], pos.reshape(1, B).expand(3, B).contiguous(), kc, vc, slots.reshape(1, B).contiguous()),
                        reference_extra={"input_source": src, "rows": rows, "slots": slots.tolist()})


def reference_u8b(shape: Shape, inputs) -> dict:
    """Row b = bf16_variants._reference_u8_named (HF q/k/v proj, q/k norm, rotary at position p_b, M:1436-1449) on row b alone; out0 q / out1 gate rows,
    mut__k_cache / mut__v_cache = input caches with slot b*32769 + p_b + 1 replaced by row b's HF key / value."""
    torch = _torch()
    BV = _m("bf16_variants")
    x, qkv_w, qn, kn, rope, pos3, kc, vc, idx = inputs
    one = Shape(f"{shape.name}_row", {"T": 1})
    kc_out, vc_out, qs, gates = kc.clone(), vc.clone(), [], []
    for b in range(x.shape[0]):
        with torch.no_grad():
            n = BV._reference_u8_named(one, (x[b:b + 1], qkv_w, qn, kn, rope, pos3[:, b:b + 1].contiguous(), None, None, None))
        s = int(idx.reshape(-1)[b])
        kc_out[s], vc_out[s] = n["k_cache"].reshape(1, HKV, DH), n["v_cache"].reshape(1, HKV, DH)
        qs.append(n["q"])
        gates.append(n["gate"])
    return {"out0": torch.cat(qs, 0).contiguous(), "out1": torch.cat(gates, 0).contiguous(), "mut__k_cache": kc_out, "mut__v_cache": vc_out}


# ====================================================================================================== U11a attention (B, I=1, A=2056, Nb=B*32769), on14 ~cs variant
def _u11a_shapes() -> tuple:
    return tuple(Shape(f"{n}~cs", {"B": len(r), "I": 1, "T": len(r), "A": A_PAD, "Nb": len(r) * REGION_SLOTS, "mode": "decode", "rows": r, "conform_skip": True})
                 for n, r in L0_ROWS.items())


def build_u11ab(shape: Shape):
    return _m("attention").build(shape)  # B, I, A, Nb, conform_skip (attention.py:77-88)


def _synthetic_attention_row(p: int, seed: int) -> dict:
    """Seeded row: key/value [1,Hkv,p+1,Dh], query [1,Hq,1,Dh] (bf16) and an HF-format selection [1, 2051] (positions, -1 invalid): every visible position
    when p + 1 <= 2051, else 2051 distinct seeded positions <= p."""
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    L = p + 1
    key = torch.randn(1, HKV, L, DH, generator=g).to(torch.bfloat16)
    value = torch.randn(1, HKV, L, DH, generator=g).to(torch.bfloat16)
    query = torch.randn(1, HQ, 1, DH, generator=g).to(torch.bfloat16)
    width = KGROUPS * GROUP + 3
    sel = torch.full((1, width), -1, dtype=torch.int64)
    pick = torch.arange(L) if L <= width else torch.randperm(L, generator=g)[:width].sort().values
    sel[0, :pick.numel()] = pick
    return {"key": key, "value": value, "query": query, "sel": sel}


def _hf_row_attention(row: dict) -> "object":
    """HF eager_attention_forward (M:1374-1396) of one decode query over its own keys with the additive mask of its selection (0 selected, dtype min elsewhere)."""
    torch = _torch()
    import transformers.models.qwen4_moe.modeling_qwen4_moe as M

    L = row["key"].shape[2]
    mask = torch.full((1, 1, 1, L), torch.finfo(row["query"].dtype).min, dtype=row["query"].dtype)
    s = row["sel"][0]
    mask[0, 0, 0, s[s >= 0]] = 0
    mod = SimpleNamespace(num_key_value_groups=HQ // HKV, training=False)
    with torch.no_grad():
        out, _w = M.eager_attention_forward(mod, row["query"], row["key"], row["value"], mask, scaling=DH ** -0.5)
    return out.reshape(1, HQ * DH).contiguous()


def make_inputs_u11ab(shape: Shape, layer_state, golden) -> KernelInputs:
    """Kernel order (attention.make_inputs): query [B,4096] (head-major, roped), kv_gather_index [B,A], k_cache / v_cache [B*32769,1,2,256], attention_mask [B,1,A].
    Region b holds the keys / values of positions 0..p_b at b*32769 + q + 1 (rest zero); index row b = selection + 1 + b*32769, invalid -> b*32769 (own DUMMY), mask = valid.
    Golden (--layer 3 --input-set L0): HF q / k / v of the golden sequence and its indexer_idx row p_b (attention._hf_qkv, _gather_rows), reference = HF eager attention
    of query p_b (attention._hf_attention_rows). Synthetic: seeded distinct rows (_synthetic_attention_row), reference = HF eager_attention_forward per row."""
    torch = _torch()
    AT = _m("attention")
    p, rows = shape.params, _rows(shape)
    B, A, Nb = len(rows), int(p["A"]), int(p["Nb"])
    if Nb != B * REGION_SLOTS or int(p["I"]) != 1:
        raise ValueError(f"U11a {shape.name}: Nb {Nb} / I {p['I']} not the batched decode shape")
    kc = torch.zeros(Nb, 1, HKV, DH, dtype=torch.bfloat16)
    vc = torch.zeros(Nb, 1, HKV, DH, dtype=torch.bfloat16)
    qs, idxs, masks, refs = [], [], [], []
    if golden is not None:
        d = AT._hf_qkv(layer_state, golden)
        if max(rows) >= d["tg"]:
            raise ValueError(f"U11a {shape.name}: golden has {d['tg']} rows, rows {rows}; use --input-set L0")
        sel_all = golden["indexer_idx"].reshape(d["tg"], -1)
        src = "golden"
    else:
        src = "synthetic"
    for b, q in enumerate(rows):
        base = b * REGION_SLOTS
        if golden is not None:
            key, value, sel = d["key"][0][:, : q + 1], d["value"][0][:, : q + 1], sel_all[q:q + 1]
            qs.append(AT._flat_q(d, slice(q, q + 1)))
            refs.append(AT._hf_attention_rows(d, slice(q, q + 1)))
        else:
            r = _synthetic_attention_row(q, 9100 + 31 * b + q)
            key, value, sel = r["key"][0], r["value"][0], r["sel"]
            qs.append(r["query"][0, :, 0].reshape(1, HQ * DH).contiguous())
            refs.append(_hf_row_attention(r))
        kc[base + 1: base + q + 2, 0] = key.transpose(0, 1).to(torch.bfloat16)
        vc[base + 1: base + q + 2, 0] = value.transpose(0, 1).to(torch.bfloat16)
        idx, mask = AT._gather_rows(sel, A)
        idxs.append(idx + base)
        masks.append(mask)
    return KernelInputs((torch.cat(qs, 0).to(torch.bfloat16).contiguous(), torch.cat(idxs, 0).to(torch.int32).contiguous(), kc, vc, torch.cat(masks, 0).contiguous()),
                        reference_extra={"input_source": src, "rows": rows, "weighted_v": torch.cat(refs, 0).contiguous()})


def reference_u11ab(shape: Shape, inputs) -> dict:
    ex = getattr(inputs, "reference_extra", None)
    if not ex or "weighted_v" not in ex:
        raise RuntimeError("reference_u11ab: inputs must be the KernelInputs returned by make_inputs_u11ab (it carries the per-row HF output)")
    return {"out0": ex["weighted_v"]}


# ====================================================================================================== row rules for the judge (judge_g2_batch.py, sim_batch_units.py)
MUT_ARGS = {"U5": {"ssm_cache": 4, "conv_cache": 5}, "U8": {"k_cache": 6, "v_cache": 7}}  # MutTensor arguments: runner key mut__<name>


def row_rule(unit: str, shape: Shape, inputs) -> dict:
    """How judge_g2_batch compares a result row by row: mode numeric (tol of the B=1 unit) / exact (R1, R2: value copies) / margin (U16: p5 margin rule);
    pools {runner key: (own slot of every row, numeric|exact)}: own slots judged per row, every other slot must stay bit-identical to the reference (= the input);
    excluded_rows: U13a rows whose reference router gap (8th - 9th logit, per row at T=1 as gap_rows) <= 0.0625 (tol p3_op.router band); golden rows are chosen
    above the band (gap_rows), so only a synthetic draw can exclude a row."""
    rule = {"mode": "numeric", "pools": {}, "excluded_rows": []}
    if unit in ("R1", "R2"):
        rule["mode"] = "exact"
    elif unit == "U16":
        rule["mode"] = "margin"
    elif unit == "U5":
        s = [int(v) for v in inputs[7].reshape(-1)]
        rule["pools"] = {"mut__ssm_cache": (s, "numeric"), "mut__conv_cache": (s, "exact")}  # conv state = copies of input frames (sim_sdk_units rule)
    elif unit == "U8":
        s = [int(v) for v in inputs[8].reshape(-1)]
        rule["pools"] = {"mut__k_cache": (s, "numeric"), "mut__v_cache": (s, "numeric")}
    elif unit == "U13a":
        gap = u13_row_gaps(inputs[0], inputs[1])
        rule["excluded_rows"] = [b for b, v in enumerate(gap) if v <= ROUTER_GAP_BAND]
        rule["router_gap"] = gap
    return rule


# ====================================================================================================== KN-025: decode shapes of one batched step (on14)
ON14_LEVERS = ("T105_ARGFAST", "T105_DIRECT", "T105_FASTCALL", "T105_HOSTCACHE", "T105_MERGE_AA", "T105_MERGE_AB", "T105_MERGE_GB", "T105_PHASE_LITE", "T105_RELAYOUT",
               "T105_SIGLITE", "T105_VMASK", "T106_ARGPLAN", "T106_COPY_ASYNC", "T106_CONFORM_SKIP")  # handoff/serving/task107/on14.env
ON14_CS_SITES = "U12:decode,ATT:decode"


def batch_decode_calls(B: int) -> list[dict]:
    """Every (unit, shape) one batched decode step calls with the on14 levers, written from Engine._merged_decode (engine.py:1146-1218) / layer_forward
    (engine.py:1112-1120) / logits_row (engine.py:1366-1371) and DEC-090 section 3: GDN layer U2 -> U4 -> R1 -> U5 -> [M_GDN_B = U7 U3 U2 U13a U3] (U7 not a CS site);
    attention layer [M_ATT_A = U2 U8 U9b] -> U10b (every row, no host U21 path) -> R2 -> U11a~cs -> [M_ATT_B~cs = U12~cs U3 U2 U13a U3]; PLE layer 1: U14 per row
    (existing T=1 shape); logits: U15 -> U16 at T=B. Shape names B{B} (+ ~cs where the on14 CS sites cover the unit, with the decode->B{B} site mapping assumed)."""
    s = f"B{B}"
    return [
        {"unit": "U2", "shape": s, "where": "GDN head (engine.py:1161)", "covered_by": ("batch_units", "U2", s)},
        {"unit": "U4", "shape": s, "where": "GDN head (engine.py:1162)", "covered_by": ("batch_units", "U4", s)},
        {"unit": "R1", "shape": s, "where": "GDN head (engine.py:1163)", "covered_by": ("batch_units", "R1", s)},
        {"unit": "U5", "shape": s, "where": "GDN core (engine.py:1167), Mc'", "covered_by": ("batch_units", "U5", s)},
        {"unit": "M_GDN_B", "shape": s, "where": "group U7 U3 U2 U13a U3 (engine.py:1171, _grp_gdn_b :165-167)", "covered_by": ("batch_groups", "M_GDN_B", s),
         "members": [("U7", s), ("U3", s), ("U2", s), ("U13a", s)]},
        {"unit": "M_ATT_A", "shape": s, "where": "group U2 U8 U9b (engine.py:1189-1190, _grp_attn_a :170-175)", "covered_by": ("batch_groups", "M_ATT_A", s),
         "members": [("U2", s), ("U8", s), ("U9b", s)]},
        {"unit": "U10b", "shape": s, "where": "every row (DEC-090 section 3; engine.py:1192-1197 sparse branch)", "covered_by": ("indexer_batch", "U10b", s)},
        {"unit": "R2", "shape": s, "where": "mask on the device (engine.py:1197, T105_VMASK)", "covered_by": ("batch_units", "R2", s)},
        {"unit": "U11a", "shape": s + "~cs", "where": "attention core (engine.py:1198), ATT CS site", "covered_by": ("batch_units", "U11a", s + "~cs")},
        {"unit": "M_ATT_B", "shape": s + "~cs", "where": "group U12~cs U3 U2 U13a U3 (engine.py:1209, _grp_attn_b :178-180), U12 CS site",
         "covered_by": ("batch_groups", "M_ATT_B", s + "~cs"), "members": [("U12", s + "~cs"), ("U3", s), ("U2", s), ("U13a", s)]},
        {"unit": "U14", "shape": "decode", "where": "PLE layer 1, T=1 per row (engine.py:1220-1230; existing sealed shape)", "covered_by": ("ple", "U14", "decode")},
        {"unit": "U15", "shape": s, "where": "logits (engine.py:1369) at T=B", "covered_by": ("batch_units", "U15", s)},
        {"unit": "U16", "shape": s, "where": "logits (engine.py:1370) at T=B", "covered_by": ("batch_units", "U16", s)},
    ]


NOT_DECODE_STEP = ("migration staging -> pool after each prefill (DEC-090 section 2): batch_groups MIG_KV x10 attention layers, MIG_CK x10, MIG_GDN x1 per request, "
                   "shapes B{B}_r0 / B{B}_r{B-1}",
                   "prefill: sealed B=1 programs on the staging state (DEC-090 section 1, no new shape)")
# What one full on14 batched decode step still lacks after every shape above is written (evidence file:line; none of it is in this module):
STILL_MISSING = (
    "NPU G2 of the 13 batch units, 3 groups, 3 migration kernels (only U9b / U10b ran, VER-6/7); group G2 uses kernels/run_group_unit.py (new, not run)",
    "engine decode_batch over the pool (alternative A): pool + staging residents, RequestState[B], decode_batch / logits per row; engine/batch_engine.py is "
    "alternative B only (batch_engine.py:9-14)",
    "GroupKern / Runtime.group build members at shape 'decode' only (engine.py:341, 807, 824): batch groups need the B{B} member shapes",
    "T106_CS_SITES limited to the shape name 'decode' (engine.py:78-85, cs_hit :89-94): B{B} shapes need the site mapping, else non-cs kernels",
    "_hdev memo key has no row / slot (engine.py:1238); enumerate_shapes has no batch shapes (engine.py:909-964, KN-025)",
    "_check_collectives is the B=1 static table (engine.py:1421-1432); U11a B>1 implicit chip reduce to be counted in a B2 trace (DEC-090 Rationale)",
    "U14 PLE per row at T=1 and per-row logits top-k (engine.py:1220-1230, 1366-1371 are single-request)",
    "B3 engine 4-step run (flush 0, RSS, compile failures 0) with B2 / B4",
)


# ====================================================================================================== UNITS
_HC_TOL = tuple(("p4_layer", lt, "hc_out.rel_l2") for lt in ("indexed_attention", "linear_attention", "linear_attention_ple")) + tuple(
    ("p4_layer", lt, "rel_max_loose", "hc_out") for lt in ("indexed_attention", "linear_attention", "linear_attention_ple"))
# tol_keys = the B=1 unit's tol_keys, copied (kernel modules are loaded lazily); sim_batch_units --units-dry checks equality with the base UnitSpec
TOL_KEYS = {
    "U2": _HC_TOL,  # hc.py:616
    "U3": _HC_TOL,  # hc.py:629
    "U15": (("p3_op", "rmsnorm_linear_bf16_small_ops", "rule"),) + _HC_TOL,  # hc.py:642
    "U4": (("p3_op", "gdn_block", "rel_l2"), ("p4_layer", "linear_attention", "rel_max_loose", "block_out")),  # bf16_variants.py:1798
    "U7": (("p3_op", "gdn_block", "rel_l2"), ("p4_layer", "linear_attention", "rel_max_loose", "block_out")),  # :1805
    "U12": (("p3_op", "sparse_attn_block", "rel_l2"), ("p4_layer", "indexed_attention", "rel_max_loose", "block_out")),  # :1819
    "U13a": (("p3_op", "moe_fp8_experts", "rel_l2"), ("p4_layer", "linear_attention", "rel_max_loose", "mlp_out")),  # :1826
    "U16": (("p5_model", "margin_m"),),  # :1855
    "R1": (), "R2": (),  # relayout.py:107, 110 (exact copies)
    "U5": (("p3_op", "gdn_block", "rel_l2"), ("p4_layer", "linear_attention", "rel_max_loose", "block_out")),  # sdk_units.py:1225
    "U8": (("p3_op", "sparse_attn_block", "rel_l2"), ("p4_layer", "indexed_attention", "rel_max_loose", "block_out")),  # bf16_variants.py:1812
    "U11a": (("p3_op", "sparse_attn_block", "rel_l2"), ("p4_layer", "indexed_attention", "rel_max_loose", "block_out")),  # attention.py:215
}
COLLECTIVES = {"U2": 0, "U3": 0, "U15": 0, "U4": 0, "U7": 1, "U12": 1, "U13a": 1, "U16": 0, "R1": 3, "R2": 0, "U5": 1, "U8": 0, "U11a": 0}  # = B=1 decode value
BASE_UNIT = {"U2": ("hc", "U2"), "U3": ("hc", "U3"), "U15": ("hc", "U15"), "U4": ("bf16_variants", "U4"), "U7": ("bf16_variants", "U7"), "U12": ("bf16_variants", "U12"),
             "U13a": ("bf16_variants", "U13a"), "U16": ("bf16_variants", "U16"), "R1": ("relayout", "R1"), "R2": ("relayout", "R2"), "U5": ("sdk_units", "U5"),
             "U8": ("bf16_variants", "U8"), "U11a": ("attention", "U11a")}
_KIND = {"U2": "N", "U3": "N", "U15": "N", "U4": "V", "U7": "V", "U12": "V", "U13a": "V", "U16": "V", "R1": "N", "R2": "N", "U5": "S", "U8": "V", "U11a": "S"}
_SRC = ("DEC-090 sections 1, 3", "handoff/serving/task107/BATCH_DESIGN_DRAFT.md sections 1-3, 6")


def _spec(unit: str, shapes: tuple, build, make, ref, notes: str, sources: tuple) -> UnitSpec:
    return UnitSpec(unit=unit, kind=_KIND[unit], shapes=shapes, build=build, make_inputs=make, reference=ref, tol_keys=TOL_KEYS[unit],
                    collectives_per_call=COLLECTIVES[unit], collectives_by_shape={s.name: COLLECTIVES[unit] for s in shapes}, weight_layout_notes=notes,
                    sources=sources + _SRC)


UNITS: dict[str, UnitSpec] = {
    u: _spec(u, _tokenwise_shapes(u), _tokenwise_build(u), _tokenwise_make(u), _tokenwise_reference(u),
             f"weights / layouts of the B=1 unit {TOKENWISE[u][0]}.{TOKENWISE[u][1]}; row-axis arguments {list(TOKENWISE[u][2])} hold B decode rows.",
             (f"kernels/{TOKENWISE[u][0]}.py UNITS[{TOKENWISE[u][1]!r}] at T=B",))
    for u in TOKENWISE
}
UNITS["U5"] = _spec("U5", _u5_shapes(), build_u5b, make_inputs_u5b, reference_u5b,
                    "conv_weight as the B=1 unit; ssm_cache f32[Mc'=1+30B,32,128,128] (Hv-sharded), conv_cache bf16[Mc',3,8192]; slot 1 + 30b + gdn_ordinal; gather = scatter = own slots.",
                    ("kernels/sdk_units.py:449-505, 691-697, 812-852",))
UNITS["U8"] = _spec("U8", _u8_shapes(), build_u8b, make_inputs_u8b, reference_u8b,
                    "weights as the B=1 unit; k/v cache bf16[B*32769,1,2,256] (host form of [Nb,Bs,Hkv.o,Hkv.i,Dh]); kv_scatter_index i32[1,B] = b*32769 + p + 1.",
                    ("kernels/bf16_variants.py:295-376, 948-957, 1551-1599",))
UNITS["U11a"] = _spec("U11a", _u11a_shapes(), build_u11ab, make_inputs_u11ab, reference_u11ab,
                      "no weights; q [B,4096] replicated (~cs), k/v cache bf16[B*32769,1,2,256], kv_gather_index i32[B,2056] pool slots (DUMMY = b*32769), mask bool[B,1,2056].",
                      ("kernels/attention.py:53-88, 163-211", "SDK common/attention/config.py:47-56 (ALLOW_REDUCE_BY_VE_CLUSTER_CHIP_REDUCE = batch_size == 1)"))
