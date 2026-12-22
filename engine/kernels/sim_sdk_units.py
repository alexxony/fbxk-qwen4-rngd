# Run (server, submitted by the conductor; host simulator on CPU, no NPU):
#   /root/ksh/tools/job run -n t103_sim_sdk --npu none --rss-cap 24G --timeout 60m --task TASK-103 -- bash /root/ksh/handoff/serving/task103/run_sim_sdk_units.sh
#   golden inputs (real layer activations + converter layout files): add `--golden --input M0` (U5/U6 layer 2, U13r layer 2, U1/U17/U20 final golden).
#   one unit/shape per job: `--units U6 --shapes P1024`; extra edge cases (padded tail, continuation, row boundaries): `--variants`.
"""TASK-103 P3 host-simulator check of sdk_units.py (design P1_DESIGN_DRAFT.md v2.2 units U1, U5, U6, U13r, U17, U20, U22).

For every (unit, shape): build the kernel (`UNITS[u].build`), call it through `furiosa.torch.kernel` on CPU tensors (host simulator, `set_multi_chip(2)` first), and compare
with the HF reference of sdk_units.py (`reference`, independent of the kernel code, KN-002). The judgement helpers are the repo's judge/judge.py functions (single source of the
rules): `judge_exact` (zero error), `judge_numeric` (rel_l2 / rel_max_loose), `judge_router` (top-8 set, gap band 0.0625), `judge_slots_preserved` (previous slots bit-identical).
Thresholds come from the pinned tol file (sha256 6f91ae73...) through `UnitSpec.tol_keys`; nothing is changed or added:
  U1 / U20 / U22  exact (tol exact_checks: embedding gather, state slots)                                 zero error
  U5 / U6         p3_op.gdn_block.rel_l2 (0.029) and p4_layer.linear_attention.rel_max_loose.block_out (0.091)   core output and ssm state;
                  conv state = copies of input rows -> exact; every slot the call must not write -> bit-identical (state_preserve)
  U13r            judge_router (selection), router weights rel_l2 <= p3_op.moe_fp8_experts.rel_l2 (0.085, the block the router belongs to) on tokens outside the gap band
  U17             p4_layer.indexed_attention.hc_out.rel_l2 (0.03) / rel_max_loose.hc_out (0.042) (small-op rule: the threshold of the block the op belongs to)
The kernel is called on a clone of the mutated inputs (U5 4,5; U6 5,6; U22 all) because the simulator mutates its arguments in place; the reference sees the pristine inputs.
Also counted for real: explicit collectives in the built kernel DSL text vs the UnitSpec value of the shape; kernel calls made; token / row counts. Every step is written to --out
immediately (atomic replace). Exit codes: 0 all judged checks pass, 1 a check or step failed, 2 tol sha mismatch. Simulator PASS is not NPU evidence (KN-002, KN-006).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "judge"))

import sim_bf16_variants as SB  # noqa: E402  (Report, sha256_file, tol_at, load_layer_state: same file-format helpers as the bf16 simulator)
import judge  # noqa: E402

OUT_DEFAULT = "/root/ksh/handoff/serving/task103/out/sim_sdk_units.json"
DEFAULT_SHAPES = {"U1": ["decode", "P256"], "U5": ["decode"], "U6": ["P256"], "U13r": ["decode", "P256"], "U17": ["decode"], "U20": ["P256"], "U22": ["kv", "ck", "gdn", "ple"]}
FULL_SHAPES = {"U1": ["decode", "P256", "P1024", "P2048"], "U5": ["decode"], "U6": ["P256", "P1024", "P2048"], "U13r": ["decode", "P256", "P1024", "P2048"], "U17": ["decode"],
               "U20": ["P256", "P1024", "P2048"], "U22": ["kv", "ck", "gdn", "ple"]}
MUTATED_INPUTS = {"U5": (4, 5), "U6": (5, 6)}  # positional indices of the in-place caches; U22: all inputs
COLLECTIVE_RE = re.compile(r"\b(all_reduce|all_gather|reduce_scatter|all_to_all|chip_shuffle)\b")
UNIT_LAYER = {"U1": "shared", "U5": "gdn", "U6": "gdn", "U13r": "moe", "U17": "MTP0", "U20": None, "U22": None}
UNIT_PREFIXES = {"U1": ("embed_tokens.",), "U5": ("lin_in.", "lin_out.", "gdn.", "attn_hyper_connection.", "mlp_hyper_connection."),
                 "U6": ("lin_in.", "lin_out.", "gdn.", "attn_hyper_connection.", "mlp_hyper_connection."),
                 "U13r": ("moe.router_weight", "attn_hyper_connection.", "mlp_hyper_connection."), "U17": ("pre_fc_norm_embedding.", "pre_fc_norm_hidden.", "fc_embedding.", "fc_hidden.")}
COUNTERS = {"kernel_calls": 0, "reference_calls": 0}


def chk(name, measured, threshold, ok, **extra) -> dict:
    return {"name": name, "measured": measured, "threshold": threshold, "ok": bool(ok), **extra}


def from_judge(prefix: str, res: dict) -> list[dict]:
    return [{"name": f"{prefix}.{c['name']}", "measured": c["measured"], "threshold": c["threshold"], "ok": bool(c["pass"]),
             **{k: v for k, v in c.items() if k not in ("name", "measured", "threshold", "pass")}} for c in res["checks"]]


def keys_with_prefix(manifest: dict, unit: str, prefixes) -> list[str]:
    seen = list(dict.fromkeys(e["out_key"] for e in manifest["units"][unit]["entries"]))
    return [k for k in seen if any(k.startswith(p) for p in prefixes)]


class GoldenFiles:
    """golden_v1 tensors as runner/run_unit.py `load_golden` hands them to make_inputs (kind layer: layer file + embed_out + prev_hc_out; kind final: final.pt + embed_out + layer-39 hc_out)."""

    def __init__(self, args):
        import torch

        self.torch, self.args = torch, args

    def _pt(self, f: str):
        return self.torch.load(os.path.join(self.args.golden_dir, self.args.input, f), weights_only=True)

    def layer(self, idx: int) -> dict:
        out = dict(self._pt(f"layer_{idx:02d}.pt"))
        out.setdefault("embed_out", self._pt("embed.pt")["embed_out"])
        if idx >= 1:
            out["prev_hc_out"] = self._pt(f"layer_{idx - 1:02d}.pt")["hc_out"]
        return out

    def final(self) -> dict:
        out = dict(self._pt("final.pt"))
        out.setdefault("embed_out", self._pt("embed.pt")["embed_out"])
        out["hc_out"] = self._pt("layer_39.pt")["hc_out"]
        return out


def clone_for_kernel(unit: str, inputs):
    import torch

    mut = MUTATED_INPUTS.get(unit)
    return tuple(t.clone() if isinstance(t, torch.Tensor) and (unit == "U22" or (mut is not None and i in mut)) else t for i, t in enumerate(inputs))


def gold_rows(t, T: int, n_real: int):
    t = t[0] if t.dim() == 3 else t
    return t[-1:] if T == 1 else t[:n_real]


# ------------------------------------------------------------------------------------------------------------------------------ per-unit judgement
def judge_u1(shape, inputs, got, ref, tol, ctx) -> tuple[list, dict]:
    checks, metrics = [], {}
    for k in ("out0", "out1"):
        checks += from_judge(f"{k}", judge.judge_exact(got[k], ref[k]))
    if ctx.get("gold_embed") is not None:
        g, n = ctx["gold_embed"], int(ctx["gold_embed"].shape[0])
        checks += from_judge("out0_vs_golden_embed_out", judge.judge_exact(got["out0"][:n], g))
        metrics["golden_rows_compared"] = n
    metrics["tokens"] = int(inputs[1].numel())
    return checks, metrics


def judge_u20(shape, inputs, got, ref, tol, ctx):
    checks = from_judge("out0", judge.judge_exact(got["out0"], ref["out0"]))
    return checks, {"row": int(inputs[1][0]), "rows": int(inputs[0].shape[0])}


def judge_u22(shape, inputs, got, ref, tol, ctx):
    checks, metrics = [], {}
    for k, t in ref.items():
        checks += from_judge(k, judge.judge_exact(got[k], t))
    nonzero = [int((t != 0).sum()) for t in inputs]
    # precondition (counted): the input state was NONZERO, so an exact-zero result proves the kernel wrote it
    checks.append(chk("precondition_input_state_nonzero_elements", sum(nonzero), "> 0", sum(nonzero) > 0))
    metrics["input_nonzero_elements"] = nonzero
    return checks, metrics


def judge_u17(shape, inputs, got, ref, tol, ctx):
    import torch

    spec = ctx["spec"]
    rel_l2 = SB.tol_at(tol, spec.tol_keys[1])
    rel_max = SB.tol_at(tol, spec.tol_keys[2])
    checks = from_judge("out0", judge.judge_numeric(got["out0"], ref["out0"], rel_l2, rel_max))
    a, b = got["out0"].contiguous().view(torch.int16), ref["out0"].contiguous().view(torch.int16)
    return checks, {"bit_equal_elements": int((a == b).sum()), "elements": int(b.numel())}


def judge_gdn(shape, inputs, got, ref, tol, ctx):
    import torch

    spec, unit = ctx["spec"], ctx["unit"]
    rel_l2 = SB.tol_at(tol, spec.tol_keys[0])
    rel_max = SB.tol_at(tol, spec.tol_keys[1])
    T = int(shape.params["T"])
    valid = int(inputs[4].sum()) if unit == "U6" else T
    ssm_i, conv_i = (4, 5) if unit == "U5" else (5, 6)
    gather, scatter = inputs[-2], inputs[-1]
    checks, metrics = [], {"valid_rows": valid}
    checks += from_judge("core", judge.judge_numeric(got["out0"][:valid], ref["out0"][:valid], rel_l2, rel_max))
    checks += from_judge("ssm_state", judge.judge_numeric(got["mut__ssm_cache"], ref["mut__ssm_cache"], rel_l2, rel_max))
    checks += from_judge("conv_state", judge.judge_exact(got["mut__conv_cache"], ref["mut__conv_cache"]))
    written = sorted(set(int(s) for s in scatter.tolist()))
    keep = [s for s in range(inputs[ssm_i].shape[0]) if s not in written]
    checks += from_judge("ssm_slots_preserved", judge.judge_slots_preserved(inputs[ssm_i], got["mut__ssm_cache"], 0, keep))
    checks += from_judge("conv_slots_preserved", judge.judge_slots_preserved(inputs[conv_i], got["mut__conv_cache"], 0, keep))
    checks.append(chk("gather_slot_in_range", int(gather[0]), f"< {inputs[ssm_i].shape[0]}", int(gather[0]) < inputs[ssm_i].shape[0]))
    metrics.update({"written_slots": written, "preserved_slots_checked": len(keep), "ssm_core_max_abs_ref": float(ref["out0"].abs().max())})
    return checks, metrics


def judge_u13r(shape, inputs, got, ref, tol, ctx):
    import torch

    spec = ctx["spec"]
    rel_l2 = SB.tol_at(tol, ("p3_op", "moe_fp8_experts", "rel_l2"))
    full = ctx["router_ref"]  # HF logits / scores / idx of the same inputs
    n = int(ctx.get("n_real", inputs[0].shape[0]))
    logits, ref_idx = full["logits"][:n], full["idx"][:n]
    got_idx = got["out1"][:n].long()
    checks = from_judge("selection_vs_hf_router", judge.judge_router(logits, ref_idx, got_idx))
    top = logits.double().topk(9, dim=-1).values
    band = (top[:, 7] - top[:, 8]) <= judge.ROUTER_GAP_BAND
    T = n

    def dense(s, i):
        d = torch.zeros(T, logits.shape[-1], dtype=torch.float64)
        d.scatter_(1, i.long(), s.double())
        return d

    rd, gd = dense(full["scores"][:n], ref_idx), dense(got["out0"][:n], got_idx)
    same = ((rd > 0) == (gd > 0)).all(-1)
    keep = same  # identical top-8 sets: the weights are comparable whether or not the token is in the gap band (the band only exempts a differing SET)
    metrics = {"tokens": T, "band_tokens": int(band.sum()), "set_equal_tokens": int(same.sum()), "judged_weight_tokens": int(keep.sum())}
    if int(keep.sum()) > 0:
        m = judge.tensor_metrics(gd[keep], rd[keep])
        metrics["weights_rel_l2"], metrics["weights_rel_max"] = m["rel_l2"], m["rel_max"]
        checks.append(chk("weights_rel_l2", m["rel_l2"], rel_l2, m["rel_l2"] <= rel_l2))
    else:
        # no token has the HF top-8 set: acceptable only if every such token is inside the gap band (selection check above already passed then); recorded as not judged
        all_band = bool(band[~same].all())
        metrics["weights_not_judged"] = "all tokens differ from the HF top-8 set inside the gap band"
        checks.append(chk("weights_judged_tokens", 0, "every set-mismatched token inside the gap band", all_band))
    wsum = got["out0"][:n].double().sum(-1)
    checks.append(chk("weights_sum_to_one_max_dev", float((wsum - 1).abs().max()), 0.02, float((wsum - 1).abs().max()) <= 0.02, note="softmax over the top-8 sums to 1 up to bf16 rounding (8 values x 2^-9)"))
    if ctx.get("gold_idx") is not None:
        gi = ctx["gold_idx"][:n]
        checks += from_judge("selection_vs_golden", judge.judge_router(ctx["gold_logits"][:n], gi, got_idx))
        metrics["golden_rows"] = int(gi.shape[0])
    return checks, metrics


JUDGES = {"U1": judge_u1, "U5": judge_gdn, "U6": judge_gdn, "U13r": judge_u13r, "U17": judge_u17, "U20": judge_u20, "U22": judge_u22}


def negative_controls(unit, shape, inputs, got, ref, tol, ctx, SU) -> list[dict]:
    """Feed the SAME judge a deliberately wrong value: every control must be detected (some check fails)."""
    import torch

    out = []

    def det(name, checks):
        out.append({"name": name, "detected": any(not c["ok"] for c in checks)})

    if unit in ("U5", "U6"):
        bad_in = list(inputs)
        bad_in[3] = inputs[3] * 0.5  # beta halved
        bad_ref = SU.UNITS[unit].reference(shape, tuple(bad_in))
        det("reference_with_beta_halved", judge_gdn(shape, inputs, got, bad_ref, tol, ctx)[0])
        stray = {k: v.clone() for k, v in got.items()}
        written = {int(s) for s in inputs[-1].tolist()}
        spare = next(s for s in range(stray["mut__ssm_cache"].shape[0]) if s not in written and s != int(inputs[-2][0]))
        stray["mut__ssm_cache"][spare] += 1.0  # a stray write into a slot the call must not touch
        det("stray_write_into_unused_slot", judge_gdn(shape, inputs, stray, ref, tol, ctx)[0])
    elif unit == "U1":
        bad = {k: v.clone() for k, v in got.items()}
        bad["out0"][0, 0] += 1.0
        det("embedding_row_element_changed", judge_u1(shape, inputs, bad, ref, tol, ctx)[0])
    elif unit == "U20":
        bad = {"out0": got["out0"].roll(1, -1)}
        det("row_rolled", judge_u20(shape, inputs, bad, ref, tol, ctx)[0])
    elif unit == "U17":
        bad = {"out0": (got["out0"].float() * 1.05).to(torch.bfloat16)}
        det("output_scaled_by_1.05", judge_u17(shape, inputs, bad, ref, tol, ctx)[0])
    elif unit == "U13r":
        n = int(ctx.get("n_real", inputs[0].shape[0]))
        full = ctx["router_ref"]
        top = full["logits"][:n].double().topk(9, dim=-1).values
        outside = ((top[:, 7] - top[:, 8]) > judge.ROUTER_GAP_BAND).nonzero().flatten()
        if int(outside.numel()) > 0:
            ids = got["out1"].clone()
            t = int(outside[0])
            ids[t, 0] = ids[t, 1]  # duplicate id: a wrong selection outside the gap band
            bad = {"out0": got["out0"], "out1": ids}
            det("duplicate_expert_id_outside_band", judge_u13r(shape, inputs, bad, None, tol, ctx)[0])
    elif unit == "U22":
        bad = {k: v.clone() for k, v in got.items()}
        k0 = next(k for k in bad if k.startswith("mut__"))
        bad[k0].reshape(-1)[0] = 1
        det("state_element_left_nonzero", judge_u22(shape, inputs, bad, ref, tol, ctx)[0])
    return out


# ------------------------------------------------------------------------------------------------------------------------------ one case
def run_case(rep, args, tol, SU, unit, shape, manifest, gold, ft) -> bool:
    import torch

    spec = SU.UNITS[unit]
    name = f"{unit}/{shape.name}"
    t0 = time.time()
    layer_state, golden, ctx, extra = None, None, {"spec": spec, "unit": unit}, {}
    try:
        if args.golden:
            lay = UNIT_LAYER[unit]
            if unit in ("U1", "U17", "U20"):
                golden = gold.final()
            elif unit in ("U5", "U6"):
                golden = gold.layer(args.gdn_layer)
            elif unit == "U13r":
                golden = gold.layer(args.moe_layer)
            if lay is not None:
                lunit = {"gdn": f"L{args.gdn_layer:02d}", "moe": f"L{args.moe_layer:02d}"}.get(lay, lay)
                keys = keys_with_prefix(manifest, lunit, UNIT_PREFIXES[unit])
                layer_state = SB.load_layer_state(args.layout_dir, manifest, lunit, keys)
                unver = sorted({e["out_key"] for e in manifest["units"][lunit]["entries"] if e["out_key"] in keys and e.get("unverified")})
                rep.step(f"{name}:layer_state", True, unit_file=lunit, keys=len(keys), unverified_keys_used=unver)
        t_in = time.time()
        inputs = spec.make_inputs(shape, layer_state, golden)
        make_s = time.time() - t_in
        T = int(shape.params["T"]) if "T" in shape.params else 1
        if golden is not None:
            tg = int((golden["embed_out"] if unit in ("U1", "U17", "U20") else golden["block_out"]).shape[-2])
            ctx["n_real"] = 1 if T == 1 else min(tg, T)
            if unit == "U1":
                ctx["gold_embed"] = gold_rows(golden["embed_out"], T, ctx["n_real"]).to(torch.bfloat16)
            if unit == "U13r":
                ctx["gold_idx"], ctx["gold_logits"] = gold_rows(golden["router_topk_idx"], T, ctx["n_real"]), gold_rows(golden["router_logits"], T, ctx["n_real"])
        t_b = time.time()
        built = spec.build(shape)
        build_s = time.time() - t_b
        dsl = getattr(built, "dsl", "")
        counted = len(COLLECTIVE_RE.findall(dsl)) if dsl else None
        design, design_src = spec.collectives_for(shape.name)
        rep.step(f"{name}:build", True, seconds=round(build_s, 2), dsl_chars=len(dsl), dsl_collective_mentions=counted, design_collectives=design, design_source=design_src)
        kin = clone_for_kernel(unit, inputs)
        op = ft.kernel(built)
        t_k = time.time()
        raw = op(*kin)
        COUNTERS["kernel_calls"] += 1
        kern_s = time.time() - t_k
        got = SU.OBSERVE[unit](shape, kin, raw)
        t_r = time.time()
        with torch.no_grad():
            ref = spec.reference(shape, inputs)
            if unit == "U13r":
                ctx["router_ref"] = SU.router_reference_full(inputs)
        COUNTERS["reference_calls"] += 1
        ref_s = time.time() - t_r
    except Exception as e:  # noqa: BLE001
        rep.step(name, False, judged=False, error=f"{type(e).__name__}: {e}"[:1500], traceback=traceback.format_exc()[-3500:], seconds=round(time.time() - t0, 2))
        return False
    try:
        for k in ref:
            if k not in got:
                raise KeyError(f"kernel output key {k} missing; got {sorted(got)}")
            if tuple(got[k].shape) != tuple(ref[k].shape) or got[k].dtype != ref[k].dtype:
                raise ValueError(f"{k}: kernel {got[k].dtype} {tuple(got[k].shape)} != reference {ref[k].dtype} {tuple(ref[k].shape)}")
        checks, metrics = JUDGES[unit](shape, inputs, got, ref, tol, ctx)
    except Exception as e:  # noqa: BLE001
        rep.step(name, False, judged=False, error=f"judge: {type(e).__name__}: {e}"[:1500], traceback=traceback.format_exc()[-3500:], seconds=round(time.time() - t0, 2))
        return False
    finite = {k: int((~torch.isfinite(v)).sum()) for k, v in got.items() if v.is_floating_point()}
    checks.append(chk("kernel_outputs_finite", sum(finite.values()), 0, sum(finite.values()) == 0, by_tensor=finite))
    if counted is not None:
        checks.append(chk("dsl_collective_mentions_vs_design", counted, design, counted == design,
                          note="regex count over Kernel.dsl; a mismatch may be a DSL spelling/inlining difference, check the dsl text before concluding"))
    nc = negative_controls(unit, shape, inputs, got, ref, tol, ctx, SU) if not args.no_negative_controls else []
    if nc:
        checks.append(chk("negative_controls_detected", sum(1 for c in nc if c["detected"]), len(nc), all(c["detected"] for c in nc),
                          note="each control feeds the judge a deliberately wrong value; a judge that cannot fail proves nothing", controls=nc))
    ok = all(c["ok"] for c in checks)
    rep.step(name, ok, judged=True, checks=checks, metrics=metrics, golden_mode=bool(args.golden), seconds=round(time.time() - t0, 2), make_inputs_s=round(make_s, 2),
             build_s=round(build_s, 2), kernel_s=round(kern_s, 2), reference_s=round(ref_s, 2))
    return ok


def variants(SU, unit: str):
    from spec import Shape

    p = SU.UNITS[unit].shapes[0].params
    if unit == "U6":
        base = {"T": 256, "Mc": SU.GDN_MC, "chips": 2, "chunk": SU.GDN_CHUNK, "solver": "f32"}
        slow = {**base, "decay_scale": 0.001}  # carried state survives (HF init range decays it to ~0 within a few tokens)
        return [Shape("P256_cont", {**base, "cont": True}), Shape("P256_v200", {**base, "valid": 200}), Shape("P256_v70", {**base, "valid": 70}),
                Shape("P256_v200_cont", {**base, "valid": 200, "cont": True}), Shape("P256_slow", slow), Shape("P256_cont_slow", {**slow, "cont": True}),
                Shape("P256_v70_cont_slow", {**slow, "valid": 70, "cont": True}), Shape("P256_cont_slow_big", {**slow, "cont": True, "state_std": 2.0}),
                Shape("P256_v70_cont_slow_big", {**slow, "valid": 70, "cont": True, "state_std": 2.0})]
    if unit == "U5":
        return [Shape("decode_slot0", {**p, "slot": 0}), Shape("decode_slot29", {**p, "slot": 29}), Shape("decode_slow", {**p, "decay_scale": 0.001}),
                Shape("decode_slow_big", {**p, "decay_scale": 0.001, "state_std": 2.0})]
    if unit == "U20":
        return [Shape(f"P256_row{r}", {"T": 256, "chips": 2, "row": r}) for r in (0, 127, 128, 255)]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--units", default="U1,U5,U6,U13r,U17,U20,U22")
    ap.add_argument("--shapes", default=None, help="comma list of shape names; default per unit: " + json.dumps(DEFAULT_SHAPES))
    ap.add_argument("--full", action="store_true", help="all compiled UnitSpec shapes (P1024, P2048 ...): " + json.dumps(FULL_SHAPES))
    ap.add_argument("--variants", action="store_true", help="extra edge-case shapes (U6 continuation / padded tail, U5 slots, U20 row boundaries)")
    ap.add_argument("--no-negative-controls", action="store_true", help="skip the deliberately-wrong-value controls (default: run them, each must be detected)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tol", default=SB.TOL_DEFAULT)
    ap.add_argument("--golden", action="store_true", help="real layer activations (golden_v1) and converter chip files")
    ap.add_argument("--golden-dir", default=SB.GOLDEN_DEFAULT)
    ap.add_argument("--layout-dir", default=SB.LAYOUT_DEFAULT)
    ap.add_argument("--snapshot", default=SB.SNAPSHOT_DEFAULT)
    ap.add_argument("--input", default="S0", help="golden input name (S0..S7 128 tokens, M0 700, L0 4608, L1 3000, L2 2200)")
    ap.add_argument("--gdn-layer", type=int, default=2)
    ap.add_argument("--moe-layer", type=int, default=2)
    args = ap.parse_args()

    rep = SB.Report(args.out, sys.argv)
    rep.doc["script"] = "sim_sdk_units.py"
    if not os.path.isfile(args.tol) or SB.sha256_file(args.tol) != SB.TOL_SHA256_EXPECTED:
        rep.step("tol_check", False, error=f"{args.tol} missing or sha256 != {SB.TOL_SHA256_EXPECTED}")
        return 2
    tol = json.load(open(args.tol))
    rep.step("tol_check", True, tol_sha256=SB.TOL_SHA256_EXPECTED, tol_status=tol.get("status"))

    import torch

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    os.environ["QWEN4_SNAPSHOT"] = args.snapshot
    from spec import load_kernel_module

    SU = load_kernel_module("sdk_units")
    import furiosa.torch as ft

    fusion = ft.set_multi_chip(2)  # process-global, before any kernel is built or called (runner/run_unit.py)
    rep.step("env", True, torch=torch.__version__, threads=torch.get_num_threads(), golden=args.golden, input=args.input if args.golden else None,
             FURIOSA_TORCH_PROFILE=os.environ.get("FURIOSA_TORCH_PROFILE"), set_multi_chip=str(fusion), num_chips=2)
    cfg = SU.BV.hf_text_config()
    mism = {**SU.BV.check_hf_config(cfg), **SU.check_sdk_config(cfg)}
    rep.step("config_check", not mism, mismatches={k: [str(a), str(b)] for k, (a, b) in mism.items()})
    if mism:
        return 1

    manifest = json.load(open(os.path.join(args.layout_dir, "layout_manifest.json"))) if args.golden else None
    gold = GoldenFiles(args) if args.golden else None
    all_ok = True
    for unit in [u for u in args.units.split(",") if u]:
        table = FULL_SHAPES if args.full else DEFAULT_SHAPES
        names = args.shapes.split(",") if args.shapes else table[unit]
        by_name = {s.name: s for s in SU.UNITS[unit].shapes}
        if args.variants and not args.shapes:
            by_name.update({s.name: s for s in variants(SU, unit)})
            names = names + [s.name for s in variants(SU, unit)]
        for n in names:
            if n not in by_name:
                rep.step(f"{unit}/{n}", True, judged=False, skipped=f"shape not defined for {unit}")
                continue
            all_ok &= run_case(rep, args, tol, SU, unit, by_name[n], manifest, gold, ft)
    judged = [s for s in rep.doc["steps"] if s.get("judged")]
    rep.doc["summary"] = {"judged_steps": len(judged), "passed": sum(1 for s in judged if s["ok"]), "failed": [s["step"] for s in judged if not s["ok"]],
                          "unjudged_errors": [s["step"] for s in rep.doc["steps"] if s.get("judged") is False and not s["ok"]], "counters": dict(COUNTERS),
                          "all_ok": all_ok and bool(judged)}
    rep.flush()
    print(f"[sim] summary {json.dumps(rep.doc['summary'])}", flush=True)
    return 0 if rep.doc["summary"]["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
