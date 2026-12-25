# Checks of batch_units.py and batch_groups.py (TASK-107 batched decode, DEC-090 gate B1). Not executed by the author except --host-only / --list / --g2-* on the workstation.
# Server files: kernels/{spec,hc,bf16_variants,sdk_units,attention,relayout,indexer,indexer_batch,batch_units,batch_groups,migrate_batch,run_group_unit,judge_g2_batch,
#   sim_batch_units}.py -> /root/ksh/handoff/serving/task107/kernels/, judge/judge.py -> /root/ksh/handoff/serving/task107/judge/.
# Commands (P=/root/ksh/env/conda_torch2606b0/bin/python, D=/root/ksh/handoff/serving/task107; env HF_HUB_OFFLINE=1 FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4):
#   host helpers + shape tables + KN-025 table (no furiosa, no torch kernels):  $P $D/kernels/sim_batch_units.py --host-only --out $D/out/sim_batch_units_host.json
#   UNITS dry run before G2 (real shapes: instantiate + synthetic make_inputs + per-row reference + judge self-test, no kernel call), one job per unit group:
#       $P $D/kernels/sim_batch_units.py --units-dry --units U2 U3 U4 U7 U12 U15 R1 R2 --out $D/out/sim_bu_dry_tok.json
#       $P $D/kernels/sim_batch_units.py --units-dry --units U13a U16 --out $D/out/sim_bu_dry_moe_lm.json
#       $P $D/kernels/sim_batch_units.py --units-dry --units U5 U8 U11a --out $D/out/sim_bu_dry_pool.json
#   batch_groups UNITS, one job each (groups: real sizes, synthetic 256-expert MoE; migration: staging / pool copies at real sizes):
#       $P $D/kernels/sim_batch_units.py --units-dry --units M_GDN_B M_ATT_A M_ATT_B --out $D/out/sim_bu_dry_groups.json
#       $P $D/kernels/sim_batch_units.py --units-dry --units MIG_KV MIG_CK MIG_GDN --out $D/out/sim_bu_dry_mig.json
#   host simulator (kernels on CPU, per-row judge, DEC-090 R-B4 faults a / b / c; migration R-B6 + R-B4 (f)):
#       $P $D/kernels/sim_batch_units.py --sim --units U5 U8 U11a --out $D/out/sim_batch_units_B2.json
#       $P $D/kernels/sim_batch_units.py --sim --units MIG_KV MIG_CK MIG_GDN --shapes B2 B4 --out $D/out/sim_bu_mig.json
"""TASK-107 checks of the batched-decode UNITS in batch_units.py and batch_groups.py.

Modes (results written after every step, atomic; counters are counted values):
  --list / --g2-jobs / --g2-shell  shape table, G2 job commands, runner arguments of one (unit, shape) as shell assignments (used by run_g2_bu.sh). No torch.
  --host-only  pool helpers against DEC-090 section 1 written here (b*32769 + p + 1, Mc' = 1 + 30B, slot 1 + 30b + ordinal; ordinal cross-checked with
               engine/state.py gdn_ordinal by file path), shape tables (B, rows inside the golden length, swap = reversed rows, one dense and one sparse U11a row,
               Nb / Mc' per shape, ~cs shapes carry conform_skip), tol thresholds resolvable for every unit (judge_g2_batch.thresholds), KN-025 table of one
               batched decode step (batch_units.batch_decode_calls) with coverage by UNITS shapes and the list of what is still missing;
               batch_groups: G2 table (--g2-jobs / --g2-shell incl. RUNNER_KIND) and KN-025 coverage; migration self-test (torch only, no furiosa) of every
               MIG_* shape: index vectors == the rule written here (b*32769 + s; b*8193 + g, 4b + j; GDN src = state.gdn_slot, dst = 1 + 30b + state.gdn_ordinal),
               reference == that rule's copy, judge accepts the reference and a host copy from the kernel's index inputs, rejects region b's content written
               one region up and R-B4 (f) (last KV row / last tail row / last GDN slot not written).
  --units-dry  (server CPU, furiosa.tcl) every shape: build (instantiate, no compile, no call), DSL collective sites equal to the B=1 decode build of the same
               kernel, tol_keys / collectives equal to the B=1 UnitSpec, synthetic make_inputs + per-row reference, reference row / pool structure, and a judge
               self-test: judge_g2_batch.judge_rows accepts the reference as output and rejects it with rows 0 <-> 1 swapped (DEC-090 R-B4 (g)) and, for pool
               units, with row 0's own-slot result moved one region up (R-B4 (a)/(c) on the judge side).
               batch_groups groups (M_GDN_B M_ATT_A M_ATT_B~cs): every member instantiated (DSL collective sites recorded against the declared sum, as the
               group runner's warning), input count == body arity == argument sources, member argument indices in range, synthetic make_inputs + per-row
               reference, MUT_ARGS pools change only the own rows (M_ATT_A: KV slot b*32769 + p + 1, ck row b*8193 + p // 4, tail rows 4b..4b+3), no
               router-band row excluded (MLP groups), judge accepts the reference, rejects rows 0 <-> 1 swapped and (M_ATT_A) the KV slot exchange.
               batch_groups migration (MIG_KV MIG_CK MIG_GDN): instantiate (DSL collective sites 0) + the --host-only migration self-test.
  --sim        (server CPU, host simulator after set_multi_chip(2)) the kernels on synthetic distinct rows, judged per row by judge_g2_batch.judge_rows, plus fault
               injections that must be DETECTED: (a) U5 gather / scatter slots of rows 0 and 1 swapped, (b) U11a kv_gather_index of row 0 + 32769,
               (c) U8 kv_scatter_index of row 0 + 32769. U5 runs with decay_scale 0.001 / state_std 2.0 so that the carried state matters.
               Migration MIG_KV / MIG_CK / MIG_GDN (shapes B{B}_r0 / B{B}_r{B-1}: first and last region): kernel output judged by R-B6 (region b == staging,
               other regions' sha256 unchanged, whole pool == reference, out0 == first destination row), plus R-B4 (f) that must be DETECTED: the last entry
               of the destination index (KV: last staging row; ck+tail: last tail row) or of both GDN index vectors (last GDN slot) := the previous entry.
               Groups: no --sim. M_GDN_B / M_ATT_B call U13a (256 experts) which this file never simulates (--sim default U5 U8 U11a), and M_ATT_A calls U9b
               whose host simulation exists only at reduced Gcap 32 / K 4 (sim_indexer_batch.py:11-12); every member already has its own check, the group
               composition is judged per row on the NPU G2 output (run_group_unit.py + judge_g2_batch.py).
Simulator / CPU results only: this does not claim NPU correctness (KN-002, KN-006).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "judge"))

from spec import Shape, load_kernel_module  # noqa: E402

BU = load_kernel_module("batch_units", HERE)
BG = load_kernel_module("batch_groups", HERE)  # no furiosa import at module level


def _mod(unit: str):
    return ("batch_groups", BG) if unit in BG.UNITS else ("batch_units", BU)


TOL_PATH = "/root/ksh/handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json"
TASK_DIR = "/root/ksh/handoff/serving/task107"
REGION = 32768 + 1  # DEC-090 section 1, written here
COLLECTIVE_RE = re.compile(r"\b(all_reduce|all_gather|reduce_scatter|all_to_all|chip_shuffle)\s*\(")  # runner/run_unit.py:66
S0_LEN, L0_LEN, DENSE_MAX_VISIBLE = 128, 4608, 2051

REPORT: dict = {"stage": "sim_batch_units", "steps": {}}
OUT = {"path": None}


def flush():
    if OUT["path"]:
        with open(OUT["path"] + ".tmp", "w", encoding="utf-8") as f:
            json.dump(REPORT, f, indent=1, default=str)
        os.replace(OUT["path"] + ".tmp", OUT["path"])


def step(name: str, **kw):
    REPORT["steps"][name] = kw
    flush()
    print(f"[sim_bu] {name}: {json.dumps(kw, default=str)[:600]}", flush=True)


# ------------------------------------------------------------------------------------------------ G2 table (no torch)
# second G2 round (TASK-107, judge_g2_bu.json: every golden row of U13a B2/B4, M_GDN_B B2/B4, M_ATT_B B2~cs inside the router band -> 0 judged rows): the golden rows of
# the MoE units are now chosen above the band (batch_units.gap_rows), so every shape of these units runs again under a new job name / result tag (run_g2_all.sh skips
# job names that ran, run_g2_bu.sh refuses to overwrite out/g2_<unit>_<shape>.json).
G2_TAG = {"U13a": "_r2", "M_GDN_B": "_r2", "M_ATT_B": "_r2"}


def g2_jobs() -> list[str]:
    out = []
    for mod in (BU, BG):
        for u, spec in mod.UNITS.items():
            for sh in spec.shapes:
                t = G2_TAG.get(u, "")
                name = f"t107_g2_{u}_{sh.name.replace('~', '_')}{t}"
                out.append(f"/root/ksh/tools/job run -n {name} --npu npu4,npu5 --timeout 10m --rss-cap 24G --task TASK-107 -- bash {TASK_DIR}/run_g2_bu.sh --unit {u} --shape '{sh.name}'"
                           + (f" --tag {t}" if t else ""))
    return out


def g2_shell(unit: str, shape: str) -> str:
    mname, mod = _mod(unit)
    if unit not in mod.UNITS:
        raise SystemExit(f"unknown unit {unit!r}; units {sorted(BU.UNITS) + sorted(BG.UNITS)}")
    names = [s.name for s in mod.UNITS[unit].shapes]
    if shape not in names:
        raise SystemExit(f"unit {unit} has no shape {shape!r}; shapes {names}")
    a = mod.G2_ARGS[unit]
    v = {"MODULE": mname, "RUNNER_KIND": BG.RUNNER_KIND.get(unit, "unit"), "GOLDEN": "0" if a is None else "1", "LAYER": "" if a is None else a["layer"],
         "KIND": "" if a is None else a["golden_kind"], "INPUT_SET": "" if a is None else a["input_set"], "STATE_PREFIX": "" if a is None else a["state_prefix"],
         "LAYER_TYPE": mod.g2_layer_type(unit) or ""}
    return "\n".join(f"{k}={shlex.quote(x)}" for k, x in v.items())


# ------------------------------------------------------------------------------------------------ host-only
def _load_state_py():
    import importlib.util

    path = os.path.join(HERE, "..", "engine", "state.py")
    sp = importlib.util.spec_from_file_location("t107_state_check", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod, os.path.abspath(path)


def check_host(tol_path: str):
    bad = []
    for B in BU.BATCH_SIZES:
        for b in range(B):
            for p in (0, 1, 4351, 32767):
                if BU.kv_slot(b, p) != b * REGION + p + 1 or not b * REGION < BU.kv_slot(b, p) < (b + 1) * REGION:
                    bad.append(("kv_slot", B, b, p))
            if BU.kv_dummy(b) != b * REGION:
                bad.append(("kv_dummy", B, b))
        gdn_layers = [l for l in range(40) if (l + 1) % 4 != 0]
        slots = [BU.gdn_pool_slot(b, l, B) for b in range(B) for l in gdn_layers]
        if BU.gdn_pool_size(B) != 1 + 30 * B or len(set(slots)) != len(slots) or min(slots) != 1 or max(slots) != BU.gdn_pool_size(B) - 1:
            bad.append(("gdn_pool", B, min(slots), max(slots), len(set(slots))))
    raises = {}
    for label, fn in (("p=32768", lambda: BU.kv_slot(0, 32768)), ("attention layer 3", lambda: BU.gdn_ordinal(3)), ("row 2 of B=2", lambda: BU.gdn_pool_slot(2, 0, 2))):
        try:
            fn()
            raises[label] = False
        except ValueError:
            raises[label] = True
    st, st_path = _load_state_py()
    ord_bad = [l for l in range(40) if (l + 1) % 4 != 0 and BU.gdn_ordinal(l) != st.gdn_ordinal(l)]
    b1_slot_bad = [l for l in range(40) if (l + 1) % 4 != 0 and BU.gdn_pool_slot(0, l, 1) != st.gdn_slot(l)]  # B=1 pool = the sealed slot rule
    ok = not bad and all(raises.values()) and not ord_bad and not b1_slot_bad
    step("host_pool_helpers", mismatches=bad, out_of_range_raises=raises, state_py=st_path, ordinal_mismatch_layers=ord_bad, b1_slot_mismatch_layers=b1_slot_bad, **{"pass": ok})

    rows_bad = []
    for u, spec in BU.UNITS.items():
        names = {s.name for s in spec.shapes}
        if set(spec.collectives_by_shape) != names:
            rows_bad.append((u, "collectives_by_shape keys"))
        for s in spec.shapes:
            r = tuple(s.params["rows"])
            B = len(r)
            if B not in BU.BATCH_SIZES or len(set(r)) != B:
                rows_bad.append((u, s.name, "B / distinct rows"))
            limit = L0_LEN if u == "U11a" else S0_LEN
            if max(r) >= limit or min(r) < 0:
                rows_bad.append((u, s.name, f"rows outside golden length {limit}"))
            base = s.name.replace("~cs", "")
            if base.endswith("_swap"):
                other = next((t for t in spec.shapes if t.name == s.name.replace("_swap", "")), None)
                if other is None or tuple(other.params["rows"]) != tuple(reversed(r)):
                    rows_bad.append((u, s.name, "swap != reversed rows"))
            if u == "U5" and (int(s.params["Mc"]) != 1 + 30 * B or int(s.params["B"]) != B):
                rows_bad.append((u, s.name, "Mc'"))
            if u in ("U8", "U11a") and int(s.params["Nb"]) != B * REGION:
                rows_bad.append((u, s.name, "Nb"))
            if u == "U11a" and not (any(p + 1 <= DENSE_MAX_VISIBLE for p in r) and any(p + 1 > DENSE_MAX_VISIBLE for p in r)):
                rows_bad.append((u, s.name, "needs a dense and a sparse row"))
            if u in ("U12", "U11a") and not (s.params.get("conform_skip") and s.name.endswith("~cs")):
                rows_bad.append((u, s.name, "on14 ~cs variant"))
            if int(s.params.get("T", B)) != B:
                rows_bad.append((u, s.name, "T != B"))
    step("shape_tables", units={u: [s.name for s in sp.shapes] for u, sp in BU.UNITS.items()}, problems=rows_bad, **{"pass": not rows_bad})

    band = 0.0625  # judge.py:85, written here
    g = [0.0] * S0_LEN
    for q, v in ((38, 0.09375), (41, 0.125), (60, band), (125, 0.25), (126, 0.28125)):
        g[q] = v
    cases = {"B2 nearest": ((40, 127), (41, 126)), "shared nearest -> next": ((40, 41), (41, 38)), "gap == band not taken": ((60, 127), (41, 126)),
             "B4 order": ((127, 5, 64, 100), (126, 38, 41, 125))}
    got = {k: BU.gap_rows(a, g) for k, (a, _w) in cases.items()}
    bad = {k: got[k] for k, (_a, w) in cases.items() if tuple(got[k]) != w}
    try:
        BU.gap_rows((0, 1, 2, 3, 4, 5), g)
        raises = False
    except ValueError:
        raises = True
    moe_anchor = {u: [list(s.params["rows"]) for s in sp.shapes] for u, sp in list(BU.UNITS.items()) + list(BG.UNITS.items()) if u in ("U13a", "M_GDN_B", "M_ATT_B")}
    step("moe_gap_rows", band_module=BU.ROUTER_GAP_BAND, cases={k: [list(a), list(w), list(got[k])] for k, (a, w) in cases.items()}, mismatches=bad,
         raises_when_exhausted=raises, anchors=moe_anchor, **{"pass": not bad and raises and BU.ROUTER_GAP_BAND == band})

    with open(tol_path, encoding="utf-8") as f:
        tol = json.load(f)
    thr, terr = {}, {}
    try:
        import judge_g2_batch as JG  # needs torch (judge.py); the workstation venv has it
        for u, spec in BU.UNITS.items():
            try:
                thr[u] = JG.thresholds(tol, spec.tol_keys, BU.g2_layer_type(u))
            except Exception as e:  # noqa: BLE001
                terr[u] = repr(e)
        need = {u: ("margin_m" if u == "U16" else None if u in ("R1", "R2") else "rel_l2") for u in BU.UNITS}
        miss = [u for u, k in need.items() if k and k not in thr.get(u, {})]
        step("tol_thresholds", layer_types={u: BU.g2_layer_type(u) for u in BU.UNITS}, thresholds=thr, errors=terr, missing=miss, **{"pass": not terr and not miss})
    except ImportError as e:
        step("tol_thresholds", error=f"judge_g2_batch import: {e!r}", **{"pass": False})

    ib_src = open(os.path.join(HERE, "indexer_batch.py"), encoding="utf-8").read()
    pool_line = next(l for l in ib_src.splitlines() if l.startswith("POOL_ROWS = {"))
    table, uncovered = {}, []
    for B in BU.BATCH_SIZES:
        rows = []
        for c in BU.batch_decode_calls(B):
            cov = c["covered_by"]
            if cov is None:
                status = "missing: group program (members " + ", ".join(f"{u}:{s}" for u, s in c["members"]) + ")"
                uncovered.append((B, c["unit"], c["shape"]))
            elif cov[0] == "batch_units":
                status = "covered" if cov[2] in {s.name for s in BU.UNITS[cov[1]].shapes} else "NOT FOUND"
            elif cov[0] == "batch_groups":
                status = "covered" if cov[2] in {s.name for s in BG.UNITS[cov[1]].shapes} else "NOT FOUND"
            elif cov[0] == "indexer_batch":
                status = "covered" if f'"{cov[2]}"' in pool_line else "NOT FOUND"
            else:
                status = "existing B=1 shape"
            rows.append({"unit": c["unit"], "shape": c["shape"], "where": c["where"], "covered_by": cov and ".".join(cov), "status": status})
        table[f"B{B}"] = rows
    nf = [r for t in table.values() for r in t if r["status"] == "NOT FOUND"]
    step("kn025_batch_decode_shapes", table=table, not_in_step=list(BU.NOT_DECODE_STEP), still_missing=list(BU.STILL_MISSING), uncovered_groups=uncovered,
         cs_site_note=BU.ON14_CS_SITES,
         **{"pass": not nf})


# ------------------------------------------------------------------------------------------------ server modes (torch, furiosa.tcl)
class Ctx:
    def __init__(self, tol: dict):
        import torch

        self.torch = torch
        import judge_g2_batch as JG

        self.JG = JG
        self.tol = tol
        self.mods: dict = {}
        self.calls = 0

    def base(self, u: str):
        mod, name = BU.BASE_UNIT[u]
        return load_kernel_module(mod, HERE).UNITS[name]

    def kernel(self, u: str, shape: Shape):
        key = (u, shape.name)
        if key not in self.mods:
            from furiosa.torch import kernel

            self.mods[key] = kernel(_mod(u)[1].UNITS[u].build(shape))
        return self.mods[key]


def _flatten(torch, result) -> dict:
    if isinstance(result, torch.Tensor):
        return {"out0": result}
    if isinstance(result, dict):
        return {str(k): v for k, v in result.items() if isinstance(v, torch.Tensor)}
    return {f"out{i}": v for i, v in enumerate(result) if isinstance(v, torch.Tensor)}


def _swap01(torch, ref: dict, pools: dict) -> dict:
    out = {}
    for k, v in ref.items():
        if k in pools:
            out[k] = v
        else:
            w = v.clone()
            w[[0, 1]] = v[[1, 0]]
            out[k] = w
    return out


def _shift_row0(ref: dict, pools: dict) -> dict:
    """Row 0's own-slot result written one region / one request block up (the slot of row 1's region), own slot keeps the input value: the pool view of R-B4 (a)/(c)."""
    out = dict(ref)
    for k, (slots, _how) in pools.items():
        w = ref[k].clone()
        s0, s1 = slots[0], slots[1]
        w[s1] = ref[k][s0]
        w[s0] = ref[k][s1]
        out[k] = w
    return out


def check_units_dry(ctx: Ctx, units: list[str], shapes: list[str]):
    torch, JG = ctx.torch, ctx.JG
    for u in units:
        spec, base = BU.UNITS[u], ctx.base(u)
        base_dec = next(s for s in base.shapes if s.name == "decode")
        try:
            b1_sites = len(COLLECTIVE_RE.findall(base.build(base_dec).dsl))
        except Exception as e:  # noqa: BLE001
            b1_sites = f"error {e!r}"
        for sh in spec.shapes:
            if shapes and sh.name not in shapes:
                continue
            name = f"units_dry_{u}_{sh.name}"
            try:
                t0 = time.time()
                built = spec.build(sh)
                sites = len(COLLECTIVE_RE.findall(built.dsl))
                t_build = time.time() - t0
                inputs = spec.make_inputs(sh, None, None)
                ref = _flatten(torch, spec.reference(sh, inputs))
                t_ref = time.time() - t0 - t_build
                rows = list(sh.params["rows"])
                B = len(rows)
                rule = BU.row_rule(u, sh, inputs)
                chk = {"tol_keys_equal_b1": tuple(spec.tol_keys) == tuple(base.tol_keys),
                       "collectives_equal_b1_decode": spec.collectives_for(sh.name)[0] == base.collectives_for("decode")[0],
                       "dsl_sites_equal_b1_decode": sites == b1_sites,
                       "input_source_synthetic": inputs.reference_extra.get("input_source") == "synthetic",
                       "row_axis_B": all(v.shape[0] == B for k, v in ref.items() if k not in rule["pools"])}
                for k, (slots, _how) in rule["pools"].items():
                    src = inputs[BU.MUT_ARGS[u][k[len("mut__"):]]]
                    changed = sorted(int(i) for i in (ref[k].reshape(ref[k].shape[0], -1) != src.reshape(src.shape[0], -1)).any(-1).nonzero().flatten())
                    chk[f"{k}_changes_only_own_slots"] = set(changed) <= set(slots) and len(set(slots)) == B
                if u == "U5":
                    chk["slots_rule"] = [int(v) for v in inputs[6]] == [1 + 30 * b + 2 for b in range(B)] and torch.equal(inputs[6], inputs[7])
                if u == "U8":
                    chk["scatter_rule"] = [int(v) for v in inputs[8].reshape(-1)] == [b * REGION + p + 1 for b, p in enumerate(rows)]
                    chk["position_rule"] = all(torch.equal(inputs[5][i], torch.tensor(rows, dtype=torch.int32)) for i in range(3))
                if u == "U11a":
                    idx, mask = inputs[1].long(), inputs[4].reshape(B, -1)
                    ok = True
                    for b, p in enumerate(rows):
                        base_b = b * REGION
                        ok &= bool((idx[b][~mask[b]] == base_b).all()) and bool(((idx[b][mask[b]] > base_b) & (idx[b][mask[b]] <= base_b + p + 1)).all())
                    chk["gather_rows_in_own_region"] = ok
                layer_type = BU.g2_layer_type(u)
                v_ok = JG.judge_rows("batch_units", BU, u, sh, inputs, ref, ref, ctx.tol, layer_type)
                chk["judge_accepts_reference"] = bool(v_ok["pass"])
                v_sw = JG.judge_rows("batch_units", BU, u, sh, inputs, ref, _swap01(torch, ref, rule["pools"]), ctx.tol, layer_type)
                if u == "U16":  # p5 margin rule passes any argmax where the reference margin <= m (synthetic logits have small margins): record only
                    chk_record = {"row_swap_rejected": not v_sw["pass"]}
                else:
                    chk_record = {}
                    chk["judge_rejects_row_swap"] = not v_sw["pass"]
                if rule["pools"]:
                    v_sh = JG.judge_rows("batch_units", BU, u, sh, inputs, ref, _shift_row0(ref, rule["pools"]), ctx.tol, layer_type)
                    chk["judge_rejects_slot_exchange"] = not v_sh["pass"]
                step(name, rows=rows, build_s=round(t_build, 1), inputs_reference_s=round(t_ref, 1), dsl_sites=sites, b1_dsl_sites=b1_sites,
                     excluded_rows=rule.get("excluded_rows"), record=chk_record, checks=chk, **{"pass": all(chk.values())})
            except Exception as e:  # noqa: BLE001
                step(name, error=repr(e)[:3000], traceback=traceback.format_exc()[-3000:], **{"pass": False})


# ------------------------------------------------------------------------------------------------ batch_groups: groups and migration
GROUP_UNITS = tuple(BG.GROUPS)
MIG_UNITS = tuple(u for u in BG.UNITS if u not in BG.GROUPS)
MIG_GC, MIG_TAIL, MIG_SLOTS = 8192 + 1, 4, 30  # ck rows / tail rows / persistent GDN slots per region (DEC-090 section 1), written here
MIG_ARGS = {  # kernel argument order (migrate_batch.py:51-56, 69-75, 90-96), per pool: (staging arg, pool arg, source index arg or None = rows 0..n-1, destination index arg)
    "MIG_KV": {"mut__k_pool": (0, 2, None, 4), "mut__v_pool": (1, 3, None, 4)},
    "MIG_CK": {"mut__ck_pool": (0, 2, None, 4), "mut__tail_pool": (1, 3, None, 5)},
    "MIG_GDN": {"mut__ssm_pool": (0, 2, 4, 5), "mut__conv_pool": (1, 3, 4, 5)},
}
MIG_FAULTS = {"MIG_KV": ("f_kv_last_row", (4,)), "MIG_CK": ("f_tail_last_row", (5,)), "MIG_GDN": ("f_gdn_last_slot", (4, 5))}  # R-B4 (f): last entry := previous entry
MIG_SHIFT = {"MIG_KV": ((4, REGION, 0),), "MIG_CK": ((4, MIG_GC, 0), (5, MIG_TAIL, 0)), "MIG_GDN": ((5, MIG_SLOTS, 1),)}  # (dst arg, region rows, first pool row)


def _selected(name: str, shapes: list[str]) -> bool:
    return not shapes or name in shapes or name.replace("~cs", "") in shapes or name.split("_r")[0] in shapes


def _failed_names(v: dict) -> list:
    return [c["name"] for c in v["global_checks"] if not c["pass"]] + [c["name"] for r in v["rows"] for c in r["checks"] if not c["pass"]]


def mig_rule(unit: str, B: int, b: int, st) -> dict:
    """Index vectors {kernel arg: list} of one migration into region b, written here from DEC-090 section 1 and engine/state.py (loaded by file path)."""
    if unit == "MIG_KV":
        return {4: [b * REGION + s for s in range(REGION)]}
    if unit == "MIG_CK":
        return {4: [b * MIG_GC + g for g in range(MIG_GC)], 5: [b * MIG_TAIL + j for j in range(MIG_TAIL)]}
    ls = [l for l in range(40) if (l + 1) % 4 != 0]
    return {4: [st.gdn_slot(l) for l in ls], 5: [1 + MIG_SLOTS * b + st.gdn_ordinal(l) for l in ls]}


def mig_kin(torch, unit: str, inputs, fault: str | None, B: int) -> list:
    """Clones of the kernel inputs. fault 'region': every destination index moved to the next region (mod B); MIG_FAULTS name (R-B4 (f)): the last entry of the
    listed index arguments := the previous entry, so the last staging row / tail row / GDN slot of region b is never written."""
    kin = [t.clone() for t in inputs]
    if fault == "region":
        for i, n, first in MIG_SHIFT[unit]:
            kin[i] = ((kin[i] - first + n) % (n * B) + first).to(torch.int32)
    elif fault is not None:
        name, args = MIG_FAULTS[unit]
        if fault != name:
            raise ValueError(f"{unit}: unknown fault {fault!r}")
        for i in args:
            kin[i][-1] = kin[i][-2]
    return kin


def mig_emulate(torch, unit: str, kin) -> dict:
    """Host copy from the index inputs in kin: pool[dst[i]] = staging[src[i]] (the kernel's operation, migrate_batch.py:62-63, 81-84, 101-106), out0 = first
    destination. Judge self-test only; the reference is batch_groups._reference_mig (row ranges of mig_regions)."""
    out = {}
    for key, (si, pi, srci, dsti) in MIG_ARGS[unit].items():
        dst = kin[dsti].long()
        src = torch.arange(dst.numel()) if srci is None else kin[srci].long()
        t = kin[pi].clone()
        t[dst] = kin[si][src]
        out[key] = t
    out["out0"] = kin[MIG_SHIFT[unit][0][0]][:1].to(torch.int32).clone()
    return out


def mig_selftest(torch, JG, tol: dict, st, unit: str, sh: Shape) -> tuple[dict, dict]:
    spec = BG.UNITS[unit]
    B, b = int(sh.params["B"]), int(sh.params["b"])
    inputs = spec.make_inputs(sh, None, None)
    ref = _flatten(torch, spec.reference(sh, inputs))
    rule = mig_rule(unit, B, b, st)
    n_rows = {"mut__k_pool": B * REGION, "mut__v_pool": B * REGION, "mut__ck_pool": B * MIG_GC, "mut__tail_pool": B * MIG_TAIL,
              "mut__ssm_pool": 1 + MIG_SLOTS * B, "mut__conv_pool": 1 + MIG_SLOTS * B}
    chk = {"input_source_synthetic": inputs.reference_extra.get("input_source") == "synthetic", "one_row_b": tuple(sh.params["rows"]) == (b,) and 0 <= b < B,
           "n_inputs": len(inputs) == 1 + max(max(a for a in v if a is not None) for v in MIG_ARGS[unit].values()),
           "mut_args_equal": {f"mut__{n}": i for n, i in BG.MUT_ARGS[unit].items()} == {k: v[1] for k, v in MIG_ARGS[unit].items()},
           "index_vectors_equal_rule": all(inputs[i].dtype == torch.int32 and inputs[i].tolist() == v for i, v in rule.items())}
    shapes_ok = ref_ok = True
    for key, (si, pi, srci, dsti) in MIG_ARGS[unit].items():
        pool, stage, r = inputs[pi], inputs[si], ref[key]
        shapes_ok &= r.shape == pool.shape and r.dtype == pool.dtype == stage.dtype and pool.shape[0] == n_rows[key] and pool.shape[1:] == stage.shape[1:]
        dst = torch.tensor(rule[dsti])
        src = torch.arange(dst.numel()) if srci is None else torch.tensor(rule[srci])
        keep = torch.ones(pool.shape[0], dtype=torch.bool)
        keep[dst] = False
        ref_ok &= torch.equal(r[dst], stage[src]) and torch.equal(r[keep], pool[keep])
    chk["pool_shapes"] = bool(shapes_ok)
    chk["reference_equals_rule_copy"] = bool(ref_ok)
    chk["out0_equals_rule_first_dst"] = ref["out0"].reshape(-1).tolist() == [rule[MIG_SHIFT[unit][0][0]][0]]
    judge_out = lambda outs: JG.judge_rows("batch_groups", BG, unit, sh, inputs, ref, outs, tol, None)  # noqa: E731
    chk["judge_accepts_reference"] = bool(judge_out(ref)["pass"])
    chk["judge_accepts_host_copy"] = bool(judge_out(mig_emulate(torch, unit, mig_kin(torch, unit, inputs, None, B)))["pass"])
    rec = {}
    for fault in ("region", MIG_FAULTS[unit][0]):
        v = judge_out(mig_emulate(torch, unit, mig_kin(torch, unit, inputs, fault, B)))
        chk[f"judge_rejects_{'wrong_region' if fault == 'region' else fault}"] = not v["pass"]
        rec[f"{fault}_failed_checks"] = _failed_names(v)[:12]
    return chk, rec


def check_mig_host(tol_path: str, shapes: list[str]):
    import torch

    import judge_g2_batch as JG

    with open(tol_path, encoding="utf-8") as f:
        tol = json.load(f)
    st, _ = _load_state_py()
    for u in MIG_UNITS:
        for sh in BG.UNITS[u].shapes:
            if not _selected(sh.name, shapes):
                continue
            name = f"host_mig_{u}_{sh.name}"
            try:
                t0 = time.time()
                chk, rec = mig_selftest(torch, JG, tol, st, u, sh)
                step(name, seconds=round(time.time() - t0, 1), record=rec, checks=chk, **{"pass": all(chk.values())})
            except Exception as e:  # noqa: BLE001
                step(name, error=repr(e)[:3000], traceback=traceback.format_exc()[-3000:], **{"pass": False})


def check_mig_dry(ctx: Ctx, units: list[str], shapes: list[str]):
    st, _ = _load_state_py()
    for u in units:
        spec = BG.UNITS[u]
        for sh in spec.shapes:
            if not _selected(sh.name, shapes):
                continue
            name = f"units_dry_{u}_{sh.name}"
            try:
                t0 = time.time()
                sites = len(COLLECTIVE_RE.findall(spec.build(sh).dsl))
                t_build = time.time() - t0
                chk, rec = mig_selftest(ctx.torch, ctx.JG, ctx.tol, st, u, sh)
                chk["dsl_sites_zero"] = sites == 0
                chk["collectives_zero"] = spec.collectives_for(sh.name)[0] == 0
                step(name, build_s=round(t_build, 1), selftest_s=round(time.time() - t0 - t_build, 1), dsl_sites=sites, record=rec, checks=chk,
                     **{"pass": all(chk.values())})
            except Exception as e:  # noqa: BLE001
                step(name, error=repr(e)[:3000], traceback=traceback.format_exc()[-3000:], **{"pass": False})


def check_groups_dry(ctx: Ctx, units: list[str], shapes: list[str]):
    torch, JG = ctx.torch, ctx.JG
    for u in units:
        spec, g = BG.UNITS[u], BG.GROUPS[u]
        for sh in spec.shapes:
            if not _selected(sh.name, shapes):
                continue
            name = f"units_dry_{u}_{sh.name}"
            try:
                t0 = time.time()
                gb = spec.build(sh)
                sites = {}
                for m, builder in gb.members.items():
                    dsl = getattr(builder(), "dsl", None)
                    sites[m] = None if dsl is None else len(COLLECTIVE_RE.findall(dsl))
                t_build = time.time() - t0
                inputs = spec.make_inputs(sh, None, None)
                ref = _flatten(torch, spec.reference(sh, inputs))
                t_ref = time.time() - t0 - t_build
                rows = [int(p) for p in sh.params["rows"]]
                B = len(rows)
                rule = BG.row_rule(u, sh, inputs)
                muts = {f"mut__{n}": i for n, i in BG.MUT_ARGS.get(u, {}).items()}
                declared = spec.collectives_for(sh.name)[0]
                per_call = sum(sites[m] for m in gb.calls) if None not in sites.values() else None
                chk = {"input_source_synthetic": inputs.reference_extra.get("input_source") == "synthetic",
                       "B_equals_rows": int(sh.params["B"]) == int(sh.params["T"]) == B,
                       "arity": len(inputs) == BG.group_arity(u) == len(gb.arg_src) == len(g["args"]),
                       "member_arg_index_in_range": all(0 <= j < BG.MEMBER_ARITY[m] for m, j in gb.arg_src),
                       "row_axis_B": all(v.shape[0] == B for k, v in ref.items() if k not in muts),
                       "mut_pools_shape": all(k in ref and ref[k].shape == inputs[i].shape and ref[k].dtype == inputs[i].dtype for k, i in muts.items())}
                own = {}
                if u == "M_ATT_A":
                    ex = inputs.reference_extra
                    slots = [b * REGION + p + 1 for b, p in enumerate(rows)]
                    chk["activation_rows_B"] = inputs[0].shape[0] == B
                    chk["kv_slots_rule"] = [int(s) for s in ex["kv_slots"]] == slots
                    chk["u9b_positions_equal_rows"] = [int(r["p"]) for r in ex["u9b_pos"]] == rows
                    own = {"mut__k_cache": slots, "mut__v_cache": slots, "mut__ck_pool": [b * MIG_GC + p // MIG_TAIL for b, p in enumerate(rows)],
                           "mut__tail_pool": [b * MIG_TAIL + j for b in range(B) for j in range(MIG_TAIL)]}
                else:
                    head, h, inj, _mlp, _moe = BG._split_mlp_group(u, inputs)
                    chk["activation_rows_B"] = all(t.shape[0] == B for t in (head[0], head[1], h, inj))
                    chk["no_router_band_row_excluded"] = rule["excluded_rows"] == []
                for k, rs in own.items():
                    src = inputs[muts[k]]
                    changed = {int(i) for i in (ref[k].reshape(ref[k].shape[0], -1) != src.reshape(src.shape[0], -1)).any(-1).nonzero().flatten()}
                    chk[f"{k}_changes_only_own_rows"] = changed <= set(rs) and bool(changed)
                layer_type = BG.g2_layer_type(u)
                judge_out = lambda outs: JG.judge_rows("batch_groups", BG, u, sh, inputs, ref, outs, ctx.tol, layer_type)  # noqa: E731
                v_ok = judge_out(ref)
                chk["judge_accepts_reference"] = bool(v_ok["pass"])
                v_sw = judge_out(_swap01(torch, ref, muts))
                chk["judge_rejects_row_swap"] = not v_sw["pass"]
                rec = {"router_gap": rule.get("router_gap"), "judged_rows": v_ok["judged_rows"], "row_swap_failed_checks": _failed_names(v_sw)[:12],
                       "member_dsl_sites": sites, "dsl_sites_per_call": per_call, "declared_collectives": declared, "dsl_equals_declared": per_call == declared}
                if u == "M_ATT_A":
                    v_sh = judge_out(_shift_row0(ref, {k: (own[k], "numeric") for k in ("mut__k_cache", "mut__v_cache")}))
                    chk["judge_rejects_slot_exchange"] = not v_sh["pass"]
                    rec["slot_exchange_failed_checks"] = _failed_names(v_sh)[:12]
                step(name, rows=rows, build_s=round(t_build, 1), inputs_reference_s=round(t_ref, 1), record=rec, checks=chk, **{"pass": all(chk.values())})
            except Exception as e:  # noqa: BLE001
                step(name, error=repr(e)[:3000], traceback=traceback.format_exc()[-3000:], **{"pass": False})


SIM_PARAMS = {"U5": {"decay_scale": 0.001, "state_std": 2.0}}
FAULTS = {"U5": "a", "U11a": "b", "U8": "c"}


def run_sim_one(ctx: Ctx, u: str, sh: Shape, fault: str | None) -> dict:
    torch, JG = ctx.torch, ctx.JG
    spec = BU.UNITS[u]
    sh = Shape(sh.name, {**sh.params, **SIM_PARAMS.get(u, {})})
    inputs = spec.make_inputs(sh, None, None)
    ref = _flatten(torch, spec.reference(sh, inputs))
    kin = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    if fault == "a":
        for i in (6, 7):
            kin[i][[0, 1]] = kin[i][[1, 0]]
    elif fault == "b":
        kin[1][0] += REGION
    elif fault == "c":
        kin[8][0, 0] += REGION
    ctx.calls += 1
    outs = _flatten(torch, ctx.kernel(u, sh)(*kin))
    for name, i in BU.MUT_ARGS.get(u, {}).items():
        outs[f"mut__{name}"] = kin[i]
    return JG.judge_rows("batch_units", BU, u, sh, inputs, ref, outs, ctx.tol, BU.g2_layer_type(u))


def check_sim(ctx: Ctx, units: list[str], shapes: list[str], faults: bool):
    for u in units:
        for sh in BU.UNITS[u].shapes:
            if sh.name not in shapes and sh.name.replace("~cs", "") not in shapes:
                continue
            try:
                v = run_sim_one(ctx, u, sh, None)
                step(f"sim_{u}_{sh.name}", failed_rows=v["failed_rows"], failed_global=[c["name"] for c in v["global_checks"] if not c["pass"]],
                     rows=[{"row": r["row"], "position": r["position"], "pass": r["pass"], "excluded": r["excluded"],
                            "failed": [c["name"] for c in r["checks"] if not c["pass"]]} for r in v["rows"]], **{"pass": v["pass"]})
                if faults and u in FAULTS:
                    vf = run_sim_one(ctx, u, sh, FAULTS[u])
                    step(f"fault_{FAULTS[u]}_{u}_{sh.name}", failed_rows=vf["failed_rows"], failed_global=[c["name"] for c in vf["global_checks"] if not c["pass"]],
                         detected=not vf["pass"], **{"pass": not vf["pass"]})
            except Exception as e:  # noqa: BLE001
                step(f"sim_{u}_{sh.name}", error=repr(e)[:3000], traceback=traceback.format_exc()[-3000:], **{"pass": False})


def check_mig_sim(ctx: Ctx, units: list[str], shapes: list[str], faults: bool):
    """Migration kernels on the host simulator: the clean call judged by R-B6 (judge_g2_batch.judge_migration), then R-B4 (f) on the same inputs (must be DETECTED)."""
    torch, JG = ctx.torch, ctx.JG
    for u in units:
        spec = BG.UNITS[u]
        for sh in spec.shapes:
            if not _selected(sh.name, shapes):
                continue
            B = int(sh.params["B"])
            try:
                inputs = spec.make_inputs(sh, None, None)
                ref = _flatten(torch, spec.reference(sh, inputs))
                for fault in [None] + ([MIG_FAULTS[u][0]] if faults else []):
                    kin = mig_kin(torch, u, inputs, fault, B)
                    ctx.calls += 1
                    t0 = time.time()
                    outs = _flatten(torch, ctx.kernel(u, sh)(*kin))
                    t_call = round(time.time() - t0, 1)
                    for n, i in BG.MUT_ARGS[u].items():
                        outs[f"mut__{n}"] = kin[i]
                    v = JG.judge_rows("batch_groups", BG, u, sh, inputs, ref, outs, ctx.tol, None)
                    if fault is None:
                        step(f"sim_{u}_{sh.name}", call_s=t_call, failed_checks=_failed_names(v), region_sha=v["rows"][0].get("region_sha"), **{"pass": v["pass"]})
                    else:
                        step(f"fault_{fault}_{u}_{sh.name}", call_s=t_call, failed_checks=_failed_names(v)[:12], detected=not v["pass"], **{"pass": not v["pass"]})
                    del kin, outs
            except Exception as e:  # noqa: BLE001
                step(f"sim_{u}_{sh.name}", error=repr(e)[:3000], traceback=traceback.format_exc()[-3000:], **{"pass": False})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="UNITS shapes (no torch)")
    ap.add_argument("--g2-jobs", action="store_true", help="G2 job commands, one per unit x shape (no torch)")
    ap.add_argument("--g2-shell", nargs=2, metavar=("UNIT", "SHAPE"), help="runner arguments of one G2 run as shell assignments (no torch)")
    ap.add_argument("--host-only", action="store_true")
    ap.add_argument("--units-dry", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--units", nargs="*", default=None, help="default: every batch_units and batch_groups unit (--units-dry), U5 U8 U11a (--sim)")
    ap.add_argument("--shapes", nargs="*", default=None, help="default: every shape (--host-only migration, --units-dry), B2 (--sim); B2 selects B2~cs / B2_r*")
    ap.add_argument("--no-faults", action="store_true")
    ap.add_argument("--tol", default=TOL_PATH)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.list:
        for u, spec in BU.UNITS.items():
            for s in spec.shapes:
                print(f"{u}\t{s.name}\trows={list(s.params['rows'])}\tcollectives={spec.collectives_for(s.name)[0]}\tG2={'golden ' + BU.G2_ARGS[u]['input_set'] if BU.G2_ARGS[u] else 'synthetic'}")
        return 0
    if a.g2_jobs:
        print("\n".join(g2_jobs()))
        return 0
    if a.g2_shell:
        print(g2_shell(*a.g2_shell))
        return 0
    OUT["path"] = a.out
    REPORT["args"] = vars(a)
    flush()
    t_all = time.time()
    failures = []
    known = set(BU.UNITS) | set(BG.UNITS)
    if a.units and set(a.units) - known:
        ap.error(f"unknown units {sorted(set(a.units) - known)}; units {sorted(known)}")
    if a.sim and any(u in GROUP_UNITS for u in a.units or []):
        ap.error("--sim of the groups is not written (module docstring: U13a / real-size U9b host simulation); judge them on the NPU G2 output")
    if a.host_only:
        runs = [("host", lambda: check_host(a.tol)), ("host_mig", lambda: check_mig_host(a.tol, a.shapes or []))]
        ctx = None
    else:
        import torch

        torch.set_num_threads(a.threads)
        os.environ.setdefault("FURIOSA_TORCH_PROFILE", "warn")
        import judge

        tol, sha = judge.load_tol(a.tol)
        REPORT.update({"tol_sha256": sha, "torch": torch.__version__})
        from furiosa.torch import set_multi_chip

        set_multi_chip(2)  # before any kernel is built (sim_indexer_batch.py:444-446)
        ctx = Ctx(tol)
        if a.units_dry:
            units = a.units or list(BU.UNITS) + list(BG.UNITS)
            sel = {k: [u for u in units if u in grp] for k, grp in (("bu", BU.UNITS), ("groups", GROUP_UNITS), ("mig", MIG_UNITS))}
            runs = [(n, f) for n, f, us in (("units_dry", lambda: check_units_dry(ctx, sel["bu"], a.shapes or []), sel["bu"]),
                                            ("units_dry_groups", lambda: check_groups_dry(ctx, sel["groups"], a.shapes or []), sel["groups"]),
                                            ("units_dry_mig", lambda: check_mig_dry(ctx, sel["mig"], a.shapes or []), sel["mig"])) if us]
        elif a.sim:
            units = a.units or ["U5", "U8", "U11a"]
            bu, mig = [u for u in units if u in BU.UNITS], [u for u in units if u in MIG_UNITS]
            runs = [(n, f) for n, f, us in (("sim", lambda: check_sim(ctx, bu, a.shapes or ["B2"], not a.no_faults), bu),
                                            ("sim_mig", lambda: check_mig_sim(ctx, mig, a.shapes or ["B2"], not a.no_faults), mig)) if us]
        else:
            ap.error("choose --host-only, --units-dry or --sim")
    for name, fn in runs:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failures.append(name)
            step(f"{name}_ERROR", error=repr(e)[:6000], traceback=traceback.format_exc()[-3000:])
    judged = [bool(v["pass"]) for v in REPORT["steps"].values() if isinstance(v, dict) and isinstance(v.get("pass"), bool)]
    REPORT["summary"] = {"failures": failures, "judged_steps": len(judged), "judged_pass": int(sum(judged)), "kernel_calls": ctx.calls if ctx else 0,
                         "seconds": round(time.time() - t_all, 1), "all_pass": bool(judged) and all(judged) and not failures}
    flush()
    print(json.dumps(REPORT["summary"]))
    return 0 if REPORT["summary"]["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
