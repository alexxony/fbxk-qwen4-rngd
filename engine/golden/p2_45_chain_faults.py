# Run (server, submitted by the conductor; --resume skips finished runs; extra arguments pass through run_p2_45.sh):
#   /root/ksh/tools/job run -n t103_p2_45 --npu none --rss-cap 24G --task TASK-103 --timeout 240m -- bash /root/ksh/handoff/serving/task103/run_p2_45.sh
"""TASK-103 P2-4 (chain) and P2-5 (fault injection), design P1_DESIGN_DRAFT.md v2.1 section 7.3 and DEC-077 amendment 6.1a.

Machinery (variants, patches, metrics, golden loader) is imported from p2_3_noise.py; every simulator named there is "not an independent reference".

P2-4 chain: all confirmed variants on together - V2 (FP8 activation quantization), V3 (bf16 weight scale, layers are loaded with it), V4 (TP2 partial sums),
V5 (chunk 32, inside the V7 simulator), V6 (SDK router), V7 (SDK GDN precision) and V8 (stable ties) - over layers 0..39 + mixer + lm_head, layer-major over the inputs.
Two runs: V7 f32 solver (confirmed) and V7 bf16 solver (R6 second branch). Each layer receives the chain's own hidden stream (not the golden one), so the layer
metrics measure accumulated drift; the indexer metrics of the sparse layers are the delta_chain distributions (design 6.1a).
Logit comparison against golden final.pt per position:
  gold margin (top1 - top2, f32 logits) distribution, positions where the chain's argmax differs from the golden argmax and the golden margin there (candidates for m),
  fraction of positions whose golden margin is <= m for several m, KL(gold || chain) restricted to the golden top-64 ids (not renormalised, so it is a lower bound of
  the full KL; exact full-vocabulary KL is added for the S inputs whose golden logits are stored in full), Delta NLL per position (teacher forcing, chain NLL - golden NLL).

P2-5 faults (run with the plain HF layer, nothing else changed; the stream is the golden one up to the injected layer):
  expert_swap        layer 3: the most used expert's weights (gate_up_proj and down_proj) are replaced by those of the next expert
  tp_partial_missing layer 5: GDN out_proj returns only the partial sum of the first half of K (one chip's partial sum missing)
  index_shift        layer 7: every selected indexer group id + 1 (if that group is valid), duplicates possible
  ngram_row_shift    layer 1: every hashed n-gram row id + 1
Each fault reports the layer-local metrics of p2_3_noise.py at the injected layer, then the chain from that layer to the logits for the fault inputs (default S and L0).
For index_shift the band violations around s512 (and, for the dense queries with at most 512 valid groups, the selection mismatches that must be zero) are written for every
delta candidate: k * max|d score| of the noise run (read from the p2_3_noise.json aggregate when it exists), fixed absolute deltas, and violation-rate deltas.
No tolerance is decided here; the output is raw distributions.

Output: out/p2_45_chain_faults.json (every run and every layer is written when finished), samples and per-layer detail in <work-dir>/{chain,faults}/.
Exit codes: 0 done, 1 failure, 2 manifest sha mismatch, 3 disk.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_driver as sd  # noqa: E402
from p2_1_calibrate import Report, mem, release, reset_hwm  # noqa: E402
from p2_2_golden import atomic_json  # noqa: E402
from p2_3_noise import (  # noqa: E402
    ABS_DELTAS, CALLS, K_FACTORS, Env, Patches, Variant, build_layer, collect_private, forward_layer, install_variant,
    layer_metrics, qdict, setup_env, strip_private,
)

OUT_DEFAULT = "/root/ksh/handoff/serving/task103/out/p2_45_chain_faults.json"
NOISE_JSON_DEFAULT = "/root/ksh/handoff/serving/task103/out/p2_3_noise.json"
WORK_DEFAULT = "/root/.cache/huggingface/ksh/t103"
LM_CHUNK = 512
MARGIN_LEVELS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)

_CHAIN = dict(act_fp8=True, scale_bf16=True, tp=2, router_sdk=True, ties=True)
CHAIN_RUNS = {
    "chain_v7f32": Variant("chain_v7f32", gdn="sdk_f32", **_CHAIN),
    "chain_v7bf16": Variant("chain_v7bf16", gdn="sdk_bf16", **_CHAIN),
}
PLAIN = Variant("hf_plain")


@dataclass(frozen=True)
class Fault:
    name: str
    layer: int
    kind: str


FAULTS = {
    "fault_expert_swap": Fault("expert_swap", 3, "expert_swap"),
    "fault_tp_partial_missing": Fault("tp_partial_missing", 5, "gdn_outproj_drop"),
    "fault_index_shift": Fault("index_shift", 7, "index_shift"),
    "fault_ngram_row_shift": Fault("ngram_row_shift", 1, "ngram_shift"),
}


def apply_fault(f: Fault, P: Patches, layer, env: Env, idx: int) -> dict:
    """Injects the fault into the (freshly built) layer. Weight edits touch only this layer object; forward patches are restored by P."""
    info: dict = {"fault": f.name, "layer": idx, "kind": f.kind}
    if f.kind == "expert_swap":
        ex = layer.mlp.experts
        counts = torch.zeros(env.cfg.num_experts, dtype=torch.long)
        for x in env.ctx:
            counts += torch.bincount(env.gold.layer(x["name"], idx)["router_topk_idx"].flatten(), minlength=env.cfg.num_experts)
        victim = int(counts.argmax())
        donor = (victim + 1) % env.cfg.num_experts
        ex.gate_up_proj.data[victim].copy_(ex.gate_up_proj.data[donor])
        ex.down_proj.data[victim].copy_(ex.down_proj.data[donor])
        CALLS["fault_swap"] += 1
        info.update({"victim": victim, "donor": donor, "routes_to_victim": int(counts[victim]), "total_routes": int(counts.sum())})
    elif f.kind == "gdn_outproj_drop":
        mod = layer.linear_attn.out_proj

        def drop(x, mod=mod):
            CALLS["fault_drop"] += 1
            k = x.shape[-1] // 2
            return F.linear(x[..., :k], mod.weight[:, :k])

        P.set(mod, "forward", drop)
    elif f.kind == "ngram_shift":
        ng = layer.ple.ple_embedding.ngram_embedding
        base = ng.forward

        def shift(ids, base=base, ng=ng):
            CALLS["fault_ngram"] += 1
            return base((ids + 1).clamp_max(ng.total_rows - 1))

        P.set(ng, "forward", shift)
    elif f.kind == "index_shift":
        pass  # inside the select_topk_indices wrapper, see install_variant(extra_topk_shift=True)
    else:
        raise ValueError(f.kind)
    return info


def fault_effective(f: Fault, calls: dict) -> bool:
    need = {"expert_swap": "fault_swap", "gdn_outproj_drop": "fault_drop", "ngram_shift": "fault_ngram", "index_shift": "fault_shift"}[f.kind]
    return calls.get(need, 0) > 0


def noise_deltas(path: str) -> tuple[list[float], str]:
    """delta candidates from the P2-3 aggregate: k * (largest indexer |d score| over the layer variants V1,V2,V3,V4,V7,V8 of the sparse layers)."""
    if not os.path.isfile(path):
        return [], "none (p2_3_noise.json not found): fixed absolute deltas only"
    agg = json.load(open(path)).get("aggregate", {}).get("sparse_attn", {})
    vals = [a["indexer_max_abs_dscore_max"] for n, a in agg.items() if n.split("_")[0] in ("V1", "V2", "V3", "V4", "V7", "V8")]
    base = max(vals) if vals else 0.0
    return ([k * base for k in K_FACTORS] if base > 0 else []), f"p2_3_noise.json aggregate sparse_attn max |d score| = {base}"


# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def eval_logits(env: Env, x: dict, h: torch.Tensor) -> tuple[dict, dict]:
    """Final mixer + lm_head of the chain stream against golden final.pt. Returns (metrics, arrays)."""
    name, ids, T = x["name"], x["ids"], x["T"]
    gold = env.gold.final(name)
    full = "logits_f32" in gold
    mixed = env.mixer(h)
    targets = ids[0, 1:]
    lse_l, top1_l, vmargin_l, tgt_l, kl_l, mass_l, klx_l = [], [], [], [], [], [], []
    for i in range(0, T, LM_CHUNK):
        lg = env.lm_head(mixed[:, i : i + LM_CHUNK]).float()[0]
        c = lg.shape[0]
        j = torch.arange(i, i + c)
        lse = lg.logsumexp(-1)
        tv, ti = lg.topk(2, dim=-1)
        gi, gv, glse = gold["top_idx"][i : i + c].long(), gold["top_val"][i : i + c], gold["lse"][i : i + c]
        lpg = gv - glse[:, None]
        pg = lpg.exp()
        lpv = lg.gather(1, gi) - lse[:, None]
        lse_l.append(lse)
        top1_l.append(ti[:, 0])
        vmargin_l.append(tv[:, 0] - tv[:, 1])
        tgt_l.append(lg.gather(1, targets[j.clamp_max(T - 2)][:, None])[:, 0])
        kl_l.append((pg * (lpg - lpv)).sum(-1))
        mass_l.append(pg.sum(-1))
        if full:
            lpg_f = gold["logits_f32"][0, i : i + c].log_softmax(-1)
            klx_l.append((lpg_f.exp() * (lpg_f - lg.log_softmax(-1))).sum(-1))
    lse, top1, vmargin, tgt, kl, mass = (torch.cat(t) for t in (lse_l, top1_l, vmargin_l, tgt_l, kl_l, mass_l))
    nll = (lse - tgt)[: T - 1]
    dnll = nll - gold["nll"]
    gmargin = gold["top_val"][:, 0] - gold["top_val"][:, 1]
    mism = top1 != gold["top_idx"][:, 0].long()
    mm = gmargin[mism]
    met = {
        "positions": T, "argmax_mismatch": int(mism.sum()), "argmax_mismatch_rate": float(mism.double().mean()),
        "gold_margin": qdict(gmargin, (0.001, 0.01, 0.05, 0.1, 0.5, 0.9)), "chain_margin": qdict(vmargin, (0.001, 0.01, 0.05, 0.1, 0.5, 0.9)),
        "gold_margin_at_mismatch": qdict(mm) if mm.numel() else {"n": 0},
        "gold_margin_at_mismatch_sorted_desc": [float(v) for v in mm.sort(descending=True)[0][:50]],
        "gold_margin_fraction_le": {f"{m:g}": float((gmargin <= m).double().mean()) for m in MARGIN_LEVELS},
        "kl_top64_lower_bound": qdict(kl), "gold_top64_mass": qdict(mass),
        "nll_gold_mean": float(gold["nll"].double().mean()), "nll_chain_mean": float(nll.double().mean()),
        "delta_nll": {"mean": float(dnll.double().mean()), "mean_abs": float(dnll.abs().double().mean()), "max_abs": float(dnll.abs().max()),
                      "sum": float(dnll.double().sum()), "n": int(dnll.numel())},
        "chain_top1_vs_target": float((top1[: T - 1] == targets).double().mean()), "gold_top1_vs_target": float(gold["top1_hit"].double().mean()),
    }
    if full:
        met["kl_exact_full_vocab"] = qdict(torch.cat(klx_l))
    arrays = {"mismatch_pos": mism.nonzero()[:, 0].clone(), "mismatch_gold_margin": mm.clone(), "delta_nll": dnll.clone(), "kl_top64": kl.clone(), "gold_margin": gmargin.clone()}
    return met, arrays


def run_chain(env: Env, rep: Report, tag: str, variant: Variant, fault: Fault | None, start: int, names: list[str], work: str, delta_list: list[float]) -> dict:
    """Layer-major chain from `start` to the logits. Returns the summary stored in the output JSON."""
    cfg = env.cfg
    L = cfg.num_hidden_layers
    ctx = [x for x in env.ctx if x["name"] in names]
    longest = max(x["T"] for x in ctx)
    os.makedirs(work, exist_ok=True)
    h = {x["name"]: env.gold.hc_in(x["name"], start) for x in ctx}
    layers_out: dict = {}
    summary: dict = {"tag": tag, "variant": variant.name, "start_layer": start, "inputs": names, "layers": {}, "fault": None}
    t_run = time.perf_counter()
    for idx in range(start, L):
        reset_hwm()
        CALLS.clear()
        t0 = time.perf_counter()
        layer = build_layer(env.drv, idx, variant)
        golds = {x["name"]: env.gold.layer(x["name"], idx) for x in ctx}
        is_fault = fault is not None and fault.layer == idx
        per_input, samples = {}, {}
        with Patches() as P:
            install_variant(P, layer, variant, extra_topk_shift=bool(is_fault and fault.kind == "index_shift"))
            if is_fault:
                summary["fault"] = apply_fault(fault, P, layer, env, idx)
            for x in ctx:
                got = forward_layer(layer, idx, h[x["name"]], x, False)
                keep = x["T"] == longest
                m = layer_metrics(golds[x["name"]], got, cfg, keep, abs_deltas=ABS_DELTAS + tuple(delta_list))
                h[x["name"]] = got["_out"]
                if keep:
                    samples.update(collect_private(m))
                per_input[x["name"]] = strip_private(m)
                del got
        calls = dict(CALLS)
        del layer, golds
        layers_out[str(idx)] = per_input
        atomic_json(os.path.join(work, f"{tag}_layers.json"), layers_out)
        if samples:
            torch.save(samples, os.path.join(work, f"{tag}_samples_layer_{idx:02d}.pt"))
        worst = max((m["hc_out"]["rel_l2"] or 0.0) for m in per_input.values())
        entry = {"seconds": round(time.perf_counter() - t0, 2), "hc_out_rel_l2_worst": worst, "patch_calls": calls,
                 "router_flipped_fraction_max": max(m["router"]["flipped_fraction"] for m in per_input.values())}
        if is_fault:
            entry["fault_effective"] = fault_effective(fault, calls)
            summary["fault"]["effective"] = entry["fault_effective"]
            summary["fault"]["local"] = per_input
        if any("indexer" in m for m in per_input.values()):
            entry["indexer_max_abs_dscore"] = max(m["indexer"]["dscore"].get("max", 0.0) for m in per_input.values() if "indexer" in m)
        summary["layers"][str(idx)] = entry
        rep.step(f"{tag}_layer{idx}", ok=entry.get("fault_effective", True), **{k: v for k, v in entry.items() if k != "patch_calls"}, **mem())
        release()
    # logits
    logits, arrays = {}, {}
    for x in ctx:
        met, arr = eval_logits(env, x, h[x["name"]])
        logits[x["name"]] = met
        arrays[x["name"]] = arr
        torch.save(arr, os.path.join(work, f"{tag}_{x['name']}_logits.pt"))
        rep.step(f"{tag}_logits_{x['name']}", ok=True, argmax_mismatch=met["argmax_mismatch"], delta_nll_mean=met["delta_nll"]["mean"], **mem())
    summary["logits"] = logits
    judged = [n for n in names if env.items[n]["set"] in ("M", "L")]
    pooled: dict = {"inputs": judged}
    if judged:
        n_tok = sum(logits[n]["delta_nll"]["n"] for n in judged)
        pooled.update({"n_target_tokens": n_tok, "delta_nll_mean": sum(logits[n]["delta_nll"]["sum"] for n in judged) / n_tok,
                       "argmax_mismatch": sum(logits[n]["argmax_mismatch"] for n in judged), "positions": sum(logits[n]["positions"] for n in judged)})
    mism_margins = torch.cat([arrays[n]["mismatch_gold_margin"] for n in names]) if names else torch.zeros(0)
    pooled["all_inputs"] = {"argmax_mismatch": int(mism_margins.numel()), "gold_margin_at_mismatch_max": float(mism_margins.max()) if mism_margins.numel() else None,
                            "gold_margin_at_mismatch": qdict(mism_margins) if mism_margins.numel() else {"n": 0}}
    summary["pooled"] = pooled
    summary["seconds"] = round(time.perf_counter() - t_run, 1)
    del h
    return summary


def dec081_view(summary: dict) -> dict:
    """index_shift fault: violations outside the band at the injected layer for every delta candidate, summed over the inputs."""
    local = summary["fault"]["local"]
    out: dict = {"per_input": {}, "total_violations_by_delta": {}, "dense_selection_mismatch_queries": 0}
    for n, m in local.items():
        ix = m.get("indexer", {})
        out["dense_selection_mismatch_queries"] += ix.get("dense_selection_mismatch_queries", 0)
        out["per_input"][n] = {"sparse_queries": ix.get("sparse_queries"), "dense_queries": ix.get("dense_queries"),
                               "dense_selection_mismatch_queries": ix.get("dense_selection_mismatch_queries"), "mismatch_elements": ix.get("mismatch_elements"),
                               "mismatch_distance_to_s512": ix.get("mismatch_distance_to_s512")}
        for grp in ("by_abs_delta", "by_k", "by_epsilon"):
            for key, v in ix.get(grp, {}).items():
                out["total_violations_by_delta"].setdefault(f"{grp}:{key}", {"delta": v["delta"], "violations": 0})["violations"] += v["violations"]
    out["detected_at_every_delta"] = all(v["violations"] > 0 for v in out["total_violations_by_delta"].values()) if out["total_violations_by_delta"] else None
    out["note"] = "violations(delta) = mismatching (query, group) elements whose gold score is farther than delta from s512 (DEC-077 amendment 6.1a PASS condition: >= 1)"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", default="/root/ksh/handoff/serving/task103/inputs")
    ap.add_argument("--golden-dir", default="/root/.cache/huggingface/ksh/t103/golden_v1")
    ap.add_argument("--work-dir", default=WORK_DEFAULT)
    ap.add_argument("--noise-json", default=NOISE_JSON_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--snapshot", default="/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chain-inputs", default="S,M0,L0")
    ap.add_argument("--fault-inputs", default="S,L0")
    ap.add_argument("--runs", default="", help="comma separated run tags (default: both chains, then the four faults)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-disk-gb", type=float, default=10.0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    prior = json.load(open(args.out)) if (args.resume and os.path.isfile(args.out)) else None
    rep = Report(args.out)
    if prior is not None:
        rep.doc = prior
    rep.doc.update({"stage": "P2-4/P2-5"})
    rep.doc.setdefault("runs", {})
    failures: list[str] = []
    all_tags = list(CHAIN_RUNS) + list(FAULTS)
    tags = [t for t in (args.runs.split(",") if args.runs else all_tags) if t]
    if any(t not in all_tags for t in tags):
        raise SystemExit(f"unknown run tags {tags}; known: {all_tags}")

    union = ",".join(dict.fromkeys(args.chain_inputs.split(",") + args.fault_inputs.split(",")))
    env = setup_env(args, rep, union)
    if isinstance(env, int):
        return env
    chain_names = [n for n in env.selected if any(n == t or (t in ("S", "M", "L") and n.startswith(t)) for t in args.chain_inputs.split(","))]
    fault_names = [n for n in env.selected if any(n == t or (t in ("S", "M", "L") and n.startswith(t)) for t in args.fault_inputs.split(","))]
    est = len(tags) * 150_000_000 + 50_000_000
    free = shutil.disk_usage(os.path.dirname(args.work_dir)).free
    print(f"[p2_45] disk estimate (upper bound) {est / 1e9:.2f} GB, limit {args.max_disk_gb} GB, free {free / 1e9:.0f} GB", flush=True)
    rep.step("disk_estimate", ok=est / 1e9 <= args.max_disk_gb, estimate_bytes=est, limit_gb=args.max_disk_gb, free_bytes=free)
    if est / 1e9 > args.max_disk_gb:
        return 3
    deltas, delta_src = noise_deltas(args.noise_json)
    rep.step("setup", ok=True, runs=tags, chain_inputs=chain_names, fault_inputs=fault_names, delta_candidates_from_noise=deltas, delta_source=delta_src,
             abs_deltas=list(ABS_DELTAS), **mem())

    for tag in tags:
        if args.resume and tag in rep.doc["runs"] and rep.doc["runs"][tag].get("done"):
            continue
        is_chain = tag in CHAIN_RUNS
        try:
            if is_chain:
                s = run_chain(env, rep, tag, CHAIN_RUNS[tag], None, 0, chain_names, os.path.join(args.work_dir, "chain"), deltas)
            else:
                f = FAULTS[tag]
                s = run_chain(env, rep, tag, PLAIN, f, f.layer, fault_names, os.path.join(args.work_dir, "faults"), deltas)
                if f.kind == "index_shift":
                    s["dec081"] = dec081_view(s)
                if not s["fault"].get("effective"):
                    failures.append(f"{tag}:fault_not_effective")
            s["done"] = True
            rep.doc["runs"][tag] = s
            rep.flush()
            rep.step(f"run_{tag}", ok=True, seconds=s["seconds"], pooled=s["pooled"], **mem())
        except Exception as e:  # noqa: BLE001
            rep.step(f"run_{tag}", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
            failures.append(tag)
            release()
    rep.doc["pass"] = {"failures": failures, "runs": tags, "inputs_manifest_sha256": env.in_sha, "golden_manifest_sha256": env.gm_sha,
                       "note": "raw distributions only; tolerances are decided elsewhere from this file"}
    rep.flush()
    env.drv.source.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
