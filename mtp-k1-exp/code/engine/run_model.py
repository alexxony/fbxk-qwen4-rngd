# Run (server, submitted by the conductor; see handoff/serving/task103/run_p5_engine.sh):
#   CPU host simulator, isolated layers vs golden_v1 (small, CPU only):
#     /root/ksh/tools/job run -n t103_p5_sim_L03 --npu none --rss-cap 24G --timeout 90m --task TASK-103 -- \
#       bash /root/ksh/handoff/serving/task103/run_p5_engine.sh --simulate --mode layer_check --layers 0,3 --input S0
#   NPU (two chips), after p3/p4: load only / short run / teacher forced / greedy:
#     /root/ksh/tools/job run -n t103_p5_load --npu npu4,npu5 --rss-cap 24G --task TASK-103 -- bash .../run_p5_engine.sh --mode load_only
#     /root/ksh/tools/job run -n t103_p5_short --npu npu4,npu5 --rss-cap 24G --task TASK-103 -- bash .../run_p5_engine.sh --mode greedy --input S0,M0,L2 --prompt-len 128 --decode-steps 4 --ensure
"""TASK-103 P5 engine driver (engine.py): load the sdk_layout weights, run prompts, write judge-format records (qwen4_npu_result_v1, judge/judge.py docstring).

Modes
  load_only    load shared + the selected layers + states, one request reset (U22); records load RSS and the placement of every resident. No forward pass.
  layer_check  isolated layers: layer input = golden_v1 (layer 0: the engine's own embedding rows, compared bit-exactly with golden embed_out; layer >= 1: golden prev_hc_out),
               one prefill chunk of the input (bucket b(len)), outputs block_out / mlp_out / hc_out (/ ple_out) vs golden with the tol `p4_layer.<layer type>` thresholds.
               NOT the p4 verdict: routing and sparse indices are not injected (DEC-081 item 2), the judge decides. With --simulate it runs on the CPU host simulator.
               --decode-last additionally prefills n-1 rows and decodes row n-1 (golden stream row as input) and compares that row: decode units and state continuity.
               Per tensor it also records the per-row relative error (median, max, rows > 0.25) to tell a few flipped routings from a general error.
  tf           teacher forced (DEC-081): prefill `--prefill-len` tokens (default len - `--tf-tail` 32), then teacher-forced decode steps for the rest. Per scored position t
               (logits of position t score token t+1) it stores argmax, top-64 values/ids, logsumexp and the NLL of the target. `--tf-all-rows` also scores EVERY prefilled
               row (U15 + U16 once per row) so the arrays cover positions 0..N-2 as the judge's p5_teacher_forced rule requires (`judge_margin`: n = rows or rows - 1).
               Without it only the last row of each chunk and the decode positions are scored: `positions` lists them and `full_coverage` is false (the judge rule is not met).
  greedy       prefill `--prompt-len` tokens (or per input `--input NAME:LEN`, e.g. L0:4604), then `--decode-steps` greedy decode steps (tokens recorded = steps + 1: the first one comes from the prefill logits).
               The sha256 of the NPU token ids (judge.ids_sha, 8 byte little endian) and its UTC time are written to the record BEFORE any CPU work (DEC-081 item 3);
               the CPU teacher-forcing pass (cpu_tf_file) is a separate, separately permitted step and is not run here.
  p4_layer     P4 layer gate (engine/p4_layer.py docstring): `--p4-cases L:INPUT:decode|prefill[:ROWS],...`; every case in two modes (golden routing / selection injected -> numeric records vs
               golden with the p4_layer tol rows; device routing / selection -> router / indexer records), cold + hot; writes a gate p4 npu_meta.json for judge.py (out/p4_runs/...).
Every input is run `--runs` times (default 2: cold = first run after compile, hot = second run after a U22 reset); the two .pt files must be bit-identical (judge rule).
Results are written after every step (npu_meta.json, run_log.jsonl). Exit code: 0 ok, 1 run failure / failed layer check, 2 setup error (nothing run).
Mixer, lm_head, argmax: U15 + U16 on one row, logits cast to f32 on the host (golden_v1 `logit_rule`).
Not implemented here: MTP (design: P4/P6), 32K certification (host refuses prompt + generated > 4608, design 2.4).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as eng  # noqa: E402  (file next to this one; engine.py loads state.py by file path)
import p4_layer as p4  # noqa: E402

S = eng.S
TASK_DIR = "/root/ksh/handoff/serving/task103"
FORMAT = "qwen4_npu_result_v1"
SNAPSHOT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
TOPK = 64


class SetupError(Exception):
    pass


def parse_layers(txt: str) -> list[int]:
    if txt == "all":
        return list(range(S.NUM_LAYERS))
    out: list[int] = []
    for part in txt.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", required=True, choices=["load_only", "layer_check", "tf", "greedy", "p4_layer"])
    ap.add_argument("--simulate", action="store_true", help="CPU host simulator, no NPU")
    ap.add_argument("--layers", default="all", help="e.g. all | 0,3 | 0-9 (a partial layer set is not a p5 run)")
    ap.add_argument("--input", default="S0", help="input name(s), comma separated (S0..S7, M0, L0..L2; golden_v1 / inputs_*.json)")
    ap.add_argument("--prefill-len", type=int, default=None, help="tf: tokens prefilled (default len - --tf-tail)")
    ap.add_argument("--tf-tail", type=int, default=32)
    ap.add_argument("--tf-all-rows", action="store_true")
    ap.add_argument("--decode-last", action="store_true", help="layer_check: also prefill n-1 rows, then decode the last row with the golden stream row as input (decode units, state continuity)")
    ap.add_argument("--prompt-len", type=int, default=None, help="greedy: prompt length (default: the whole input)")
    ap.add_argument("--decode-steps", type=int, default=4)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--p4-cases", default=None, help="p4_layer: comma separated LAYER:INPUT:decode | LAYER:INPUT:prefill[:ROWS] (e.g. 0:S0:decode,3:L0:prefill:2304)")
    ap.add_argument("--code-root", default=eng.CODE_ROOT_DEFAULT)
    ap.add_argument("--sdk-layout", default="/root/.cache/huggingface/ksh/t103/sdk_layout")
    ap.add_argument("--snapshot", default=SNAPSHOT)
    ap.add_argument("--inputs-dir", default=f"{TASK_DIR}/inputs")
    ap.add_argument("--golden-manifest", default="/root/.cache/huggingface/ksh/t103/golden_v1/golden_manifest.json")
    ap.add_argument("--tol", default=f"{TASK_DIR}/out/tol_qwen4_35b_a3b_fp8.json")
    ap.add_argument("--expect-tol-sha", default=None)
    ap.add_argument("--freeze-sha-file", default="/root/ksh/env/conda_torch2606b0.freeze.sha256")
    ap.add_argument("--cache-dir", default="/root/ksh/cache/t103/fc/shared", help="P4/P5 shared compile cache (design 3 (d)); must be filled with the same call boundary / compiler_config")
    ap.add_argument("--ensure", action="store_true", help="cache_context(ensure=True): a miss fails instead of compiling (design 4 short run)")
    ap.add_argument("--failure-dir", default=f"{TASK_DIR}/out/compile_failures/p5_engine")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--verify-sha", action="store_true", help="sha256-check every sdk_layout tensor while loading (slow)")
    a = ap.parse_args(argv)
    if a.runs < 1:
        raise SetupError("--runs must be >= 1")
    a.layers_list = parse_layers(a.layers)
    a.full_model = (a.layers_list == list(range(S.NUM_LAYERS))) and not a.simulate
    a.input_names = [x for x in a.input.split(",") if x]
    a.out_dir = a.out_dir or f"{TASK_DIR}/out/{'p4_runs' if a.mode == 'p4_layer' else 'p5_runs'}/{a.mode}{'_sim' if a.simulate else ''}__{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    return a


# ------------------------------------------------------------------------------------------------------ inputs / golden
def load_ids(inputs_dir: str, name: str) -> list[int]:
    path = os.path.join(inputs_dir, f"inputs_{name[0]}.json")
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise SetupError(f"cannot read {path}: {e}")
    for s in doc["sequences"]:
        if s["name"] == name:
            ids = [int(i) for i in s["ids"]]
            sha = hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in ids)).hexdigest()
            if sha != s["ids_sha256"] or len(ids) != s["length"]:
                raise SetupError(f"input {name}: ids differ from their recorded sha256 ({path})")
            return ids
    raise SetupError(f"input {name} not in {path}")


def ids_sha(ids) -> str:
    """judge.py ids_sha: 8-byte little-endian signed per id."""
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def layer_type(l: int) -> str:
    if l == S.PLE_LAYER:
        return "linear_attention_ple"
    return "indexed_attention" if S.is_attention(l) else "linear_attention"


class Meta:
    def __init__(self, a, rt, freeze):
        self.a, self.rt = a, rt
        self.doc = {"format": FORMAT, "gate": "p5" if a.full_model else "engine_partial", "env_freeze_sha256": freeze, "indexer_geometry": {"ratio": 4, "k": 512},
                    "run_status": "running", "records": [], "shapes": {"enumerated": [], "compiled": []}, "short_run": {}, "run": {"mode": a.mode, "args": vars(a) | {"layers_list": "see layers"}}}

    def flush(self):
        rt = self.rt
        self.doc["shapes"]["compiled"] = [{"unit": u, "shape": s} for (u, s), k in sorted(rt.kerns.items()) if k.ok > 0]
        self.doc["run"]["report"] = rt.report()
        self.doc["run"]["phases_n"] = len(rt.phases)
        rt.ru.write_json_atomic(os.path.join(self.a.out_dir, "npu_meta.json"), self.doc)


def tensors_meta(d: dict) -> dict:
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in d.items()}


def bytes_equal(a, b) -> bool:
    import torch

    def raw(t):
        return t.contiguous().reshape(-1).view(torch.uint8)

    return set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and bool((raw(a[k]) == raw(b[k])).all()) for k in a)


# ------------------------------------------------------------------------------------------------------ layer_check
def compare_layer(ru, torch, thr: dict, cap: dict, golden: dict, rows: slice, take: slice):
    """Metrics of the captured tensors (ple_out, block_out, mlp_out, hc_out) vs golden rows with the tol p4_layer thresholds of the layer type.
    Besides rel_l2 / rel_max: per-row relative error (median, max, rows above 0.25) to tell a few flipped routings from a general error."""
    out, ok_all = {}, True
    for key in ("ple_out", "block_out", "mlp_out", "hc_out"):
        if key not in cap or key not in golden:
            continue
        g = golden[key]
        gold = g.reshape(g.shape[-2], g.shape[-1])[rows]
        c = cap[key]
        npu = c.reshape(c.shape[0], -1)[take]
        m = ru.tensor_metrics(npu, gold)
        m["finite"] = bool(torch.isfinite(npu.float()).all())
        m["rel_l2_threshold"], m["rel_max_threshold"] = thr[f"{key}.rel_l2"], thr["rel_max_loose"][key]
        m["pass"] = bool(m["finite"] and m["rel_l2"] <= m["rel_l2_threshold"] and m["rel_max"] <= m["rel_max_threshold"])
        d = (npu.double() - gold.double()).norm(dim=1) / gold.double().norm(dim=1).clamp_min(1e-30)
        m["row_rel_median"], m["row_rel_max"], m["rows_gt_0p25"], m["rows"] = float(d.median()), float(d.max()), int((d > 0.25).sum()), int(d.numel())
        ok_all = ok_all and m["pass"]
        out[key] = m
    return out, ok_all


def hf_moe_on_own_input(rt, e, l: int, x_rows, mlp_rows, thr: dict) -> dict:
    """Simulation only (the MoE weights are host tensors): the HF MoE block (independent reference, kernels/bf16_variants.py reference_u13: dequantized FP8 experts,
    eager routing) applied to the engine's OWN MoE input rows, against the engine's MoE output. It separates the MoE kernel error from the input drift that makes
    the golden comparison fail when the routing of a few rows flips (the tol file p4 thresholds assume gold routing injection, DEC-081 item 2)."""
    spec = sys.modules["spec"]
    n = int(x_rows.shape[0])
    ref = e.bv.reference_u13(spec.Shape("moe_check", {"T": n}), (x_rows.contiguous(), *[r.t for r in e.w[l]["moe"]]))["out0"]
    m = rt.ru.tensor_metrics(mlp_rows, ref)
    d = (mlp_rows.double() - ref.double()).norm(dim=1) / ref.double().norm(dim=1).clamp_min(1e-30)
    m["row_rel_median"], m["row_rel_max"], m["rows_gt_0p25"] = float(d.median()), float(d.max()), int((d > 0.25).sum())
    m["rel_l2_threshold"] = thr["mlp_out.rel_l2"]
    m["pass"] = bool(m["rel_l2"] <= m["rel_l2_threshold"])
    return m


def run_layer_check(a, rt, e, tol, meta: Meta) -> int:
    torch, ru = rt.torch, rt.ru
    name = a.input_names[0]
    ids = load_ids(a.inputs_dir, name)
    n = len(ids)
    plan = S.plan_chunks(n)
    if a.decode_last and len(plan) != 1:
        raise SetupError(f"--decode-last needs a one-chunk input; {name} has {n} tokens = {len(plan)} chunks")
    npre = n - 1
    Pp = S.bucket_for(npre) if npre <= S.CHUNK else None
    meta.doc["shapes"]["enumerated"] = eng.enumerate_shapes(e.layers, [n] + ([npre] if a.decode_last else []), [npre] if a.decode_last else [])

    def pad(k: int, rows: int):
        return torch.tensor(ids[:k] + [S.EOS] * (rows - k), dtype=torch.long)

    def pad_chunk(ch):
        return torch.tensor(ids[ch.p0:ch.p0 + ch.n] + [S.EOS] * (ch.P - ch.n), dtype=torch.long)

    results = []
    meta.doc["run"]["layer_check"] = results
    rc = 0
    for l in e.layers:
        item = {"layer": l, "layer_type": layer_type(l), "input": name, "n": n, "chunks": [list(c) for c in plan], "tensors": {}, "phases": []}
        results.append(item)
        try:
            golden, ginfo = ru.load_golden(a.golden_manifest, tol["basis"]["golden_manifest_sha256"], "layer", name, l)
            item["golden_files"] = ginfo["files"]
            thr = tol["p4_layer"][layer_type(l)]
            e.start_request()
            rows: dict[str, list] = {}
            emb_rows = []
            for ci, ch in enumerate(plan):
                ids_pad = pad_chunk(ch)
                if l == 0:
                    emb = e.embed.rows(ids_pad)
                    emb_rows.append(emb[:ch.n])
                    h_in = emb.repeat(1, 4).contiguous()
                else:
                    h_in = torch.zeros(ch.P, 8192, dtype=torch.bfloat16)
                    h_in[:ch.n] = golden["prev_hc_out"].reshape(n, 8192)[ch.p0:ch.p0 + ch.n]
                cap: dict = {}
                with rt.phase("layer_check", layer=l, chunk=ci, p0=ch.p0, n=ch.n, P=ch.P):
                    cap["hc_out"] = eng.fit(rt.to_host(e.layer_forward(l, h_in, eng.Call(f"P{ch.P}", ch.P, ch.p0, ch.n, True, ids_pad), cap)), (ch.P, 8192))
                item["phases"].append(rt.phases[-1])
                for k, v in cap.items():
                    rows.setdefault(k, []).append(v.reshape(ch.P, -1)[:ch.n])
            cap_all = {k: torch.cat(v) for k, v in rows.items()}
            if l == 0:
                ge = golden["embed_out"].reshape(n, 2048)
                item["embed_exact_vs_golden"] = bool(torch.equal(torch.cat(emb_rows).contiguous().view(torch.int16), ge.contiguous().view(torch.int16)))
            item["tensors"], ok_all = compare_layer(ru, torch, thr, cap_all, golden, slice(0, n), slice(0, n))
            if "router_ids" in cap_all and "router_topk_idx" in golden:  # record only: router selection is judged by the judge router rule (gap band 0.0625)
                gi = golden["router_topk_idx"].reshape(-1, 8)[:n].long()
                ni = cap_all["router_ids"].reshape(n, -1).long()
                same = (gi.sort(dim=1).values == ni.sort(dim=1).values).all(dim=1)
                item["router_set_equal_rows"] = {"equal": int(same.sum()), "rows": n}
            if rt.simulate:
                item["mlp_out_vs_hf_on_own_input"] = hf_moe_on_own_input(rt, e, l, cap_all["mlp_in"], cap_all["mlp_out"], thr)
            item["pass"] = bool(ok_all and item.get("embed_exact_vs_golden", True))
            if a.decode_last:
                # prefill the first n-1 rows (bucket b(n-1)), then decode row n-1 with the golden stream row as input: decode units + state continuity
                # (GDN ssm/conv snapshot of 127 valid rows, indexer tail of a partial group, KV slots, PLE conv state, n-gram history)
                idp = pad(npre, Pp)
                if l == 0:
                    h_pre = e.embed.rows(idp).repeat(1, 4).contiguous()
                    h_row = e.embed.rows(ids[n - 1:n]).repeat(1, 4).contiguous()
                else:
                    h_pre = torch.zeros(Pp, 8192, dtype=torch.bfloat16)
                    h_pre[:npre] = golden["prev_hc_out"].reshape(n, 8192)[:npre]
                    h_row = golden["prev_hc_out"].reshape(n, 8192)[n - 1:n].contiguous()
                e.start_request()
                with rt.phase("layer_check_prefill_n-1", layer=l, n=npre, P=Pp):
                    e.layer_forward(l, h_pre, eng.Call(f"P{Pp}", Pp, 0, npre, True, idp))
                capd: dict = {}
                with rt.phase("layer_check_decode", layer=l, pos=n - 1):
                    h1 = eng.fit(rt.to_host(e.layer_forward(l, h_row, eng.Call("decode", 1, n - 1, 1, False, torch.tensor(ids[n - 1:n], dtype=torch.long)), capd)), (1, 8192))
                capd["hc_out"] = h1
                dec, dec_ok = compare_layer(ru, torch, thr, capd, golden, slice(n - 1, n), slice(0, 1))
                item["decode_last"] = {"tensors": dec, "pass": dec_ok, "phase": rt.phases[-1]}
                if rt.simulate:
                    item["decode_last"]["mlp_out_vs_hf_on_own_input"] = hf_moe_on_own_input(rt, e, l, capd["mlp_in"], capd["mlp_out"], thr)
                item["pass"] = bool(item["pass"] and dec_ok)
            if not item["pass"]:
                rc = 1
        except Exception as ex:  # noqa: BLE001 - one failing layer must not hide the others
            item["pass"] = False
            item["error"] = f"{type(ex).__name__}: {str(ex)[:1500]}"
            item["traceback"] = traceback.format_exc()[-4000:]
            rc = 1
        meta.flush()
        print(json.dumps({"layer": l, "pass": item["pass"], "error": item.get("error")}), flush=True)
    meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "steps": 1 if a.decode_last else 0}
    return rc


# ------------------------------------------------------------------------------------------------------ scoring
class Scorer:
    """Per scored position: argmax, top-64 (f32 values, ids), logsumexp, NLL of the target token (position t scores token t+1)."""

    def __init__(self, torch, ids: list[int]):
        self.torch, self.ids = torch, ids
        self.rows: dict[int, tuple] = {}

    def add(self, pos: int, lg):
        torch = self.torch
        tv, ti = torch.topk(lg, TOPK)
        lse = torch.logsumexp(lg.double(), 0).float()
        tgt = self.ids[pos + 1] if pos + 1 < len(self.ids) else -1
        nll = float(lse - lg[tgt]) if tgt >= 0 else float("nan")
        self.rows[pos] = (int(ti[0]), tv.clone(), ti.to(torch.int32), float(lse), nll)

    def tensors(self):
        torch = self.torch
        n = len(self.ids)
        need = list(range(n - 1))
        full = all(p in self.rows for p in need)
        pos = need if full else sorted(self.rows)
        r = [self.rows[p] for p in pos]
        out = {"positions": torch.tensor(pos, dtype=torch.int32), "argmax": torch.tensor([x[0] for x in r], dtype=torch.int64),
               "top_val": torch.stack([x[1] for x in r]) if r else torch.zeros(0, TOPK), "top_idx": torch.stack([x[2] for x in r]) if r else torch.zeros(0, TOPK, dtype=torch.int32),
               "lse": torch.tensor([x[3] for x in r], dtype=torch.float32), "nll": torch.tensor([x[4] for x in r], dtype=torch.float32)}
        return out, full


def check_limit(total_tokens: int):
    if total_tokens > S.CERTIFIED_MAX_TOKENS:
        raise SetupError(f"prompt + generated = {total_tokens} > {S.CERTIFIED_MAX_TOKENS} (design 2.4 certification limit)")


def golden_compare(rt, a, tol, nm: str, out: dict, pre: int) -> dict:
    """Record-only diagnostics of the cold tf tensors against golden_v1 `final` (independent CPU reference; the judge p5_teacher_forced rule stays the verdict):
    argmax agreement, positions with gold top1-top2 margin > m and the mismatches among them (rule: 0), delta NLL (mean NPU - gold), and `kl_top64_lower_bound`:
    sum over the gold top-64 ids of p_gold (log p_gold - log q_npu), q from the NPU top-64 (an id missing there gets the NPU 64th value, which can only lower the term's -log q)."""
    torch, ru = rt.torch, rt.ru
    man_sha = ru.sha256_file(a.golden_manifest)
    if man_sha != tol["basis"]["golden_manifest_sha256"]:
        raise SetupError(f"golden manifest sha256 {man_sha} != tol basis")
    with open(a.golden_manifest, encoding="utf-8") as f:
        rec = json.load(f)["final"][nm]
    path = os.path.join(os.path.dirname(os.path.abspath(a.golden_manifest)), rec["file"])
    if ru.sha256_file(path) != rec["sha256"]:
        raise SetupError(f"golden file sha256 differs from the manifest: {path}")
    g = torch.load(path, weights_only=True)
    m = float(tol["p5_model"]["margin_m"])
    pos = out["positions"].long()
    gtv, gti, glse = g["top_val"][pos].double(), g["top_idx"][pos].long(), g["lse"][pos].double()
    margin = gtv[:, 0] - gtv[:, 1]
    am = out["argmax"].long()
    mism = am != gti[:, 0]
    big = margin > m
    viol = mism & big
    nll_ok = pos < g["nll"].numel()
    dn = (out["nll"].double()[nll_ok] - g["nll"].double()[pos[nll_ok]])
    ntv, nti, nlse = out["top_val"].double(), out["top_idx"].long(), out["lse"].double()
    eq = gti[:, :, None] == nti[:, None, :]
    found = eq.any(2)
    nval = torch.where(eq, ntv[:, None, :], torch.full_like(ntv[:, None, :], float("-inf"))).max(2).values
    nval = torch.where(found, nval, ntv[:, -1:].expand_as(nval))
    lp = gtv - glse[:, None]
    kl = (lp.exp() * (lp - (nval - nlse[:, None]))).sum(1)
    dec = pos >= pre
    return {"positions": int(pos.numel()), "argmax_match": int((~mism).sum()), "argmax_match_rate": float((~mism).double().mean()), "argmax_mismatches": int(mism.sum()),
            "margin_m": m, "positions_margin_gt_m": int(big.sum()), "margin_violations": int(viol.sum()), "mismatches_margin_le_m": int((mism & ~big).sum()),
            "gold_margin_at_mismatch_max": float(margin[mism].max()) if bool(mism.any()) else None,
            "decode_positions": int(dec.sum()), "decode_argmax_mismatches": int((mism & dec).sum()), "decode_margin_violations": int((viol & dec).sum()),
            "delta_nll_mean": float(dn.mean()), "delta_nll_abs_mean": float(dn.abs().mean()), "nll_gold_mean": float(g["nll"].double()[pos[nll_ok]].mean()),
            "nll_npu_mean": float(out["nll"].double()[nll_ok].mean()), "kl_top64_lower_bound_mean": float(kl.mean()), "kl_top64_ids_missing_in_npu_top64": int((~found).sum()),
            "mismatch_positions": [int(p) for p in pos[mism][:200]]}


def run_tf(a, rt, e, tol, meta: Meta) -> int:
    torch = rt.torch
    names = a.input_names
    plens, dpos = [], []
    seqs = {}
    for nm in names:
        ids = load_ids(a.inputs_dir, nm)
        check_limit(len(ids))
        pre = a.prefill_len if a.prefill_len is not None else max(1, len(ids) - a.tf_tail)
        if not (1 <= pre <= len(ids)):
            raise SetupError(f"--prefill-len {pre} outside [1, {len(ids)}] for {nm}")
        seqs[nm] = (ids, pre)
        plens.append(pre)
        dpos += list(range(pre, len(ids)))
    meta.doc["shapes"]["enumerated"] = eng.enumerate_shapes(e.layers, plens, dpos, lev=rt.lev)
    rc, steps = 0, 0
    for nm in names:
        ids, pre = seqs[nm]
        files = []
        outs = []
        full = False
        for run_i in range(a.runs):
            tag = ("cold", "hot")[run_i] if a.runs == 2 else f"run{run_i}"
            sc = Scorer(torch, ids)
            e.start_request()
            e.prefill(ids[:pre], row_cb=sc.add, all_rows=a.tf_all_rows)
            for t in range(pre, len(ids)):
                sc.add(t, e.decode(ids[t], t))
                steps += 1
            out, full = sc.tensors()
            fn = f"{tag}_{nm}.pt"
            torch.save(out, os.path.join(a.out_dir, fn))
            files.append(fn)
            outs.append(out)
            meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "steps": steps}
        rec = {"id": f"p5_tf_{nm}", "type": "p5_teacher_forced", "input": nm, "gold": {"kind": "final", "input": nm}, "cold_file": files[0], "hot_file": files[-1],
               "tensors": tensors_meta(outs[0]), "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "prefill_len": pre, "tokens": len(ids),
               "tf_all_rows": a.tf_all_rows, "full_coverage": full, "positions_scored": int(outs[0]["positions"].numel()),
               "cold_hot_bit_identical": bool(bytes_equal(outs[0], outs[-1])) if a.runs > 1 else None}
        if not full:
            rec["coverage_note"] = ("positions covers only the last row of each prefill chunk and the decode positions: judge_margin needs n = rows or rows - 1 aligned by position; "
                                    "use --tf-all-rows or extend the judge")
        try:
            rec["vs_golden"] = golden_compare(rt, a, tol, nm, outs[0], pre)
        except Exception as ex:  # noqa: BLE001 - the NPU tensors are already saved; the judge does not need this record-only block
            rec["vs_golden"] = {"error": f"{type(ex).__name__}: {str(ex)[:500]}"}
        print(json.dumps({"input": nm, "vs_golden": {k: v for k, v in rec["vs_golden"].items() if k != "mismatch_positions"}}), flush=True)
        meta.doc["records"].append(rec)
        meta.flush()
        if a.runs > 1 and not rec["cold_hot_bit_identical"]:
            rc = 1
        if "error" in rec["vs_golden"] or rec["vs_golden"].get("margin_violations"):
            rc = 1
    return rc


def run_greedy(a, rt, e, tol, meta: Meta) -> int:
    """--input entries are NAME or NAME:LEN (prompt = first LEN ids of NAME, e.g. L0:4604; plain NAME uses --prompt-len or the whole input). A NAME:LEN entry is labelled NAME_pLEN
    in the record id / files, so one process can run several prompt lengths of one input (design 4 short run)."""
    torch = rt.torch
    plens, dpos, seqs = [], [], {}
    for spec in a.input_names:
        base, _, plen_txt = spec.partition(":")
        ids = load_ids(a.inputs_dir, base)
        plen = int(plen_txt) if plen_txt else (a.prompt_len if a.prompt_len is not None else len(ids))
        if not (1 <= plen <= len(ids)):
            raise SetupError(f"prompt length {plen} outside [1, {len(ids)}] for {base}")
        check_limit(plen + a.decode_steps)  # rows written to the KV / state: the prompt + the decode inputs (the last sampled token is never fed back)
        label = f"{base}_p{plen}" if plen_txt else base
        if label in seqs:
            raise SetupError(f"duplicate greedy input {label}")
        seqs[label] = (base, ids[:plen])
        plens.append(plen)
        dpos += list(range(plen, plen + a.decode_steps))
    meta.doc["shapes"]["enumerated"] = eng.enumerate_shapes(e.layers, plens, dpos, lev=rt.lev)
    rc, steps = 0, 0
    for nm, (base, prompt) in seqs.items():
        files, outs, toks_runs = [], [], []
        for run_i in range(a.runs):
            tag = ("cold", "hot")[run_i] if a.runs == 2 else f"run{run_i}"
            e.start_request()
            lg = e.prefill(prompt)
            toks, tvs, tis = [], [], []
            pos = len(prompt)
            for j in range(a.decode_steps + 1):
                tv, ti = torch.topk(lg, TOPK)
                tok = int(ti[0])
                toks.append(tok)
                tvs.append(tv.clone())
                tis.append(ti.to(torch.int32))
                if j < a.decode_steps:
                    lg = e.decode(tok, pos)
                    pos += 1
                    steps += 1
            out = {"tokens": torch.tensor(toks, dtype=torch.int64), "npu_top_val": torch.stack(tvs), "npu_top_idx": torch.stack(tis)}
            fn = f"{tag}_{nm}.pt"
            torch.save(out, os.path.join(a.out_dir, fn))
            files.append(fn)
            outs.append(out)
            toks_runs.append(toks)
            meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "steps": steps}
        rec = {"id": f"p5_greedy_{nm}", "type": "p5_greedy", "input": nm, "input_name": base, "cold_file": files[0], "hot_file": files[-1], "tensors": tensors_meta(outs[0]),
               "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "prompt_len": len(prompt), "decode_steps": a.decode_steps,
               "npu_tokens_sha256": ids_sha(toks_runs[0]), "npu_tokens_recorded_utc": utc(), "cpu_tf_file": None,
               "cpu_tf_status": "pending: CPU teacher forcing over prompt + these tokens needs its own computation permission (DEC-081 item 3); sha recorded before it",
               "cold_hot_bit_identical": bool(bytes_equal(outs[0], outs[-1])) if a.runs > 1 else None}
        meta.doc["records"].append(rec)
        meta.flush()
        if a.runs > 1 and not rec["cold_hot_bit_identical"]:
            rc = 1
    return rc


def run_load_only(a, rt, e, tol, meta: Meta) -> int:
    meta.doc["shapes"]["enumerated"] = []
    e.start_request()
    meta.doc["run"]["residents"] = {"count": len(e.residents), "bytes_state": sum(r.nbytes for r in e.residents)}
    meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "steps": 0}
    return 0


# ------------------------------------------------------------------------------------------------------ main
def execute(a) -> int:
    if os.environ.get("FURIOSA_TORCH_PROFILE") != "warn":
        raise SetupError(f"FURIOSA_TORCH_PROFILE={os.environ.get('FURIOSA_TORCH_PROFILE')!r}, must be 'warn' before the furiosa import (KN-013); use run_p5_engine.sh")
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.exists(os.path.join(a.out_dir, "npu_meta.json")):
        raise SetupError(f"out dir already holds an npu_meta.json: {a.out_dir}")
    if a.simulate is False and not a.cache_dir:
        raise SetupError("--cache-dir needed")
    rt = eng.Runtime(a.simulate, code_root=a.code_root, device=a.device, cache_dir=None if a.simulate else a.cache_dir, ensure=a.ensure,
                     failure_dir=None if a.simulate else a.failure_dir, threads=a.threads, log_path=os.path.join(a.out_dir, "run_log.jsonl"))
    ru = rt.ru
    try:
        tol, tol_sha = ru.load_tol(a.tol, a.expect_tol_sha or ru.TOL_SHA256_EXPECTED)
        freeze = ru.read_freeze_sha(a.freeze_sha_file)
    except ru.SetupError as ex:
        raise SetupError(str(ex))
    meta = Meta(a, rt, freeze)
    meta.doc["run"].update({"start_utc": utc(), "host": os.uname().nodename, "pid": os.getpid(), "simulate": a.simulate, "tol": {"file": os.path.abspath(a.tol), "sha256": tol_sha},
                            "packages": ru.package_versions(), "furiosa_smi": {} if a.simulate else ru.smi_versions(), "fusion": str(rt.fusion),
                            "cache": {"dir": a.cache_dir, "ensure": a.ensure, "files_before": ru.count_files(a.cache_dir) if not a.simulate else None},
                            "layers": a.layers_list, "env": {k: v for k, v in os.environ.items() if k.startswith(("NPU", "FURIOSA"))}})
    meta.flush()
    e = eng.Engine(rt, a.layers_list, a.sdk_layout, a.snapshot, verify_sha=a.verify_sha)
    rc = 1
    try:
        e.load()
        meta.doc["run"]["load"] = {"rss_hwm_gib": rt.rss_gib(), "phases": [p for p in rt.phases if p["phase"].startswith("load")][-3:], "embed_preads": e.embed.preads}
        meta.flush()
        fn = {"load_only": run_load_only, "layer_check": run_layer_check, "tf": run_tf, "greedy": run_greedy,
              "p4_layer": lambda a_, rt_, e_, tol_, meta_: p4.run_p4(a_, rt_, e_, tol_, meta_, eng, load_ids)}[a.mode]
        rc = fn(a, rt, e, tol, meta)
        meta.doc["run_status"] = "OK" if rc == 0 else "CHECK_FAILED"
    except SetupError:
        meta.doc["run_status"] = "SETUP_ERROR"
        raise
    except BaseException as ex:  # noqa: BLE001 - recorded, rc 1
        meta.doc["run_status"] = "FAILED"
        meta.doc["run"]["error"] = f"{type(ex).__name__}: {str(ex)[:2000]}"
        meta.doc["run"]["traceback"] = traceback.format_exc()[-6000:]
        print(meta.doc["run"]["error"], file=sys.stderr, flush=True)
        rc = 1
    finally:
        meta.doc["run"]["end_utc"] = utc()
        meta.doc["run"]["rss_peak_gib"] = rt.rss_gib()
        meta.flush()
        e.close()
        rt.close()
    return rc


def main(argv=None) -> int:
    try:
        return execute(parse(sys.argv[1:] if argv is None else argv))
    except SetupError as ex:
        print(f"SETUP ERROR: {ex}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

