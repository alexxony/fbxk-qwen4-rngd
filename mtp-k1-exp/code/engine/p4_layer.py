"""TASK-103 P4 layer gate driver (mode `p4_layer` of run_model.py; judge format qwen4_npu_result_v1, gate p4).

One case = one layer, one input set, one shape kind, executed through the ENGINE path (the units chained exactly as Engine.layer_forward does):
  decode   : prefill rows [0, n-1) of the input (state: KV, indexer keys, GDN ssm/conv, PLE conv state, n-gram history), then decode row n-1.   Judged: the decode call.
  prefill  : rows [0, rows) in plan_chunks(rows) chunks (S0: one P256 chunk with 128 real rows; L0 with rows=2304: chunk 0 = P2048 dense, chunk 1 = P256 sparse).  Judged: every chunk.
Layer input is NEVER the previous NPU output: golden_v1 `prev_hc_out` (layer >= 1) or `embed_out` repeated 4x (layer 0), real rows only; padded rows are zeros (layer 0: embedding of eos).
Two modes per case, each run `--runs` times (cold = first run in the mode, hot = the next one after a U22 reset; the two .pt files must be bit-identical):
  inj      numeric records block_out / mlp_out / hc_out (/ ple_out) vs golden_v1 with the tol p4_layer row of the layer type. Golden routing (router_topk_idx / router_topk_w) is injected
           into U13a_inj / U13b_inj and, for attention layers, the golden indexer_idx selection replaces the device selection (DEC-077 p4 row, DEC-081 item 2).
  default  device routing / device selection: `router` records (top-8 set vs golden router_logits with the 0.0625 gap band) and, where the device U10 selection runs (sparse regime:
           prefill chunk with p0 > 0, decode with more than 2051 visible tokens), `indexer` records (DEC-081 band delta 0.12). No tolerance is changed.
Collective: `measured` = explicit collectives of the judged call = sum over the calls really made (Kern.__call__ count) x the static per-call value of each unit
(engine.py `ph.explicit_collectives +=`, design 5.3 step 2; execution count not measured). Design values: DESIGN_COLLECTIVES (design v2.3 5.1 / 5.2, independent of the kernel specs).
Files written to the out dir: npu_meta.json (records + run.p4 summary with local metrics), cases/<case>/<mode>_{cold,hot}.pt, collective_design.json, expected_records.json
(pass to `judge.py --expect-records`, so a case that did not run cannot pass silently). The verdict is judge.py's; the local metrics here are for orientation.
"""
from __future__ import annotations

import json
import os
import traceback

from typing import Any

DEFAULT_COLLECTIVE_NOTE = "engine.py Kern.__call__: ph.explicit_collectives += self.static_per_call (calls really made x static per-call value, design 5.3 step 2)"
# design v2.3 section 5.1 (decode) / 5.2 (prefill chunk), per layer: GDN decode 3 (U5 1, U7 1, U13a 1), attention decode 2 (U12 1, U13a 1), PLE decode +0 (U14 decode 0);
# prefill GDN 6 (U4 1, U6 1, U7 1, U13b 3), attention 6 (U8 1, U9 1, U12 1, U13b 3), PLE +1 (U14); injected routing: U13a_inj 1, U13b_inj 2 (section 3 U13 inj) -> prefill -1.
DESIGN_COLLECTIVES = {
    "linear_attention.decode.inj": 3, "linear_attention.decode.default": 3, "linear_attention.prefill.inj": 5, "linear_attention.prefill.default": 6,
    "linear_attention_ple.decode.inj": 3, "linear_attention_ple.decode.default": 3, "linear_attention_ple.prefill.inj": 6, "linear_attention_ple.prefill.default": 7,
    "indexed_attention.decode.inj": 2, "indexed_attention.decode.default": 2, "indexed_attention.prefill.inj": 5, "indexed_attention.prefill.default": 6,
}
TENSORS = ("block_out", "mlp_out", "hc_out")
TOPK = 8


class P4Error(Exception):
    pass


def parse_cases(txt: str) -> list[dict]:
    """`L:INPUT:KIND[:ROWS]`, comma separated; KIND decode | prefill; ROWS = prefilled tokens (prefill only, default the whole input)."""
    out = []
    for part in [p for p in txt.split(",") if p]:
        f = part.split(":")
        if len(f) not in (3, 4) or f[2] not in ("decode", "prefill") or (len(f) == 4 and f[2] != "prefill"):
            raise P4Error(f"bad case {part!r}: want LAYER:INPUT:decode | LAYER:INPUT:prefill[:ROWS] (LAYER = number or mtp)")
        out.append({"layer": 40 if f[0] == "mtp" else int(f[0]), "input": f[1], "kind": f[2], "rows": int(f[3]) if len(f) == 4 else None})
    return out


class Ctx:
    def __init__(self, a, rt, e, tol, meta, J, eng, load_ids):
        self.a, self.rt, self.e, self.tol, self.meta, self.J, self.eng, self.load_ids = a, rt, e, tol, meta, J, eng, load_ids
        self.S, self.torch, self.ru = eng.S, rt.torch, rt.ru
        self._gold: dict = {}
        self.cases_summary: list[dict] = []
        self.counter_source = DEFAULT_COLLECTIVE_NOTE
        for i, line in enumerate(open(eng.__file__, encoding="utf-8"), 1):
            if "ph.explicit_collectives += self.static_per_call" in line:
                self.counter_source = f"{os.path.basename(eng.__file__)}:{i} (ph.explicit_collectives += self.static_per_call, one add per real Kern call, design 5.3 step 2)"
                break

    def layer_type(self, l: int) -> str:
        S = self.S
        return "linear_attention_ple" if l == S.PLE_LAYER else ("indexed_attention" if S.is_attention(l) else "linear_attention")

    def golden(self, name: str, l: int):
        key = (name, l)
        if key not in self._gold:
            man_sha = self.tol["basis"]["golden_manifest_sha256"]
            if l == self.S.MTP_LAYER:  # golden mtp.pt (MTP decoder block captures, positions j <-> main position j) + embed_out + the main stream after layer 39 (U17 `previous_hidden`)
                g, info = self.ru.load_golden(self.a.golden_manifest, man_sha, "mtp", name, None)
                g39, info39 = self.ru.load_golden(self.a.golden_manifest, man_sha, "layer", name, 39)
                g = dict(g)
                g["hc39"] = g39["hc_out"]
                info = {**info, "hc39_files": info39["files"]}
            else:
                g, info = self.ru.load_golden(self.a.golden_manifest, man_sha, "layer", name, l)
            ids = self.load_ids(self.a.inputs_dir, name)
            self._gold[key] = (g, info, ids)
            if len(self._gold) > 3:
                self._gold.pop(next(iter(self._gold)))
        return self._gold[key]

    def nrows(self, l: int, ids) -> int:
        """Rows of the layer's stream: the MTP layer pairs token t+1 with the main stream at t, so n - 1 rows (golden mtp.pt has n - 1 rows)."""
        return len(ids) - 1 if l == self.S.MTP_LAYER else len(ids)

    def gold_base(self, case: dict) -> dict:
        if case["layer"] == self.S.MTP_LAYER:
            return {"kind": "mtp", "input": case["input"]}
        return {"kind": "layer", "layer": case["layer"], "input": case["input"]}


def plan_units(ctx: Ctx, case: dict, n: int) -> list[dict]:
    """Judged calls of a case: tag, absolute first row p0, real rows, rows handed to the kernels T, sparse (the device U10 selection runs in the default mode)."""
    S, l = ctx.S, case["layer"]
    attn = S.is_attention(l)
    if case["kind"] == "decode":
        return [{"tag": "dec", "p0": n - 1, "n": 1, "T": 1, "shape": "decode", "prefill": False, "sparse": attn and n > S.DENSE_MAX_VISIBLE}]
    rows = case["rows"] or n
    return [{"tag": f"c{ci}", "p0": ch.p0, "n": ch.n, "T": ch.P, "shape": f"P{ch.P}", "prefill": True, "sparse": attn and ch.p0 > 0} for ci, ch in enumerate(S.plan_chunks(rows))]


def case_id(case: dict) -> str:
    return ("MTP" if case["layer"] == 40 else f"L{case['layer']}") + f"_{case['input']}_{case['kind']}" + (f"{case['rows']}" if case["rows"] else "")


def tensor_names(ctx: Ctx, l: int) -> tuple[str, ...]:
    return (("ple_out",) if l == ctx.S.PLE_LAYER else ()) + TENSORS


def expected_ids(ctx: Ctx, cases: list[dict]) -> list[str]:
    out = []
    for case in cases:
        _g, _i, ids = ctx.golden(case["input"], case["layer"])
        cid = case_id(case)
        for u in plan_units(ctx, case, ctx.nrows(case["layer"], ids)):
            out += [f"{cid}.inj.{u['tag']}.{t}" for t in tensor_names(ctx, case["layer"])]
            out.append(f"{cid}.default.{u['tag']}.router")
            if u["sparse"]:
                out.append(f"{cid}.default.{u['tag']}.indexer")
    return out


# ---------------------------------------------------------------------------------------------------------------- execution
def layer_input(ctx: Ctx, l: int, golden: dict, p0: int, n: int, T: int):
    """[T, 8192] bf16: golden stream rows [p0, p0+n) (layer 0: golden embed_out x4), padded rows zeros (layer 0: engine embedding of eos x4).
    MTP layer: U17 on the NPU (one row per call) of the golden pair (embed_out[t+1], layer-39 hc_out[t]), padded rows zeros."""
    torch, S, e = ctx.torch, ctx.S, ctx.e
    h = torch.zeros(T, 8192, dtype=torch.bfloat16)
    if l == S.MTP_LAYER:
        h[:n] = e.mtp_input(golden["embed_out"].reshape(-1, 2048)[p0 + 1:p0 + 1 + n], golden["hc39"].reshape(-1, 8192)[p0:p0 + n])
    elif l == 0:
        h[:n] = golden["embed_out"].reshape(-1, 2048)[p0:p0 + n].repeat(1, 4)
        if T > n:
            h[n:] = e.embed.rows(torch.full((T - n,), S.EOS, dtype=torch.long)).repeat(1, 4)
    else:
        h[:n] = golden["prev_hc_out"].reshape(-1, 8192)[p0:p0 + n]
    return h.contiguous()


def make_inject(ctx: Ctx, l: int, golden: dict, p0: int, n: int, T: int) -> dict:
    torch, e = ctx.torch, ctx.e
    ids = e.bv._routing_rows(golden["router_topk_idx"].reshape(-1, TOPK)[p0:p0 + n], T, True).to(torch.int16).contiguous()
    wts = e.bv._routing_rows(golden["router_topk_w"].reshape(-1, TOPK)[p0:p0 + n], T, False).to(torch.bfloat16).contiguous()
    inj: dict = {"router": (ids, wts)}
    if ctx.S.is_attention(l):
        inj["sel"] = golden["indexer_idx"].reshape(golden["indexer_idx"].shape[-2], -1)[p0:p0 + n].to(torch.int32).contiguous()
    return inj


def run_sequence(ctx: Ctx, case: dict, mode: str) -> list[dict]:
    """One execution (after a U22 reset) of a case in a mode. Returns one dict per JUDGED call: unit plan + tensors (host) + phase record + extra."""
    e, rt, torch, eng, S = ctx.e, ctx.rt, ctx.torch, ctx.eng, ctx.S
    l, name = case["layer"], case["input"]
    golden, _info, ids = ctx.golden(name, l)
    n = ctx.nrows(l, ids)
    roff = 1 if l == S.MTP_LAYER else 0
    ids_t = torch.tensor(ids, dtype=torch.long)
    use_inj = mode == "inj"

    def call(p0, nn, T, shape, prefill, tag, judged, sparse=False):
        ids_pad = torch.cat([ids_t[p0:p0 + nn], torch.full((T - nn,), S.EOS, dtype=torch.long)])
        cap: dict | None = {} if judged else None
        e.inject = make_inject(ctx, l, golden, p0, nn, T) if use_inj else None
        try:
            with rt.phase("p4_call", layer=l, input=name, mode=mode, tag=tag, p0=p0, n=nn, T=T, judged=judged):
                h_in = layer_input(ctx, l, golden, p0, nn, T)
                hc = eng.fit(rt.to_host(e.layer_forward(l, h_in, eng.Call(shape, T, p0, nn, prefill, ids_pad, roff), cap)), (T, 8192))
        finally:
            e.inject = None
        if cap is not None:
            cap["hc_out"] = hc
        return cap, rt.phases[-1]

    e.start_request()
    out = []
    if case["kind"] == "decode":
        for ch in S.plan_chunks(n - 1):  # state build, not judged
            call(ch.p0, ch.n, ch.P, f"P{ch.P}", True, "state", False)
        units = plan_units(ctx, case, n)
        cap, ph = call(n - 1, 1, 1, "decode", False, "dec", True)
        out.append({**units[0], "cap": cap, "phase": ph})
    else:
        for u in plan_units(ctx, case, n):
            cap, ph = call(u["p0"], u["n"], u["T"], u["shape"], True, u["tag"], True)
            out.append({**u, "cap": cap, "phase": ph})
    return out


def pack(ctx: Ctx, case: dict, mode: str, units: list[dict]) -> tuple[dict, dict]:
    """(tensors for the .pt file, extra python values). Prefill names are prefixed `<tag>.`, decode names are plain."""
    torch = ctx.torch
    tensors: dict = {}
    extra: dict = {}
    for u in units:
        pre = "" if case["kind"] == "decode" else f"{u['tag']}."
        cap = u["cap"]
        for t in tensor_names(ctx, case["layer"]):
            tensors[pre + t] = cap[t].contiguous()
        if mode == "default":
            tensors[pre + "router_topk_idx"] = cap["router_ids"].reshape(u["T"], -1).contiguous()
            tensors[pre + "router_topk_w"] = cap["router_w"].reshape(u["T"], -1).contiguous()
            if "indexer_groups" in cap:
                tensors[pre + "indexer_groups"] = cap["indexer_groups"].reshape(u["T"], -1).contiguous()
        if "dense_equals_causal" in cap:
            extra[f"{u['tag']}.dense_equals_causal"] = bool(cap["dense_equals_causal"])
    return tensors, extra


def bytes_equal(torch, a: dict, b: dict) -> bool:
    def raw(t):
        return t.contiguous().reshape(-1).view(torch.uint8)

    return set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and bool((raw(a[k]) == raw(b[k])).all()) for k in a)


def tmeta(d: dict) -> dict:
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in d.items()}


def gold_rows(golden: dict, key: str, p0: int, n: int):
    g = golden[key]
    return g.reshape(-1, g.shape[-1])[p0:p0 + n]


def run_case_mode(ctx: Ctx, case: dict, mode: str, summary: dict) -> None:
    a, rt, torch, tol, meta, J = ctx.a, ctx.rt, ctx.torch, ctx.tol, ctx.meta, ctx.J
    l, name = case["layer"], case["input"]
    cid = case_id(case)
    lt = ctx.layer_type(l)
    golden, _info, ids = ctx.golden(name, l)
    n = ctx.nrows(l, ids)
    fail0 = len(rt.new_failure_entries()) + rt.exceptions
    runs: list[list[dict]] = []
    for _rep in range(a.runs):
        runs.append(run_sequence(ctx, case, mode))
    compile_fail = len(rt.new_failure_entries()) + rt.exceptions - fail0
    packed = [pack(ctx, case, mode, r) for r in runs]
    cold, hot = packed[0][0], packed[-1][0]
    same = bytes_equal(torch, cold, hot) if len(packed) > 1 else False
    rel = f"cases/{cid}"
    os.makedirs(os.path.join(a.out_dir, rel), exist_ok=True)
    cold_f, hot_f = f"{rel}/{mode}_cold.pt", f"{rel}/{mode}_hot.pt"
    torch.save(cold, os.path.join(a.out_dir, cold_f))
    torch.save(hot, os.path.join(a.out_dir, hot_f))
    mode_sum = {"mode": mode, "cold_hot_bit_identical": same, "compile_fail": compile_fail, "rss_hwm_gib": rt.rss_gib(), "files": [cold_f, hot_f], "extra": packed[0][1], "units": []}
    summary["modes"][mode] = mode_sum
    common = {"cold_file": cold_f, "hot_file": hot_f, "tensors": tmeta(cold), "compile_fail": compile_fail, "input_source": "golden"}
    for u in runs[0]:
        pre = "" if case["kind"] == "decode" else f"{u['tag']}."
        ph = u["phase"]
        dkey = f"{lt}.{'decode' if case['kind'] == 'decode' else 'prefill'}.{mode}"
        measured = int(ph["explicit_collectives_static"])
        design = DESIGN_COLLECTIVES[dkey]
        collective = {"measured": measured, "design_key": dkey, "counter_source": ctx.counter_source}
        p0, nn = u["p0"], u["n"]
        gold_sel = {**ctx.gold_base(case), "rows": [p0, p0 + nn]}
        npu_rows = {} if case["kind"] == "decode" else {"npu_rows": [0, nn]}
        usum = {"tag": u["tag"], "p0": p0, "n": nn, "T": u["T"], "collective_measured": measured, "collective_design": design, "collective_match": measured == design,
                "calls": ph["calls"], "seconds": ph["seconds"], "conforms": ph["conforms"], "metrics": {}}
        mode_sum["units"].append(usum)
        if mode == "inj":
            thr = tol["p4_layer"][lt]
            for t in tensor_names(ctx, l):
                npu = u["cap"][t][:nn]
                gold = gold_rows(golden, t, p0, nn)
                m = ctx.ru.tensor_metrics(npu, gold)
                m.update(rel_l2_threshold=thr[f"{t}.rel_l2"], rel_max_threshold=thr["rel_max_loose"][t])
                m["pass"] = bool(m["rel_l2"] <= m["rel_l2_threshold"] and m["rel_max"] <= m["rel_max_threshold"])
                usum["metrics"][t] = m
                rec = {"id": f"{cid}.inj.{u['tag']}.{t}", "type": "numeric", **common, **npu_rows, "key": pre + t, "gold": {**gold_sel, "key": t, "reshape_to_npu": True},
                       "tol": {"table": "p4_layer", "layer_type": lt, "tensor": t}, "injected_routing": True, "injected_sparse_indices": True, "collective": collective}
                meta.doc["records"].append(rec)
        else:
            cap = u["cap"]
            ri = cap["router_ids"].reshape(u["T"], -1)[:nn]
            jr = J.judge_router(gold_rows(golden, "router_logits", p0, nn), gold_rows(golden, "router_topk_idx", p0, nn), ri)
            usum["router"] = {"pass": jr["pass"], **jr["record"]}
            rec = {"id": f"{cid}.default.{u['tag']}.router", "type": "router", **common, **npu_rows, "key": pre + "router_topk_idx", "gold": dict(gold_sel), "injected_routing": False,
                   "injected_sparse_indices": False, "collective": collective}
            meta.doc["records"].append(rec)
            if u["sparse"]:
                gs = golden["indexer_scores"]
                gsr = gs.reshape(-1, gs.shape[-1])[p0:p0 + nn]
                ji = J.judge_indexer(gsr, cap["indexer_groups"].reshape(u["T"], -1)[:nn], 4, 512, float(ctx.tol["p3_op"]["indexer"]["delta_layer"]), p0)
                usum["indexer"] = {"pass": ji["pass"], **ji["record"]}
                rec = {"id": f"{cid}.default.{u['tag']}.indexer", "type": "indexer", **common, **npu_rows, "key": pre + "indexer_groups", "gold": {**gold_sel, "query_offset": p0},
                       "injected_routing": False, "injected_sparse_indices": False, "collective": collective}
                meta.doc["records"].append(rec)
    meta.flush()


def run_p4(a, rt, e, tol, meta, eng, load_ids) -> int:
    ru = rt.ru
    cases = parse_cases(a.p4_cases or "")
    if not cases:
        raise P4Error("--p4-cases is required for mode p4_layer")
    for c in cases:
        if c["layer"] not in e.layers:
            raise P4Error(f"case layer {c['layer']} not in --layers {e.layers}")
    judge_path = os.path.join(a.code_root, "judge", "judge.py")
    J = ru.import_from_path("t103_judge", judge_path)
    ctx = Ctx(a, rt, e, tol, meta, J, eng, load_ids)
    meta.doc["gate"] = "p4"
    meta.doc["run"]["p4"] = {"cases": ctx.cases_summary, "collective_design": DESIGN_COLLECTIVES, "counter_source": ctx.counter_source, "judge_sha256": ru.sha256_file(judge_path)}
    with open(os.path.join(a.out_dir, "collective_design.json"), "w", encoding="utf-8") as f:
        json.dump(DESIGN_COLLECTIVES, f, indent=1)
    exp = expected_ids(ctx, cases)
    with open(os.path.join(a.out_dir, "expected_records.json"), "w", encoding="utf-8") as f:
        json.dump(exp, f, indent=1)
    rc = 0
    for case in cases:
        summary: dict[str, Any] = {"case": case_id(case), **case, "layer_type": ctx.layer_type(case["layer"]), "modes": {}}
        ctx.cases_summary.append(summary)
        for mode in ("inj", "default"):
            try:
                run_case_mode(ctx, case, mode, summary)
            except Exception as ex:  # noqa: BLE001 - a failing case must not hide the others; the missing records fail the judge's expect-records check
                rc = 1
                summary["modes"].setdefault(mode, {})["error"] = f"{type(ex).__name__}: {str(ex)[:1500]}"
                summary["modes"][mode]["traceback"] = traceback.format_exc()[-4000:]
                print(f"[p4] {case_id(case)} {mode} FAILED: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
            meta.doc["short_run"] = {"rss_peak_gib": rt.rss_gib(), "compile_fail": len(rt.new_failure_entries()) + rt.exceptions, "steps": 0}
            meta.flush()
            print(json.dumps({"case": case_id(case), "mode": mode, **{k: v for k, v in summary["modes"].get(mode, {}).items() if k in ("cold_hot_bit_identical", "compile_fail", "rss_hwm_gib", "error")}}, default=str), flush=True)
    return rc
