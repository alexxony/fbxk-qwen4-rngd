# Run (server, submitted by the conductor; job commands in handoff/serving/task107/run_golden_long.sh and run_cpu_tf_long.sh):
#   prompt reference : bash /root/ksh/handoff/serving/task107/run_golden_long.sh [--resume]
#   NPU greedy check : bash /root/ksh/handoff/serving/task107/run_cpu_tf_long.sh <run dir>
#   wiring self-test : bash /root/ksh/handoff/serving/task107/run_golden_long.sh --selftest   (tiny random model, no snapshot, < 1 min)
"""TASK-107 long-context CPU reference of Qwen4-35B-A3B-FP8 (DEC-089 section 7, inputs from make_inputs_long.py, up to 32,767 tokens).

Why not p2_2_golden.py / cpu_tf.py: both run every layer one shot with cache=None. The eager sparse attention then materializes
[1, 16, T, T] scores and probabilities (P2-1: +3.2 GiB VmHWM for the indexed layer at T=4608, out/p2_1_calibrate.json c_layer3_T4608),
about 50x that at T=32,640. Here every decoder layer runs the prompt in query chunks (default 1024) through a fresh HF DynamicCache
for that layer: the HF chunked-prefill path (Qwen4MoeTextModel.forward M:1626-1672 with a cache), layer-major so one layer is in memory.
Per chunk at offset p the calls are exactly the ones the HF model makes with a cache holding p tokens:
  position_ids = arange(P) + p, [4,B,P] -> drop the text row (M:1629-1639)     rotary(x, position_ids)      (M:1661)
  create_compression_mask(config, x, None, cache, layer_idx=idx)  (M:1650; the layer's own cache holds p tokens like layer 3's in M)
  create_recurrent_attention_mask(...) -> None without padding    (M:1651)     layer(x, pe, mask, None, cache, ple_input_ids=ids chunk)
Nothing is computed by this script: every number comes from HF modules through stream_driver.py. --selftest checks on a tiny random
model (p2_0_driver_check.small_config) that this layer-major chunked run is bit-identical to the HF model's own chunked forward with one
DynamicCache, and records its distance to the one-shot forward.

Modes
  prompt (default): reference over the prompt rows of the selected inputs (default: manifest golden_names). Per input
    <golden-dir>/<name>/final.pt = {lse [T], top_val [T,64] f32, top_idx [T,64] int32, nll [T-1], top1_hit [T-1]}: the golden_v1
    final.pt record (p2_2_golden.logits_stats, position t scores token t+1), so engine/run_model.golden_compare and cpu_tf.crosscheck read it.
    golden_manifest.json: final[name] = {file, sha256, bytes, nll stats}. NLL validity rule = inputs manifest nll_rule over golden_names.
    Control (record only): the TASK-103 input L0 (4608) runs through the same chunked path and is compared with golden_v1 L0 final.pt
    (one-shot) row by row (argmax agreement, |delta| of lse / top-1 value / nll).
    Resume: the layer-boundary streams are checkpointed every --ckpt-every layers (<golden-dir>/_ckpt, sha256 recorded); --resume restarts after them.
  tf (--run-dir): CPU teacher forcing over prompt + NPU greedy tokens of a run_model.py --mode greedy run directory, same records,
    order rule, output files and npu_meta.json fields as cpu_tf.py (its helpers are imported), chunked like above. No resume.
  selftest (--selftest): see above.
Exit codes: 0 pass, 1 failure (non-finite, step error, NLL verdict, selftest mismatch), 2 input / setup error, 3 disk, 4 golden dir state.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_driver as sd  # noqa: E402
from p2_1_calibrate import Report, mem, release, reset_hwm  # noqa: E402
from p2_2_golden import GIB, SNAPSHOT_DEFAULT, TOPK, atomic_json, ids_sha, logits_stats, sha256_file  # noqa: E402

import transformers  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask  # noqa: E402

INPUTS_DIR_DEFAULT = "/root/ksh/handoff/serving/task107/inputs"
GOLDEN_DIR_DEFAULT = "/root/.cache/huggingface/ksh/t107/golden_long"
OUT_DEFAULT = "/root/ksh/handoff/serving/task107/out/golden_long.json"
CONTROL_INPUTS_DEFAULT = "/root/ksh/handoff/serving/task103/inputs"
CONTROL_GOLDEN_DEFAULT = "/root/.cache/huggingface/ksh/t103/golden_v1"
GOLDEN_MANIFEST = "golden_manifest.json"
CHUNK_DEFAULT = 1024
NLL_BUCKET = 4096
CTL_PREFIX = "ctl_"


# ----------------------------------------------------------------------------------------------
# chunked layer-major forward
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def layer_chunked(layer, idx: int, c, rotary, h: torch.Tensor, ids: torch.Tensor, chunk: int, ngram=None) -> torch.Tensor:
    """One decoder layer over the whole stream in query chunks through a fresh DynamicCache (module docstring)."""
    B, T = h.shape[:2]
    cache = DynamicCache(config=c)
    indexed = c.layer_types[idx] != "linear_attention"
    outs = []
    for p in range(0, T, chunk):
        P = min(chunk, T - p)
        x = h[:, p : p + P]
        position_ids = (torch.arange(P, device=x.device) + p).view(1, 1, -1).expand(4, B, -1)[1:]
        pe = rotary(x, position_ids)
        mask_kwargs = {"config": c, "inputs_embeds": x, "attention_mask": None, "cache": cache}
        amask = create_compression_mask(**mask_kwargs, layer_idx=idx) if indexed else None
        if create_recurrent_attention_mask(**mask_kwargs) is not None:
            raise AssertionError("create_recurrent_attention_mask returned a mask without an attention_mask")
        outs.append(layer(x, position_embeddings=pe, attention_mask=amask, conv_mask=None, cache=cache, ple_input_ids=ids[:, p : p + P]))
        if ngram is not None:
            ngram.close()  # unmaps the n-gram shards: the touched pages would otherwise stay in VmRSS (job --rss-cap counts VmRSS)
    return torch.cat(outs, dim=1)


def chunk_pairs(T: int, chunk: int) -> int:
    """Query x key pairs of the eager attention over all chunks (cost basis of the estimate)."""
    return sum(min(chunk, T - p) * (p + min(chunk, T - p)) for p in range(0, T, chunk))


# ----------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------
def load_long_inputs(inputs_dir: str) -> tuple[dict, str, dict[str, dict]]:
    """inputs_manifest.json of make_inputs_long.py; every file and id sequence is checked against it. Raises ValueError on a mismatch."""
    mpath = os.path.join(inputs_dir, "inputs_manifest.json")
    msha = sha256_file(mpath)
    man = json.load(open(mpath))
    items: dict[str, dict] = {}
    for st, entry in man["sets"].items():
        fpath = os.path.join(inputs_dir, os.path.basename(entry["file"]))
        if sha256_file(fpath) != entry["sha256"]:
            raise ValueError(f"set {st}: file sha256 differs from the manifest ({fpath})")
        doc = json.load(open(fpath))
        by_name = {s["name"]: s for s in doc["sequences"]}
        if [e["name"] for e in entry["inputs"]] != [s["name"] for s in doc["sequences"]]:
            raise ValueError(f"set {st}: sequence names differ from the manifest")
        for e in entry["inputs"]:
            s = by_name[e["name"]]
            if len(s["ids"]) != e["length"] or ids_sha(s["ids"]) != e["ids_sha256"] or s["ids_sha256"] != e["ids_sha256"]:
                raise ValueError(f"input {e['name']}: ids differ from the manifest")
            items[e["name"]] = {"name": e["name"], "set": st, "ids": s["ids"], "ids_sha256": e["ids_sha256"]}
    if sum(len(i["ids"]) for i in items.values()) != man["total_tokens"]:
        raise ValueError("total tokens differ from the manifest")
    return man, msha, items


def load_control(inputs_dir: str, golden_dir: str, name: str) -> dict:
    from p2_2_golden import load_inputs

    _, csha, items = load_inputs(inputs_dir)
    it = next((i for i in items if i["name"] == name), None)
    if it is None:
        raise ValueError(f"control input {name} not in {inputs_dir}")
    gm = json.load(open(os.path.join(golden_dir, GOLDEN_MANIFEST)))
    rec = gm["final"][name]
    path = os.path.join(golden_dir, rec["file"])
    if sha256_file(path) != rec["sha256"]:
        raise ValueError(f"control golden file sha256 differs from its manifest: {path}")
    return {"name": CTL_PREFIX + name, "set": "control", "ids": it["ids"], "ids_sha256": it["ids_sha256"], "control_of": name,
            "golden_file": path, "golden_sha256": rec["sha256"], "inputs_manifest_sha256": csha}


def control_compare(final: dict, golden_file: str) -> dict:
    g = torch.load(golden_file, weights_only=True)
    a_top, g_top = final["top_idx"][:, 0].long(), g["top_idx"][:, 0].long()
    mism = a_top != g_top
    gmargin = g["top_val"][:, 0] - g["top_val"][:, 1]
    return {
        "rows": int(a_top.numel()), "argmax_agree": int((~mism).sum()), "argmax_agree_rate": float((~mism).double().mean()),
        "argmax_mismatch_rows": [int(i) for i in mism.nonzero().flatten()[:50]],
        "golden_margin_at_mismatch_max": float(gmargin[mism].max()) if bool(mism.any()) else None,
        "lse_abs_diff_max": float((final["lse"] - g["lse"]).abs().max()), "top1_value_abs_diff_max": float((final["top_val"][:, 0] - g["top_val"][:, 0]).abs().max()),
        "nll_abs_diff_mean": float((final["nll"].double() - g["nll"].double()).abs().mean()), "nll_mean_chunked": float(final["nll"].double().mean()),
        "nll_mean_golden_v1": float(g["nll"].double().mean()),
    }


# ----------------------------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------------------------
def write_pt(root: str, rel: str, tensors: dict) -> dict:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    torch.save({k: t.contiguous() for k, t in tensors.items()}, tmp)
    os.replace(tmp, path)
    return {"file": rel, "sha256": sha256_file(path), "bytes": os.path.getsize(path)}


def verify_rec(root: str, rec: dict | None) -> bool:
    if not rec:
        return False
    path = os.path.join(root, rec["file"])
    return os.path.isfile(path) and os.path.getsize(path) == rec["bytes"] and sha256_file(path) == rec["sha256"]


def estimate_disk(cfg, lengths: list[int]) -> dict:
    final = sum(T * (4 + TOPK * 4 + TOPK * 4) + (T - 1) * 5 for T in lengths)
    ckpt = 2 * sum(T * cfg.hc_count * cfg.hidden_size * 2 for T in lengths)  # streams + one .part during the rewrite (upper bound)
    total = int((final + ckpt) * 1.01)
    return {"final_bytes": final, "ckpt_bytes_upper": ckpt, "total_bytes": total, "total_gb": round(total / 1e9, 2)}


def nll_buckets(nll: torch.Tensor) -> list[dict]:
    out = []
    for s in range(0, nll.numel(), NLL_BUCKET):
        b = nll[s : s + NLL_BUCKET].double()
        out.append({"from": s, "to": s + b.numel(), "nll_mean": float(b.mean())})
    return out


# ----------------------------------------------------------------------------------------------
# selftest
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def selftest(rep: Report, threads: int) -> int:
    from p2_0_driver_check import build_hf, small_config

    torch.set_num_threads(threads)
    cfg = small_config()
    hf, _ = build_hf(cfg, seed=1234)
    T, chunk = 203, 64  # > indexer_budget 16 (sparse selection active); 203 = 3 x 64 + 11: a partial last chunk and a partial compression group
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, cfg.vocab_size - 1, (1, T), generator=g)
    one_shot = hf.model(input_ids=ids, use_cache=False).last_hidden_state
    cache = DynamicCache(config=hf.config)
    hf_chunks = [hf.model(input_ids=ids[:, p : p + chunk], cache=cache, use_cache=True).last_hidden_state for p in range(0, T, chunk)]
    hf_chunked = torch.cat(hf_chunks, dim=1)

    def ours(ch: int) -> tuple[torch.Tensor, int]:
        drv = sd.Qwen4StreamDriver(cfg, sd.ModuleWeightSource(hf))
        embed, mixer, _ = drv._top()
        h = embed(ids).repeat(1, 1, drv.config.hc_count)
        for idx in range(drv.config.num_hidden_layers):
            layer = drv._build_layer(idx)
            h = layer_chunked(layer, idx, drv.config, drv.rotary, h, ids, ch)
            drv.layers_run += 1
        return mixer(h), drv.layers_run

    mine, layers_run = ours(chunk)
    mine_single, _ = ours(T)
    res = {
        "T": T, "chunk": chunk, "layer_types": list(cfg.layer_types), "indexer_budget": cfg.indexer_budget, "layers_run": layers_run,
        "layer_major_chunked_equal_hf_chunked": bool(torch.equal(mine, hf_chunked)),
        "layer_major_chunked_vs_hf_chunked_max_abs": float((mine.float() - hf_chunked.float()).abs().max()),
        "single_chunk_with_cache_equal_one_shot": bool(torch.equal(mine_single, one_shot)),
        "single_chunk_vs_one_shot_max_abs": float((mine_single.float() - one_shot.float()).abs().max()),
        "chunked_vs_one_shot_max_abs_record_only": float((hf_chunked.float() - one_shot.float()).abs().max()),
        "one_shot_abs_max": float(one_shot.float().abs().max()),
    }
    ok = res["layer_major_chunked_equal_hf_chunked"] and layers_run == cfg.num_hidden_layers
    rep.step("selftest", ok=ok, **res)
    rep.doc["pass"] = {"selftest": ok}
    rep.flush()
    print(f"[long_golden] selftest {'PASS' if ok else 'FAIL'} {json.dumps(res)}", flush=True)
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# shared layer loop
# ----------------------------------------------------------------------------------------------
def run_layers(step, drv, src, ctx: list[dict], start: int, chunk: int, on_layer_done=None) -> None:
    """Layer-major pass from layer `start`; step(name, **fields) records every layer (Report.step or cpu_tf.log)."""
    c = drv.config
    for idx in range(start, c.num_hidden_layers):
        hwm_ok = reset_hwm()
        t0 = time.perf_counter()
        layer = drv._build_layer(idx)
        load_s = time.perf_counter() - t0
        ngram = src.ngram_embedding(idx)
        fwd = {}
        for x in ctx:
            t1 = time.perf_counter()
            x["h"] = layer_chunked(layer, idx, c, drv.rotary, x["h"], x["ids"], chunk, ngram)
            if not bool(torch.isfinite(x["h"]).all()):
                raise RuntimeError(f"layer {idx} {x['name']}: non-finite stream")
            fwd[x["name"]] = round(time.perf_counter() - t1, 3)
        drv.layers_run += 1
        del layer
        release()
        step(f"layer{idx}", ok=True, layer_type=c.layer_types[idx], load_s=round(load_s, 3), fwd_s=fwd, layers_run=drv.layers_run,
             ngram_rows_read=getattr(ngram, "rows_read", None), hwm_reset_ok=hwm_ok, **mem())
        if on_layer_done is not None:
            on_layer_done(idx)


def make_driver(snapshot: str):
    cfg = sd.load_text_config(snapshot)
    src = sd.SafetensorsWeightSource(snapshot, cfg)
    drv = sd.Qwen4StreamDriver(cfg, src)
    return cfg, src, drv


# ----------------------------------------------------------------------------------------------
# prompt mode
# ----------------------------------------------------------------------------------------------
def prompt_mode(a, rep: Report) -> int:
    failures: list[str] = []
    try:
        in_man, in_sha, all_items = load_long_inputs(a.inputs_dir)
        names = a.names.split(",") if a.names else list(in_man["golden_names"])
        missing = [n for n in names if n not in all_items]
        if missing:
            raise ValueError(f"inputs not in the manifest: {missing}")
        items = [all_items[n] for n in names]
        controls = [load_control(a.control_inputs_dir, a.control_golden_dir, n) for n in (a.control.split(",") if a.control != "none" else [])]
    except (OSError, ValueError, KeyError) as e:
        rep.step("inputs_check", ok=False, error=repr(e)[:1500])
        print(f"[long_golden] ABORT: inputs: {e!r}", flush=True)
        return 2
    rule = in_man["nll_rule"]
    rep.step("inputs_check", ok=True, inputs_manifest_sha256=in_sha, names=names,
             inputs=[{"name": i["name"], "length": len(i["ids"]), "ids_sha256": i["ids_sha256"]} for i in items],
             controls=[{k: v for k, v in x.items() if k != "ids"} for x in controls], chunk=a.chunk,
             attention_pairs={i["name"]: chunk_pairs(len(i["ids"]), a.chunk) for i in items + controls})
    print(f"[long_golden] inputs_manifest sha256={in_sha} names={names} controls={[x['name'] for x in controls]}", flush=True)

    cfg = sd.load_text_config(a.snapshot)
    root = a.golden_dir
    est = estimate_disk(cfg, [len(i["ids"]) for i in items + controls])
    probe = root
    while not os.path.exists(probe):
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    disk_ok = est["total_gb"] <= a.max_disk_gb and free > est["total_bytes"] + 5 * GIB
    rep.step("disk_estimate", ok=disk_ok, **est, free_bytes=free, limit_gb=a.max_disk_gb)
    print(f"[long_golden] disk estimate {est['total_gb']} GB, free {free / 1e9:.0f} GB, limit {a.max_disk_gb} GB", flush=True)
    if not disk_ok:
        print("[long_golden] ABORT: disk estimate above the limit or not enough free space", flush=True)
        return 3

    gm_path = os.path.join(root, GOLDEN_MANIFEST)
    ck_dir = os.path.join(root, "_ckpt")
    ck_path = os.path.join(ck_dir, "ckpt.json")
    if os.path.exists(gm_path) and not a.resume:
        rep.step("golden_dir", ok=False, error=f"{gm_path} exists; use --resume or another --golden-dir (no overwrite)")
        return 4
    os.makedirs(root, exist_ok=True)
    all_names = [i["name"] for i in items] + [x["name"] for x in controls]
    if os.path.exists(gm_path):
        gm = json.load(open(gm_path))
        if gm.get("inputs_manifest_sha256") != in_sha or gm.get("chunk") != a.chunk or gm.get("names") != all_names:
            rep.step("golden_dir", ok=False, error="golden manifest was made for other inputs / chunk / names")
            return 4
    else:
        gm = {
            "task": "TASK-107", "stage": "golden_long", "version": "golden_long_v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "inputs_manifest_sha256": in_sha, "names": all_names, "chunk": a.chunk, "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": "bfloat16", "attn_implementation": "eager", "experts_implementation": "eager",
            "path": "HF chunked prefill through a fresh DynamicCache per layer, layer-major (golden/long_golden.py docstring)",
            "logit_rule": {"logits": "lm_head output (bf16) cast to f32", "stored": f"top-{TOPK} values/ids + logsumexp + nll + top1_hit per row",
                           "teacher_forcing": "position t scores token t+1"},
            "disk_estimate": est, "inputs": {i["name"]: {"set": i["set"], "length": len(i["ids"]), "ids_sha256": i["ids_sha256"]} for i in items},
            "final": {}, "control": {}, "verdict": None,
        }
    gm_flush = lambda: atomic_json(gm_path, gm)  # noqa: E731
    gm_flush()

    cfg, src, drv = make_driver(a.snapshot)
    c = drv.config
    L = c.num_hidden_layers
    embed, mixer, lm_head = drv._top()
    rep.step("setup", ok=True, num_hidden_layers=L, hwm_reset_ok=reset_hwm(), **mem())

    ctx = [{"name": x["name"], "set": x["set"], "ids": torch.tensor([x["ids"]], dtype=torch.long), "src": x} for x in items + controls]
    done_upto = -1
    if a.resume and os.path.exists(ck_path):
        ck = json.load(open(ck_path))
        if ck.get("inputs_manifest_sha256") == in_sha and ck.get("chunk") == a.chunk and ck.get("names") == all_names \
                and all(verify_rec(ck_dir, ck["files"].get(x["name"])) for x in ctx):
            done_upto = int(ck["layer_done"])
    with torch.no_grad():
        for x in ctx:
            if done_upto >= 0:
                x["h"] = torch.load(os.path.join(ck_dir, f"h_{x['name']}.pt"), weights_only=True)["h"]
            else:
                x["h"] = embed(x["ids"]).repeat(1, 1, c.hc_count)  # M:1620, M:1662
    if done_upto < L - 1:
        gm["final"], gm["control"] = {}, {}
    rep.step("resume_point", ok=True, last_done_layer=done_upto, resume=a.resume, **mem())

    def checkpoint(idx: int) -> None:
        if (idx + 1) % a.ckpt_every and idx != L - 1:
            return
        t0 = time.perf_counter()
        files = {x["name"]: write_pt(ck_dir, f"h_{x['name']}.pt", {"h": x["h"]}) for x in ctx}
        atomic_json(ck_path, {"layer_done": idx, "inputs_manifest_sha256": in_sha, "chunk": a.chunk, "names": all_names, "files": files})
        rep.step(f"ckpt{idx}", ok=True, seconds=round(time.perf_counter() - t0, 2), bytes=sum(f["bytes"] for f in files.values()))

    try:
        run_layers(rep.step, drv, src, ctx, done_upto + 1, a.chunk, checkpoint)
    except Exception as e:  # noqa: BLE001
        rep.step("layers", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
        rep.doc["pass"] = {"complete": False, "failures": ["layers"]}
        rep.flush()
        print(f"[long_golden] ABORT in the layer loop: {e!r}", flush=True)
        return 1

    nonfinite: list[str] = []
    for x in ctx:
        nm = x["name"]
        is_ctl = x["set"] == "control"
        if not is_ctl and verify_rec(root, gm["final"].get(nm)):
            continue
        try:
            with torch.no_grad():
                mixed = mixer(x["h"])  # M:1675
                tens, sc = logits_stats(lm_head, mixed, x["ids"], shift=1, keep_full=False)
            bad = [k for k, t in tens.items() if t.is_floating_point() and not bool(torch.isfinite(t).all())]
            nonfinite += [f"{nm}:{k}" for k in bad]
            if is_ctl:
                rec = write_pt(root, f"_control/{x['src']['control_of']}_final.pt", tens)
                gm["control"][x["src"]["control_of"]] = {**rec, **sc, "golden_v1_file": x["src"]["golden_file"], "golden_v1_sha256": x["src"]["golden_sha256"],
                                                         "vs_golden_v1": control_compare(tens, x["src"]["golden_file"])}
                rep.step(f"control_{nm}", ok=not bad, **gm["control"][x["src"]["control_of"]]["vs_golden_v1"], **mem())
            else:
                rec = write_pt(root, f"{nm}/final.pt", tens)
                gm["final"][nm] = {**rec, **sc, "nll_by_position": nll_buckets(tens["nll"])}
                rep.step(f"final_{nm}", ok=not bad, bytes=rec["bytes"], nonfinite=bad, **sc, **mem())
            gm_flush()
            del mixed, tens
            release()
        except Exception as e:  # noqa: BLE001
            rep.step(f"final_{nm}", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
            failures.append(f"final_{nm}")

    judged = [i["name"] for i in items]
    if all(n in gm["final"] for n in judged):
        n_tok = sum(gm["final"][n]["n_target"] for n in judged)
        nll = sum(gm["final"][n]["nll_sum"] for n in judged) / n_tok
        top1 = sum(gm["final"][n]["top1_hits"] for n in judged) / n_tok
        verdict = {"judged": True, "inputs": judged, "n_target_tokens": n_tok, "mean_nll": nll, "top1_rate": top1,
                   "mean_nll_max": rule["mean_nll_max_nats_per_token"], "top1_min": rule["top1_min"],
                   "pass": bool(nll <= rule["mean_nll_max_nats_per_token"] and top1 >= rule["top1_min"]),
                   "per_input": {n: {"nll_mean": gm["final"][n]["nll_mean"], "top1_rate": gm["final"][n]["top1_rate"]} for n in judged}}
    else:
        verdict = {"judged": False, "reason": "final records missing"}
    gm["verdict"] = {"main": verdict, "rule": rule}
    gm_flush()
    rep.step("nll_verdict", ok=bool(verdict.get("pass")), **verdict)

    complete = len(gm["final"]) == len(items) and len(gm["control"]) == len(controls)
    rep.doc["pass"] = {
        "complete": complete, "layers_run_this_process": drv.layers_run, "failures": failures, "nonfinite": nonfinite,
        "nll_verdict_pass": bool(verdict.get("pass")), "control": {k: v["vs_golden_v1"] for k, v in gm["control"].items()},
        "golden_manifest": gm_path, "golden_manifest_sha256": sha256_file(gm_path), "inputs_manifest_sha256": in_sha,
        "disk_final_bytes": sum(r["bytes"] for r in gm["final"].values()), "peak": mem(),
    }
    rep.flush()
    src.close()
    print(f"[long_golden] golden_manifest sha256={rep.doc['pass']['golden_manifest_sha256']} complete={complete} verdict_pass={verdict.get('pass')}", flush=True)
    return 0 if (complete and not nonfinite and not failures and verdict.get("pass")) else 1


# ----------------------------------------------------------------------------------------------
# tf mode (cpu_tf.py records and files, chunked forward)
# ----------------------------------------------------------------------------------------------
def tf_mode(a) -> int:
    import cpu_tf as ct

    run_dir = os.path.abspath(a.run_dir)
    meta_path = os.path.join(run_dir, "npu_meta.json")
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        recs = ct.select_records(meta, set(a.records.split(",")) if a.records else None)
        _, in_sha, items = load_long_inputs(a.inputs_dir)
        ctxs = ct.prepare(run_dir, recs, {n: i["ids"] for n, i in items.items()})
    except (OSError, ValueError, KeyError, ct.SetupError) as e:
        print(f"SETUP ERROR: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 2
    started = ct.utc()
    t_start = datetime.strptime(started, ct.UTC_FMT).replace(tzinfo=timezone.utc)
    for c0 in ctxs:
        rec_utc = datetime.strptime(c0["rec"]["npu_tokens_recorded_utc"], ct.UTC_FMT).replace(tzinfo=timezone.utc)
        if not rec_utc < t_start:
            print(f"SETUP ERROR: {c0['rec']['id']}: npu_tokens_recorded_utc is not before CPU start {started}", file=sys.stderr, flush=True)
            return 2
    ct.log(run_dir, step="start", cpu_tf_started_utc=started, records=[x["rec"]["id"] for x in ctxs], fed_tokens=[int(x["fed"].shape[1]) for x in ctxs],
           inputs_manifest_sha256=in_sha, threads=a.threads, chunk=a.chunk, script="golden/long_golden.py", torch=torch.__version__, **mem())
    try:
        cfg, src, drv = make_driver(a.snapshot)
        c = drv.config
        embed, mixer, lm_head = drv._top()
        ctx = []
        with torch.no_grad():
            for x in ctxs:
                ctx.append({"name": x["label"], "ids": x["fed"], "h": embed(x["fed"]).repeat(1, 1, c.hc_count), "tf": x})

        run_layers(lambda name, **kw: ct.log(run_dir, step=name, **kw), drv, src, ctx, 0, a.chunk)
        for x in ctx:
            t = x["tf"]
            with torch.no_grad():
                mixed = mixer(x["h"])
                lg = lm_head(mixed[:, t["plen"] - 1 :]).float()[0]  # rows plen-1 .. plen+N-2 = N rows (cpu_tf.py)
            if lg.shape[0] != t["N"]:
                raise RuntimeError(f"{t['label']}: {lg.shape[0]} logit rows != {t['N']} tokens")
            tv, ti = lg.topk(TOPK, dim=-1)
            out = {"top_val": tv.contiguous(), "top_idx": ti.to(torch.int32).contiguous(), "lse": lg.logsumexp(-1)}
            if not all(bool(torch.isfinite(v.float()).all()) for v in out.values()):
                raise RuntimeError(f"{t['label']}: non-finite logits")
            fn = f"cpu_tf_{t['label']}.pt"
            path = os.path.join(run_dir, fn)
            if os.path.exists(path):
                raise RuntimeError(f"{path} exists, not overwritten")
            torch.save(out, path)
            t.update(file=fn, sha=sha256_file(path))
            t["cross"] = ct.crosscheck(a.golden_dir, t["base"], t["plen"], tv[0], int(ti[0, 0]))
            mism = [j for j in range(t["N"]) if int(ti[j, 0]) != t["tokens"][j]]
            ct.log(run_dir, step=f"result_{t['label']}", file=fn, sha256=t["sha"], npu_vs_cpu_argmax_mismatch_positions=mism,
                   margin_top1_top2=[round(float(tv[j, 0] - tv[j, 1]), 4) for j in mism[:4]], crosscheck_row0=t["cross"], **mem())
            del mixed, lg, tv, ti, out
            release()
    except BaseException as e:  # noqa: BLE001 - recorded, rc 1
        ct.log(run_dir, step="failed", error=f"{type(e).__name__}: {str(e)[:1500]}", traceback=traceback.format_exc()[-3000:])
        return 1

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    by_id = {r["id"]: r for r in meta["records"]}
    for x in ctxs:
        r = by_id[x["rec"]["id"]]
        r.update(cpu_tf_file=x["file"], cpu_tf_sha256=x["sha"], cpu_tf_started_utc=started, cpu_tf_crosscheck=x["cross"],
                 cpu_tf_status=f"done: CPU teacher forcing over prompt {x['plen']} + {x['N'] - 1} NPU tokens, rows = positions {x['plen'] - 1}..{x['plen'] + x['N'] - 2} "
                               f"(golden/long_golden.py, chunk {a.chunk})")
    meta.setdefault("cpu_tf", {}).update({"started_utc": started, "end_utc": ct.utc(), "threads": a.threads, "snapshot": a.snapshot, "inputs_manifest_sha256": in_sha,
                                         "torch": torch.__version__, "layers_run": drv.layers_run, "records": [x["rec"]["id"] for x in ctxs], "chunk": a.chunk,
                                         "script": "golden/long_golden.py", "rss_peak": mem()})
    ct.atomic_json(meta_path, meta)
    ct.log(run_dir, step="done", records=len(ctxs), layers_run=drv.layers_run, **mem())
    return 0


# ----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs-dir", default=INPUTS_DIR_DEFAULT)
    ap.add_argument("--golden-dir", default=GOLDEN_DIR_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT, help="report JSON (prompt mode and selftest)")
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=CHUNK_DEFAULT, help="query rows per cached forward (multiple of 64 keeps GDN chunk boundaries aligned)")
    ap.add_argument("--names", default=None, help="comma separated inputs (default: manifest golden_names)")
    ap.add_argument("--control", default="L0", help="TASK-103 inputs re-run through the chunked path and compared with golden_v1 (record only); 'none' skips")
    ap.add_argument("--control-inputs-dir", default=CONTROL_INPUTS_DEFAULT)
    ap.add_argument("--control-golden-dir", default=CONTROL_GOLDEN_DEFAULT)
    ap.add_argument("--resume", action="store_true", help="continue after the last checkpointed layer")
    ap.add_argument("--ckpt-every", type=int, default=5, help="checkpoint the layer-boundary streams every N layers (and after the last)")
    ap.add_argument("--max-disk-gb", type=float, default=20.0)
    ap.add_argument("--run-dir", default=None, help="tf mode: run_model.py --mode greedy output dir (npu_meta.json)")
    ap.add_argument("--records", default=None, help="tf mode: comma separated record ids (default: every p5_greedy record)")
    ap.add_argument("--selftest", action="store_true", help="tiny random model: layer-major chunked == HF chunked forward (no snapshot)")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.chunk <= 0:
        ap.error("--chunk must be positive")

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if a.run_dir:
        return tf_mode(a)
    out = a.out if not a.selftest else a.out.replace(".json", "_selftest.json")
    prior = json.load(open(out)) if (a.resume and os.path.isfile(out)) else None
    rep = Report(out)
    if prior is not None:
        rep.doc = prior
    rep.doc.update({"task": "TASK-107", "stage": "selftest" if a.selftest else "golden_long"})
    rep.step("env", ok=True, torch=torch.__version__, transformers=transformers.__version__, threads=torch.get_num_threads(), chunk=a.chunk,
             resume=a.resume, golden_dir=a.golden_dir, inputs_dir=a.inputs_dir, script_sha256=sha256_file(os.path.abspath(__file__)), **mem())
    if a.selftest:
        return selftest(rep, a.threads)
    return prompt_mode(a, rep)


if __name__ == "__main__":
    sys.exit(main())
