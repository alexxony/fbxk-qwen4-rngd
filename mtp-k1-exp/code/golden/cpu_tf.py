# Run (server, CPU only, submitted by the conductor / delegated; the user permitted this CPU pass 2026-12-08):
#   /root/ksh/tools/job run -n t103_p5_cpu_tf --npu none --rss-cap 24G --timeout 60m --task TASK-103 -- \
#     bash /root/ksh/handoff/serving/task103/run_p5_cpu_tf.sh /root/ksh/handoff/serving/task103/out/p5_runs/greedy__<UTC>
"""TASK-103 P5 greedy verdict, CPU side (DEC-081 item 3, design 7.3): CPU teacher forcing over prompt + the NPU greedy tokens.

Input: a run_model.py `--mode greedy` run directory (npu_meta.json with p5_greedy records, cold/hot .pt files holding "tokens").
Per record (N = decode_steps + 1 NPU tokens, token 0 comes from the prefill logits, the last token is never fed back):
  fed sequence = prompt (first prompt_len ids of input_name) + tokens[0 : N-1]            (prompt_len + N - 1 ids)
  row j of the result = CPU logits at position prompt_len - 1 + j = the CPU distribution of token j given the NPU prefix (judge.judge_greedy: "row j predicts token j").
Order rule (DEC-081 item 3): the NPU token sha (npu_tokens_sha256, npu_tokens_recorded_utc) was written by the engine before this script runs; this script re-computes the sha of the
cold file tokens, requires it to equal the record, requires hot tokens == cold tokens, and takes cpu_tf_started_utc strictly after npu_tokens_recorded_utc, BEFORE any CPU forward.
Computation: nothing is computed here: every number comes from the HF modules through stream_driver.py (one-shot cache=None forward exactly like golden/p2_2_golden.py, layer-major: every
layer is read from the snapshot once and runs all records before it is released); the mixer runs on the whole stream, lm_head only on the N rows used.
Output per record: <run dir>/cpu_tf_<record input label>.pt = torch.save {"top_val": [N,64] f32, "top_idx": [N,64] int32, "lse": [N] f32}; npu_meta.json (atomic replace) gets
cpu_tf_file, cpu_tf_sha256, cpu_tf_started_utc, cpu_tf_status and cpu_tf_crosscheck on every judged record; progress is appended to <run dir>/cpu_tf_log.jsonl after every layer.
Cross-check (recorded, not a verdict): row 0 only depends on the prompt, so its top-1 / top-1 value are compared with the golden_v1 final.pt row prompt_len-1 of the same input.
Exit codes: 0 done, 1 failure, 2 setup / sha / order error (nothing computed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_driver as sd  # noqa: E402
from p2_1_calibrate import mem, release  # noqa: E402
from p2_2_golden import GOLDEN_DIR_DEFAULT, INPUTS_DIR_DEFAULT, SNAPSHOT_DEFAULT, TOPK, load_inputs, sha256_file  # noqa: E402

UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"


class SetupError(Exception):
    pass


def utc() -> str:
    return time.strftime(UTC_FMT, time.gmtime())


def ids_sha(ids) -> str:
    """8-byte little-endian signed per id (judge.ids_sha / run_model.ids_sha)."""
    return hashlib.sha256(b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


def atomic_json(path: str, doc) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def log(run_dir: str, **kw) -> None:
    line = {"utc": utc(), **kw}
    print("[cpu_tf] " + json.dumps(line, ensure_ascii=False), flush=True)
    with open(os.path.join(run_dir, "cpu_tf_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def load_pt(run_dir: str, rel: str) -> dict:
    root = os.path.realpath(run_dir)
    p = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([root, p]) != root:
        raise SetupError(f"file path escapes the run dir: {rel!r}")
    return torch.load(p, weights_only=True)


def select_records(meta: dict, only: set[str] | None) -> list[dict]:
    recs = [r for r in meta.get("records", []) if r.get("type") == "p5_greedy"]
    if only is not None:
        missing = only - {r["id"] for r in recs}
        if missing:
            raise SetupError(f"records not found: {sorted(missing)}")
        recs = [r for r in recs if r["id"] in only]
    if not recs:
        raise SetupError("no p5_greedy records selected")
    for r in recs:
        if r.get("cpu_tf_file"):
            raise SetupError(f"{r['id']} already has cpu_tf_file {r['cpu_tf_file']!r} (no overwrite)")
    return recs


def prepare(run_dir: str, recs: list[dict], by_name: dict[str, list[int]]) -> list[dict]:
    """Token sha / cold-hot / prompt checks. Returns one context dict per record (no CPU forward yet)."""
    out = []
    for r in recs:
        cold, hot = load_pt(run_dir, r["cold_file"]), load_pt(run_dir, r["hot_file"])
        toks = cold["tokens"].reshape(-1).tolist()
        if hot["tokens"].reshape(-1).tolist() != toks:
            raise SetupError(f"{r['id']}: hot tokens differ from cold tokens")
        sha = ids_sha(toks)
        if sha != r.get("npu_tokens_sha256"):
            raise SetupError(f"{r['id']}: cold tokens sha {sha} != recorded {r.get('npu_tokens_sha256')}")
        plen, base = r["prompt_len"], r["input_name"]
        if base not in by_name:
            raise SetupError(f"{r['id']}: input {base} not in inputs_manifest")
        if not (1 <= plen <= len(by_name[base])) or len(toks) != r["decode_steps"] + 1:
            raise SetupError(f"{r['id']}: prompt_len {plen} / tokens {len(toks)} / decode_steps {r['decode_steps']} inconsistent")
        fed = by_name[base][:plen] + toks[:-1]
        out.append({"rec": r, "label": r["input"], "base": base, "plen": plen, "tokens": toks, "N": len(toks), "fed": torch.tensor([fed], dtype=torch.long)})
    return out


def crosscheck(golden_dir: str, base: str, plen: int, tv0: torch.Tensor, ti0: int) -> dict:
    path = os.path.join(golden_dir, base, "final.pt")
    if not os.path.isfile(path):
        return {"available": False, "file": path}
    g = torch.load(path, weights_only=True, mmap=True)
    gv, gi = g["top_val"][plen - 1], int(g["top_idx"][plen - 1, 0])
    return {"available": True, "file": path, "golden_row": plen - 1, "top1_equal": gi == ti0, "golden_top1_id": gi, "cpu_top1_id": ti0,
            "golden_top1_value": float(gv[0]), "cpu_top1_value": float(tv0[0]), "abs_diff_top1_value": abs(float(gv[0]) - float(tv0[0])),
            "top1_top2_margin_golden": float(gv[0] - gv[1]), "top1_top2_margin_cpu": float(tv0[0] - tv0[1])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", help="run_model.py --mode greedy output dir (npu_meta.json)")
    ap.add_argument("--records", default=None, help="comma separated record ids (default: every p5_greedy record)")
    ap.add_argument("--inputs-dir", default=INPUTS_DIR_DEFAULT)
    ap.add_argument("--golden-dir", default=GOLDEN_DIR_DEFAULT)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)

    run_dir = os.path.abspath(a.run_dir)
    meta_path = os.path.join(run_dir, "npu_meta.json")
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        recs = select_records(meta, set(a.records.split(",")) if a.records else None)
        _, in_sha, items = load_inputs(a.inputs_dir)
        by_name = {it["name"]: it["ids"] for it in items}
        ctxs = prepare(run_dir, recs, by_name)
    except (OSError, ValueError, KeyError, SetupError) as e:
        print(f"SETUP ERROR: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 2

    # ---- order rule: the NPU token sha was recorded by the engine earlier; start time is taken now, before any CPU forward
    started = utc()
    t_start = datetime.strptime(started, UTC_FMT).replace(tzinfo=timezone.utc)
    for c in ctxs:
        rec_utc = datetime.strptime(c["rec"]["npu_tokens_recorded_utc"], UTC_FMT).replace(tzinfo=timezone.utc)
        if not rec_utc < t_start:
            print(f"SETUP ERROR: {c['rec']['id']}: npu_tokens_recorded_utc {c['rec']['npu_tokens_recorded_utc']} is not before CPU start {started}", file=sys.stderr, flush=True)
            return 2
    log(run_dir, step="start", cpu_tf_started_utc=started, records=[c["rec"]["id"] for c in ctxs], fed_tokens=[int(c["fed"].shape[1]) for c in ctxs], inputs_manifest_sha256=in_sha,
        threads=a.threads, torch=torch.__version__, **mem())

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        cfg = sd.load_text_config(a.snapshot)
        drv = sd.Qwen4StreamDriver(cfg, sd.SafetensorsWeightSource(a.snapshot, cfg))
        c0 = drv.config
        embed, mixer, lm_head = drv._top()
        with torch.no_grad():
            for c in ctxs:
                emb = embed(c["fed"])
                pos, mask, conv = drv._positions_and_masks(c0, emb)
                c.update(pe=drv.rotary(emb, pos), mask=mask, conv=conv, h=emb.repeat(1, 1, c0.hc_count))
                del emb
        log(run_dir, step="setup", layers=c0.num_hidden_layers, **mem())
        for idx in range(c0.num_hidden_layers):
            t0 = time.perf_counter()
            layer = drv._build_layer(idx)
            load_s = time.perf_counter() - t0
            fwd = {}
            for c in ctxs:
                t1 = time.perf_counter()
                with torch.no_grad():
                    c["h"] = layer(c["h"], position_embeddings=c["pe"], attention_mask=c["mask"], conv_mask=c["conv"], cache=None, ple_input_ids=c["fed"])
                if not bool(torch.isfinite(c["h"].float()).all()):
                    raise RuntimeError(f"layer {idx} {c['label']}: non-finite stream")
                fwd[c["label"]] = round(time.perf_counter() - t1, 3)
            drv.layers_run += 1
            del layer
            release()
            log(run_dir, step=f"layer{idx}", load_s=round(load_s, 2), fwd_s=fwd, **mem())

        for c in ctxs:
            with torch.no_grad():
                mixed = mixer(c["h"])
                lg = lm_head(mixed[:, c["plen"] - 1:]).float()[0]  # rows plen-1 .. plen+N-2 = N rows
            if lg.shape[0] != c["N"]:
                raise RuntimeError(f"{c['label']}: {lg.shape[0]} logit rows != {c['N']} tokens")
            tv, ti = lg.topk(TOPK, dim=-1)
            out = {"top_val": tv.contiguous(), "top_idx": ti.to(torch.int32).contiguous(), "lse": lg.logsumexp(-1)}
            if not all(bool(torch.isfinite(t.float()).all()) for t in out.values()):
                raise RuntimeError(f"{c['label']}: non-finite logits")
            fn = f"cpu_tf_{c['label']}.pt"
            path = os.path.join(run_dir, fn)
            if os.path.exists(path):
                raise RuntimeError(f"{path} exists, not overwritten")
            torch.save(out, path)
            c.update(file=fn, sha=sha256_file(path), top_idx=out["top_idx"], top_val=out["top_val"])
            c["cross"] = crosscheck(a.golden_dir, c["base"], c["plen"], tv[0], int(ti[0, 0]))
            mism = [j for j in range(c["N"]) if int(ti[j, 0]) != c["tokens"][j]]
            log(run_dir, step=f"result_{c['label']}", file=fn, sha256=c["sha"], npu_vs_cpu_argmax_mismatch_positions=mism,
                margin_top1_top2=[round(float(tv[j, 0] - tv[j, 1]), 4) for j in mism[:4]], crosscheck_row0=c["cross"], **mem())
            del mixed, lg, tv, ti, out
            release()
    except BaseException as e:  # noqa: BLE001 - recorded, rc 1
        log(run_dir, step="failed", error=f"{type(e).__name__}: {str(e)[:1500]}", traceback=traceback.format_exc()[-3000:])
        return 1

    # ---- fill the records (atomic replace of npu_meta.json)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    by_id = {r["id"]: r for r in meta["records"]}
    for c in ctxs:
        r = by_id[c["rec"]["id"]]
        r.update(cpu_tf_file=c["file"], cpu_tf_sha256=c["sha"], cpu_tf_started_utc=started, cpu_tf_crosscheck=c["cross"],
                 cpu_tf_status=f"done: CPU teacher forcing over prompt {c['plen']} + {c['N'] - 1} NPU tokens, rows = positions {c['plen'] - 1}..{c['plen'] + c['N'] - 2} (golden/cpu_tf.py)")
    meta.setdefault("cpu_tf", {}).update({"started_utc": started, "end_utc": utc(), "threads": a.threads, "snapshot": a.snapshot, "inputs_manifest_sha256": in_sha,
                                         "torch": torch.__version__, "layers_run": drv.layers_run, "records": [c["rec"]["id"] for c in ctxs], "rss_peak": mem()})
    atomic_json(meta_path, meta)
    log(run_dir, step="done", records=len(ctxs), layers_run=drv.layers_run, **mem())
    return 0


if __name__ == "__main__":
    sys.exit(main())
