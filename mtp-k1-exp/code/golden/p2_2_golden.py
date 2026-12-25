# Run (server, submitted by the conductor; --resume continues after the last complete layer):
#   /root/ksh/tools/job run -n t103_p2_2 --npu none --rss-cap 24G --task TASK-103 --timeout 60m -- bash /root/ksh/handoff/serving/task103/run_p2_2.sh
"""TASK-103 P2-2: CPU reference values of the real Qwen4-35B-A3B-FP8 (design P1_DESIGN_DRAFT.md v2.1 section 7.3 P2-2 row).

Layer-major pass over the fixed input set (make_inputs.py, inputs_manifest.json): every layer is read from the snapshot once
(SafetensorsWeightSource) and runs all 12 inputs before it is released. The hidden stream of every input stays in memory
between layers (about 0.19 GB for 11,532 tokens). Nothing is computed by this script itself: every number comes from an HF
module call (Qwen4MoeTextDecoderLayer, GatedResidual mixer, lm_head, MtpLayerHC) through stream_driver.py. The only own
arithmetic is the NLL bookkeeping (logsumexp - target logit, argmax hits) on the lm_head output.

Captured per (input, layer) -> <golden-dir>/<input>/layer_NN.pt (torch.save of a tensor dict):
  hc_out            layer boundary stream [1,T,8192] bf16
  block_out         GDN / sparse attention output before the hyper-connection inject [1,T,2048] bf16
  mlp_out           sparse MoE block output [1,T,2048] bf16
  router_logits     [T,256] bf16 (Qwen4MoeTextTopKRouter output 0)
  router_topk_idx   [T,8] int64      router_topk_w  [T,8] bf16 (normalized routing weights)
  indexer_idx       KV indices [1,T,budget+group-1] int32 (full_attention layers)
  indexer_scores    group scores [1,T,G] f32 before masking (full_attention layers; argument of select_compression_indices)
  ple_out           PLE output [1,T,8192] bf16 (layer 1)
Per input also: embed.pt (embed_tokens output), final.pt (mixer output + logits record), mtp.pt (MTP layer captures + logits record).
Logits record: logits = lm_head output (bf16) cast to f32. S inputs keep logits_f32 [1,T,V]; all inputs keep lse [T], top_val [T,64]
f32, top_idx [T,64] int32, nll [T-1], top1_hit [T-1] (teacher forcing: position t scores token t+1; MTP position j scores token j+2).
Recurrent GDN / PLE conv states are not stored: the reference is one-shot (cache=None), they are internal to a layer call.

Observation hooks: two live wrappers are installed once, with an identity guard (FAIL-013): Qwen4MoeTextTopKRouter.forward (keeps
the router logits) and modeling_qwen4_moe.select_compression_indices (keeps its `scores` argument). Both pass the call through.

Resume: golden_manifest.json (sha256 per file) is rewritten after every layer. A layer counts as done when all its input files exist
with the recorded size and sha256. The last done layer's hc_out files restart the stream.
Exit codes: 0 pass, 1 failure (non-finite tensor, step error, NLL verdict, consistency), 2 input sha mismatch, 3 disk, 4 golden dir state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_driver as sd  # noqa: E402
from p2_1_calibrate import Report, mem, release, reset_hwm  # noqa: E402

import transformers  # noqa: E402
import transformers.models.qwen4_moe.modeling_qwen4_moe as M  # noqa: E402

SNAPSHOT_DEFAULT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
INPUTS_DIR_DEFAULT = "/root/ksh/handoff/serving/task103/inputs"
GOLDEN_DIR_DEFAULT = "/root/.cache/huggingface/ksh/t103/golden_v1"
OUT_DEFAULT = "/root/ksh/handoff/serving/task103/out/p2_2_golden.json"
GOLDEN_MANIFEST = "golden_manifest.json"
EXPECTED_TOTAL_TOKENS = 11532
LM_CHUNK = 512
TOPK = 64
GIB = 1 << 30

STATE = {"on": False, "extra": {}}


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in ids)).hexdigest()


def atomic_json(path: str, doc) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)


def install_patches() -> dict:
    """Observation wrappers on live HF objects, installed once (identity guard)."""
    cls = M.Qwen4MoeTextTopKRouter
    if getattr(cls.forward, "_p22_wrapped", False) or getattr(M.select_compression_indices, "_p22_wrapped", False):
        raise RuntimeError("observation wrappers are already installed")
    orig_fwd, orig_sel = cls.forward, M.select_compression_indices

    def router_forward(self, hidden_states):
        out = orig_fwd(self, hidden_states)
        if STATE["on"]:
            STATE["extra"]["router_logits"] = out[0].detach().clone()
        return out

    def select(scores, *args, **kwargs):
        if STATE["on"]:
            STATE["extra"]["indexer_scores"] = scores.detach().clone()
        return orig_sel(scores, *args, **kwargs)

    router_forward._p22_wrapped = select._p22_wrapped = True
    cls.forward, M.select_compression_indices = router_forward, select
    return {"router_forward_wrapped": cls.forward is router_forward, "select_compression_indices_wrapped": M.select_compression_indices is select}


class CachingSource(sd.WeightSource):
    """Pass-through of SafetensorsWeightSource that reads the MTP layer once (it runs once per input)."""

    def __init__(self, inner: sd.SafetensorsWeightSource):
        self.inner = inner
        self._mtp: dict[int, dict] = {}

    def layer_state(self, idx):
        return self.inner.layer_state(idx)

    def top_state(self):
        return self.inner.top_state()

    def mtp_state(self, idx=0):
        if idx not in self._mtp:
            self._mtp[idx] = self.inner.mtp_state(idx)
        return self._mtp[idx]

    def ngram_embedding(self, idx):
        return self.inner.ngram_embedding(idx)

    def close(self):
        self._mtp.clear()
        self.inner.close()


def load_inputs(inputs_dir: str) -> tuple[dict, str, list[dict]]:
    """Reads inputs_manifest.json and checks every file and every id sequence against it. Raises ValueError on any mismatch."""
    mpath = os.path.join(inputs_dir, "inputs_manifest.json")
    msha = sha256_file(mpath)
    man = json.load(open(mpath))
    items: list[dict] = []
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
            items.append({"name": e["name"], "set": st, "ids": s["ids"], "eos_positions": e["eos_positions"], "ids_sha256": e["ids_sha256"]})
    if sum(len(i["ids"]) for i in items) != EXPECTED_TOTAL_TOKENS or man["total_tokens"] != EXPECTED_TOTAL_TOKENS:
        raise ValueError(f"total tokens {sum(len(i['ids']) for i in items)} != {EXPECTED_TOTAL_TOKENS}")
    return man, msha, items


def estimate_disk(cfg, items: list[dict]) -> dict:
    """Upper-bound byte estimate of everything this script writes (tensors only)."""
    D, hc, E, k, V = cfg.hidden_size, cfg.hc_count, cfg.num_experts, cfg.num_experts_per_tok, cfg.vocab_size
    ratio = cfg.indexer_compress_ratio
    width = cfg.indexer_budget + ratio - 1
    L = cfg.num_hidden_layers
    n_sparse = sum(1 for t in cfg.layer_types if t != "linear_attention")
    parts: dict[str, int] = defaultdict(int)
    for it in items:
        T = len(it["ids"])
        Tm = T - 1
        G = -(-T // ratio) + 1
        parts["layers_hc_block_mlp_router"] += L * (T * hc * D * 2 + 2 * T * D * 2 + T * E * 2 + T * k * 8 + T * k * 2)
        parts["layers_indexer"] += n_sparse * (T * width * 4 + T * G * 4)
        parts["layers_ple"] += len(cfg.ple_layer_ids) * T * hc * D * 2
        parts["embed"] += T * D * 2
        parts["final_mixed"] += T * D * 2
        parts["mtp_captures"] += Tm * (hc * D * 2 + 3 * D * 2 + E * 2 + k * 10 + width * 4 + G * 4)
        for Tx in (T, Tm):
            parts["logit_stats"] += Tx * (TOPK * 8 + 4) + Tx * 5
            if it["set"] == "S":
                parts["logits_f32_S"] += Tx * V * 4
    total = int(sum(parts.values()) * 1.01)
    return {"parts_bytes": dict(parts), "total_bytes": total, "total_gib": round(total / GIB, 2), "total_gb": round(total / 1e9, 2)}


def tensor_meta(tensors: dict[str, torch.Tensor]) -> tuple[dict, list[str]]:
    meta, bad = {}, []
    for k, t in tensors.items():
        fin = bool(torch.isfinite(t).all()) if t.is_floating_point() else True
        if not fin:
            bad.append(k)
        meta[k] = {"shape": list(t.shape), "dtype": str(t.dtype), "finite": fin}
    return meta, bad


def write_tensors(root: str, rel: str, tensors: dict[str, torch.Tensor]) -> tuple[dict, list[str]]:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta, bad = tensor_meta(tensors)
    tmp = path + ".part"
    torch.save({k: t.contiguous() for k, t in tensors.items()}, tmp)
    os.replace(tmp, path)
    return {"file": rel, "sha256": sha256_file(path), "bytes": os.path.getsize(path), "tensors": meta}, bad


def verify_rec(root: str, rec: dict | None) -> bool:
    if not rec:
        return False
    path = os.path.join(root, rec["file"])
    return os.path.isfile(path) and os.path.getsize(path) == rec["bytes"] and sha256_file(path) == rec["sha256"]


def load_tensor(root: str, rec: dict, key: str) -> torch.Tensor:
    return torch.load(os.path.join(root, rec["file"]), weights_only=True)[key]


@torch.no_grad()
def logits_stats(lm_head, mixed: torch.Tensor, ids: torch.Tensor, shift: int, keep_full: bool) -> tuple[dict, dict]:
    """lm_head in chunks over positions; position j scores token ids[j + shift]. Returns (tensors to store, scalars)."""
    Tm = mixed.shape[1]
    n_valid = ids.shape[1] - shift
    if n_valid != Tm - 1:
        raise ValueError(f"position count mismatch: {Tm} hidden rows, {ids.shape[1]} ids, shift {shift}")
    targets = ids[0, shift : shift + n_valid]
    lse_l, tv_l, ti_l, tl_l, full = [], [], [], [], []
    for i in range(0, Tm, LM_CHUNK):
        lg = lm_head(mixed[:, i : i + LM_CHUNK]).float()[0]
        j = torch.arange(i, i + lg.shape[0])
        tg = targets[j.clamp_max(n_valid - 1)]
        lse_l.append(lg.logsumexp(-1))
        tv, ti = lg.topk(TOPK, dim=-1)
        tv_l.append(tv)
        ti_l.append(ti.to(torch.int32))
        tl_l.append(lg.gather(1, tg[:, None])[:, 0])
        if keep_full:
            full.append(lg)
    lse = torch.cat(lse_l)
    top_val = torch.cat(tv_l)
    top_idx = torch.cat(ti_l)
    nll = (lse - torch.cat(tl_l))[:n_valid]
    hit = (top_idx[:n_valid, 0].long() == targets).to(torch.uint8)
    tensors = {"lse": lse, "top_val": top_val, "top_idx": top_idx, "nll": nll, "top1_hit": hit}
    if keep_full:
        tensors["logits_f32"] = torch.cat(full).unsqueeze(0)
    scalars = {
        "nll_sum": float(nll.double().sum()), "n_target": int(n_valid), "top1_hits": int(hit.sum()),
        "nll_mean": float(nll.double().mean()), "top1_rate": float(hit.double().mean()),
    }
    return tensors, scalars


def pooled_verdict(final: dict, rule: dict, names_by_set: dict[str, list[str]]) -> dict:
    judged = [n for s in ("M", "L") for n in names_by_set.get(s, [])]
    if not judged or any(n not in final for n in judged):
        return {"judged": False, "reason": "final records of M/L inputs are missing"}
    n = sum(final[x]["n_target"] for x in judged)
    nll = sum(final[x]["nll_sum"] for x in judged) / n
    top1 = sum(final[x]["top1_hits"] for x in judged) / n
    ok = nll <= rule["mean_nll_max_nats_per_token"] and top1 >= rule["top1_min"]
    return {
        "judged": True, "inputs": judged, "n_target_tokens": n, "mean_nll": nll, "top1_rate": top1,
        "mean_nll_max": rule["mean_nll_max_nats_per_token"], "top1_min": rule["top1_min"], "pass": bool(ok),
        "record_only": {x: {"nll_mean": final[x]["nll_mean"], "top1_rate": final[x]["top1_rate"]} for x in final if x not in judged},
    }


# ----------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", default=INPUTS_DIR_DEFAULT)
    ap.add_argument("--golden-dir", default=GOLDEN_DIR_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="continue after the last complete layer of an existing golden dir")
    ap.add_argument("--max-disk-gb", type=float, default=25.0)
    ap.add_argument("--skip-consistency", action="store_true", help="skip the full-driver comparison for input S0")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    root = args.golden_dir
    gm_path = os.path.join(root, GOLDEN_MANIFEST)
    prior = json.load(open(args.out)) if (args.resume and os.path.isfile(args.out)) else None
    rep = Report(args.out)
    if prior is not None:
        rep.doc = prior
    rep.doc.update({"stage": "P2-2"})
    failures: list[str] = []
    nonfinite: list[str] = []

    rep.step("env", ok=True, torch=torch.__version__, transformers=transformers.__version__, threads=torch.get_num_threads(), resume=args.resume,
             golden_dir=root, inputs_dir=args.inputs_dir, attn_implementation="eager", experts_implementation="eager", dtype="bfloat16", **mem())

    # ---- inputs: sha check against the manifest, abort on mismatch
    try:
        in_man, in_sha, items = load_inputs(args.inputs_dir)
    except Exception as e:  # noqa: BLE001
        rep.step("inputs_check", ok=False, error=repr(e)[:1500])
        print(f"[p2_2] ABORT: inputs do not match inputs_manifest.json: {e!r}", flush=True)
        return 2
    rule = in_man["nll_rule"]
    names_by_set: dict[str, list[str]] = defaultdict(list)
    for it in items:
        names_by_set[it["set"]].append(it["name"])
    rep.step("inputs_check", ok=True, inputs_manifest_sha256=in_sha, n_inputs=len(items), total_tokens=sum(len(i["ids"]) for i in items),
             inputs=[{"name": i["name"], "set": i["set"], "length": len(i["ids"]), "ids_sha256": i["ids_sha256"]} for i in items])
    print(f"[p2_2] inputs_manifest sha256={in_sha}", flush=True)

    cfg = sd.load_text_config(args.snapshot)

    # ---- disk estimate
    est = estimate_disk(cfg, items)
    probe = root
    while not os.path.exists(probe):
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    print(f"[p2_2] disk estimate {est['total_gb']} GB ({est['total_gib']} GiB), free {free / 1e9:.0f} GB, limit {args.max_disk_gb} GB", flush=True)
    print(f"[p2_2] disk parts (GB): { {k: round(v / 1e9, 2) for k, v in est['parts_bytes'].items()} }", flush=True)
    rep.step("disk_estimate", ok=est["total_gb"] <= args.max_disk_gb and free > est["total_bytes"] + 5 * GIB, **est, free_bytes=free, limit_gb=args.max_disk_gb)
    if est["total_gb"] > args.max_disk_gb or free <= est["total_bytes"] + 5 * GIB:
        print("[p2_2] ABORT: disk estimate above the limit or not enough free space", flush=True)
        return 3

    # ---- golden dir state
    if os.path.exists(gm_path) and not args.resume:
        rep.step("golden_dir", ok=False, error=f"{gm_path} exists; use --resume or choose another --golden-dir (no overwrite)")
        print(f"[p2_2] ABORT: {gm_path} exists and --resume is not set", flush=True)
        return 4
    os.makedirs(root, exist_ok=True)
    if os.path.exists(gm_path):
        gm = json.load(open(gm_path))
        if gm.get("inputs_manifest_sha256") != in_sha:
            rep.step("golden_dir", ok=False, error="golden manifest was made for other inputs")
            return 4
    else:
        gm = {
            "task": "TASK-103", "stage": "P2-2", "version": "golden_v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "inputs_manifest_sha256": in_sha, "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": "bfloat16", "attn_implementation": "eager", "experts_implementation": "eager",
            "logit_rule": {
                "logits": "lm_head output (bf16) cast to f32", "S": "logits_f32 [1,T,V] stored", "others": f"top-{TOPK} values/ids + logsumexp stored",
                "teacher_forcing": "position t scores token t+1; MTP position j scores token j+2", "lm_head_chunk_rows": LM_CHUNK,
            },
            "disk_estimate": est, "inputs": {i["name"]: {"set": i["set"], "length": len(i["ids"]), "ids_sha256": i["ids_sha256"]} for i in items},
            "embed": {}, "layers": {}, "final": {}, "mtp": {}, "verdict": None,
        }
    gm_flush = lambda: atomic_json(gm_path, gm)  # noqa: E731
    gm_flush()

    # ---- model objects
    src = sd.SafetensorsWeightSource(args.snapshot, cfg)
    csrc = CachingSource(src)
    drv = sd.Qwen4StreamDriver(cfg, csrc)
    c = drv.config
    L = c.num_hidden_layers
    patch_info = install_patches()
    embed, mixer, lm_head = drv._top()
    rep.step("setup", ok=True, num_hidden_layers=L, patches=patch_info, hwm_reset_ok=reset_hwm(), **mem())

    # ---- per-input contexts
    ctx: list[dict] = []
    with torch.no_grad():
        for it in items:
            ids = torch.tensor([it["ids"]], dtype=torch.long)
            emb = embed(ids)
            pos, mask, conv = drv._positions_and_masks(c, emb)
            ctx.append({"name": it["name"], "set": it["set"], "ids": ids, "T": ids.shape[1], "emb": emb, "pe": drv.rotary(emb, pos), "mask": mask, "conv": conv})
    names = [x["name"] for x in ctx]

    # ---- resume point
    done_upto = -1
    for idx in range(L):
        recs = gm["layers"].get(str(idx), {})
        if all(n in recs for n in names) and all(verify_rec(root, recs[n]) for n in names):
            done_upto = idx
        else:
            break
    if args.resume:
        gm["layers"] = {k: v for k, v in gm["layers"].items() if int(k) <= done_upto}
        if done_upto < L - 1:  # final / MTP records of an earlier run were derived from layers that are recomputed now
            gm["final"], gm["mtp"] = {}, {}
    rep.step("resume_point", ok=True, last_done_layer=done_upto, resume=args.resume)
    h: dict[str, torch.Tensor] = {}
    for x in ctx:
        rec = gm["embed"].get(x["name"])
        if not verify_rec(root, rec):
            rec, bad = write_tensors(root, f"{x['name']}/embed.pt", {"embed_out": x["emb"]})
            gm["embed"][x["name"]] = rec
            nonfinite += [f"{x['name']}/embed:{k}" for k in bad]
        h[x["name"]] = load_tensor(root, gm["layers"][str(done_upto)][x["name"]], "hc_out") if done_upto >= 0 else x["emb"].repeat(1, 1, c.hc_count)
        x["emb"] = None
    gm_flush()

    # ---- layer-major pass
    forwards = 0
    for idx in range(done_upto + 1, L):
        try:
            hwm_ok = reset_hwm()
            t0 = time.perf_counter()
            layer = drv._build_layer(idx)
            load_s = time.perf_counter() - t0
            recs, per_input, written, bad_layer = {}, {}, 0, []
            for x in ctx:
                got: dict[str, torch.Tensor] = {}
                STATE["extra"].clear()
                handles = sd.capture_layer_outputs(layer, idx, lambda _i, n, t, got=got: got.__setitem__(n, t.detach().clone()))
                STATE["on"] = True
                t1 = time.perf_counter()
                try:
                    with torch.no_grad():
                        h_new = layer(h[x["name"]], position_embeddings=x["pe"], attention_mask=x["mask"], conv_mask=x["conv"],
                                      cache=None, ple_input_ids=x["ids"])
                finally:
                    STATE["on"] = False
                    for hd in handles:
                        hd.remove()
                per_input[x["name"]] = round(time.perf_counter() - t1, 3)
                forwards += 1
                got.update(STATE["extra"])
                if not torch.equal(got["hc_out"], h_new):
                    raise RuntimeError(f"layer {idx} {x['name']}: hook hc_out differs from the layer return value")
                h[x["name"]] = h_new
                rec, bad = write_tensors(root, f"{x['name']}/layer_{idx:02d}.pt", got)
                recs[x["name"]] = rec
                written += rec["bytes"]
                bad_layer += [f"{x['name']}/layer{idx}:{k}" for k in bad]
                del got
            gm["layers"][str(idx)] = recs
            gm_flush()
            nonfinite += bad_layer
            rep.step(f"layer{idx}", ok=not bad_layer, layer_type=layer.layer_type, has_ple=layer.ple is not None, load_s=round(load_s, 3),
                     fwd_s=per_input, bytes_written=written, nonfinite=bad_layer, forwards_so_far=forwards, hwm_reset_ok=hwm_ok,
                     tensors_L_x0=sorted(recs[names[0]]["tensors"]), **mem())
            del layer
            release()
        except Exception as e:  # noqa: BLE001
            rep.step(f"layer{idx}", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
            failures.append(f"layer{idx}")
            print(f"[p2_2] ABORT at layer {idx}: later layers need this one", flush=True)
            rep.doc["pass"] = {"complete": False, "failures": failures, "nonfinite": nonfinite}
            rep.flush()
            return 1

    # ---- mixer + lm_head
    for x in ctx:
        nm = x["name"]
        if verify_rec(root, gm["final"].get(nm)):
            continue
        try:
            with torch.no_grad():
                mixed = mixer(h[nm])
                tens, sc = logits_stats(lm_head, mixed, x["ids"], shift=1, keep_full=x["set"] == "S")
            rec, bad = write_tensors(root, f"{nm}/final.pt", {"mixed": mixed, **tens})
            rec.update(sc)
            gm["final"][nm] = rec
            gm_flush()
            nonfinite += [f"{nm}/final:{k}" for k in bad]
            rep.step(f"final_{nm}", ok=not bad, bytes=rec["bytes"], nonfinite=bad, **sc, **mem())
            del mixed, tens
            release()
        except Exception as e:  # noqa: BLE001
            rep.step(f"final_{nm}", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
            failures.append(f"final_{nm}")

    # ---- MTP layer (one read, all inputs)
    for x in ctx:
        nm = x["name"]
        if verify_rec(root, gm["mtp"].get(nm)):
            continue
        got: dict[str, torch.Tensor] = {}
        try:
            STATE["extra"].clear()
            drv.on_layer = lambda _i, n, t, got=got: got.__setitem__(n, t.detach().clone())
            STATE["on"] = True
            t1 = time.perf_counter()
            try:
                out = drv.mtp_forward(x["ids"][:, 1:], h[nm][:, :-1], position_offset=1, logits_to_keep=1)
            finally:
                STATE["on"] = False
                drv.on_layer = None
            mtp_s = time.perf_counter() - t1
            got.update(STATE["extra"])
            if not torch.equal(got["mixed"], out.mixed):
                raise RuntimeError(f"mtp {nm}: captured mixed differs from the return value")
            tens, sc = logits_stats(lm_head, out.mixed, x["ids"], shift=2, keep_full=x["set"] == "S")
            rec, bad = write_tensors(root, f"{nm}/mtp.pt", {**got, **tens})
            rec.update(sc)
            gm["mtp"][nm] = rec
            gm_flush()
            nonfinite += [f"{nm}/mtp:{k}" for k in bad]
            rep.step(f"mtp_{nm}", ok=not bad, seconds=round(mtp_s, 3), bytes=rec["bytes"], nonfinite=bad, captured=sorted(got), **sc, **mem())
            del got, tens, out
            release()
        except Exception as e:  # noqa: BLE001
            rep.step(f"mtp_{nm}", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
            failures.append(f"mtp_{nm}")
    csrc._mtp.clear()

    # ---- NLL verdict (M + L pooled; S and eos input recorded only)
    verdict = pooled_verdict(gm["final"], rule, names_by_set)
    mtp_stats = {n: {"nll_mean": r["nll_mean"], "top1_rate": r["top1_rate"]} for n, r in gm["mtp"].items()}
    gm["verdict"] = {"main": verdict, "mtp_record_only": mtp_stats, "rule": rule}
    gm_flush()
    rep.step("nll_verdict", ok=bool(verdict.get("pass")), **verdict)

    # ---- layer-major result equals the full driver forward (input S0)
    consistency = None
    if not args.skip_consistency and "S0" in gm["final"] and verify_rec(root, gm["final"]["S0"]):
        try:
            s0 = next(x for x in ctx if x["name"] == "S0")
            t1 = time.perf_counter()
            STATE["on"] = False
            out = drv.forward(s0["ids"], logits_to_keep=0)
            saved = torch.load(os.path.join(root, gm["final"]["S0"]["file"]), weights_only=True)
            consistency = {
                "input": "S0", "layers_run_counter": drv.layers_run, "seconds": round(time.perf_counter() - t1, 2),
                "mixed_equal": bool(torch.equal(out.mixed, saved["mixed"])),
                "logits_equal": bool(torch.equal(out.logits.float(), saved["logits_f32"])),
                "hc_last_equal": bool(torch.equal(out.hc_last, h["S0"])),
            }
            del out, saved
            if not (consistency["mixed_equal"] and consistency["hc_last_equal"] and consistency["layers_run_counter"] == L):
                failures.append("consistency")
            rep.step("consistency_driver_forward_vs_layer_major", ok="consistency" not in failures, **consistency, **mem())
        except Exception as e:  # noqa: BLE001
            rep.step("consistency_driver_forward_vs_layer_major", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:])
            failures.append("consistency")

    # ---- summary
    all_recs = [r for per in gm["layers"].values() for r in per.values()] + list(gm["embed"].values()) + list(gm["final"].values()) + list(gm["mtp"].values())
    actual = sum(r["bytes"] for r in all_recs)
    complete = (len(gm["layers"]) == L and all(len(v) == len(names) for v in gm["layers"].values())
                and len(gm["final"]) == len(names) and len(gm["mtp"]) == len(names))
    rep.doc["pass"] = {
        "complete": complete, "files": len(all_recs), "forwards_executed_this_run": forwards, "nonfinite": nonfinite,
        "failures": failures, "nll_verdict_pass": bool(verdict.get("pass")), "consistency": consistency,
        "disk_actual_bytes": actual, "disk_actual_gb": round(actual / 1e9, 2), "disk_estimate_gb": est["total_gb"],
        "golden_manifest": gm_path, "golden_manifest_sha256": sha256_file(gm_path), "inputs_manifest_sha256": in_sha,
    }
    rep.flush()
    drv.source.close()
    print(f"[p2_2] golden_manifest sha256={rep.doc['pass']['golden_manifest_sha256']} complete={complete} verdict_pass={verdict.get('pass')}", flush=True)
    ok = complete and not nonfinite and not failures and bool(verdict.get("pass"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
