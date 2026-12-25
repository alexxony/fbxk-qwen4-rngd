# Run (server, submitted by the conductor as a job, see handoff/serving/task103/run_p2_1.sh):
#   /root/ksh/tools/job run -n t103_p2_1 --npu none --rss-cap 24G --task TASK-103 --timeout 30m -- bash /root/ksh/handoff/serving/task103/run_p2_1.sh
"""TASK-103 P2-1: real-checkpoint load check and CPU calibration (design P1_DESIGN_DRAFT.md v2.1 sections 2.3, 7.1, 7.3 P2-0/P2-1 rows).

(a) load check   SafetensorsWeightSource builds layers 0 (GDN), 1 (GDN + PLE), 3 (sparse attention) from the real snapshot.
                 Each state is loaded into the HF layer with load_state_dict(strict=True) (missing/extra keys, shape, dtype are
                 recorded). Expert dequantization is compared with an independent formula
                   (q.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)).to(bf16)
                 on 3 layers x 4 experts x (gate, up, down), both against HF Fp8Dequantize._dequantize_one (F32 scale)
                 and against the slices of the merged gate_up_proj / down_proj the source produced.
(b) n-gram       StreamedNGramEmbedding rows (shards 0, 1, 127; 4 rows each) are compared bit for bit with two independent
                 raw readers written in this file: safe_open(...).get_slice(...) and a direct pread at the offsets parsed
                 from the safetensors header. The scaled rows the module returns are compared with
                 fp8 -> float32 * scale -> bf16 computed from the pread bytes. weight_scale dtype is recorded (R10).
(c) calibration  Fixed English text, lengths 128 and 4608. Layers 0, 1, 3 run alone on the embed -> 4-stream copy of the input
                 (no accuracy judgement). Per layer: load wall, forward wall, VmHWM / ru_maxrss. The numbers extrapolate to a
                 40-layer + MTP reference pass (P2-2); formula and inputs are written into the JSON.

The JSON (--out) is rewritten after every step. A failing step is recorded and the next step runs.
Exit code 1 when (a) or (b) failed, otherwise 0.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_driver as sd  # noqa: E402

import transformers  # noqa: E402
from transformers.integrations.finegrained_fp8 import Fp8Dequantize  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer  # noqa: E402

SNAPSHOT_DEFAULT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
LAYERS = (0, 1, 3)  # GDN, GDN + PLE, sparse (indexed) attention
SAMPLE_EXPERTS = (0, 77, 160, 255)
NGRAM_SHARDS = (0, 1, 127)
TEXT = (
    "The quick brown fox jumps over the lazy dog while the river carries small wooden boats toward the distant harbor. "
    "In 1969 the engineers wrote 3 short programs, tested each one twice, and recorded the results in a notebook. "
)
# Design section 7.2 input sets (S: 8 x 128, M: 700, L: 4608 / 3000 / 2200); used only by the extrapolation.
P22_LENGTHS = [128] * 8 + [700] + [4608, 3000, 2200]
MIB = 1 << 20


# ----------------------------------------------------------------------------------------------
# JSON report, memory probes
# ----------------------------------------------------------------------------------------------
class Report:
    """Collects steps and rewrites the JSON file (atomically) after each one."""

    def __init__(self, path: str):
        self.path = path
        self.doc: dict = {"task": "TASK-103", "stage": "P2-1", "steps": [], "checks": {}, "extrapolation": None, "pass": None}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.flush()

    def flush(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.doc, f, indent=1)
        os.replace(tmp, self.path)

    def step(self, name: str, **fields) -> dict:
        rec = {"name": name, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        self.doc["steps"].append(rec)
        self.flush()
        print(f"[p2_1] {rec['t']} {name} ok={fields.get('ok')}", flush=True)
        return rec


def _status_kb(field: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return -1


_PEAK = {"max_vmhwm_kb": 0}


def mem() -> dict:
    """Current and peak resident set: /proc/self/status VmRSS, VmHWM and getrusage ru_maxrss (KiB on Linux)."""
    return {
        "vmrss_mib": round(_status_kb("VmRSS") / 1024, 1),
        "vmhwm_mib": round(_status_kb("VmHWM") / 1024, 1),
        "ru_maxrss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }


def reset_hwm() -> bool:
    """Starts a new VmHWM window (kernel clear_refs=5). The old window's peak is kept in _PEAK. True if the reset took effect."""
    _PEAK["max_vmhwm_kb"] = max(_PEAK["max_vmhwm_kb"], _status_kb("VmHWM"))
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        return False
    return _status_kb("VmHWM") <= _status_kb("VmRSS") + 64 * 1024


def release() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def guarded(rep: Report, name: str, fn, failures: list):
    """Runs fn() -> dict; records the result or the failure. Returns the dict or None."""
    t0 = time.perf_counter()
    try:
        res = fn()
    except Exception as e:  # noqa: BLE001 - every failure is recorded, the run continues
        rep.step(name, ok=False, seconds=round(time.perf_counter() - t0, 3), error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
        failures.append(name)
        return None
    rep.step(name, ok=True, seconds=round(time.perf_counter() - t0, 3), **res, **mem())
    return res


# ----------------------------------------------------------------------------------------------
# Independent raw readers (do not use anything from stream_driver)
# ----------------------------------------------------------------------------------------------
class RawSafetensors:
    """Own index parse + safe_open handles; reads tensors by key."""

    def __init__(self, snapshot: str):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.snapshot = snapshot
        with open(os.path.join(snapshot, "model.safetensors.index.json")) as f:
            self.wm: dict[str, str] = json.load(f)["weight_map"]
        self._h: dict[str, object] = {}

    def path(self, key: str) -> str:
        return os.path.join(self.snapshot, self.wm[key])

    def handle(self, path: str):
        h = self._h.get(path)
        if h is None:
            h = self._safe_open(path, framework="pt", device="cpu")
            self._h[path] = h
        return h

    def tensor(self, key: str) -> torch.Tensor:
        return self.handle(self.path(key)).get_tensor(key)

    def slice_rows(self, key: str, r0: int, r1: int) -> torch.Tensor:
        return self.handle(self.path(key)).get_slice(key)[r0:r1]

    def close(self) -> None:
        self._h.clear()


class PreadReader:
    """Parses the safetensors header itself (8-byte little-endian length N, JSON header, data at 8+N+offset) and uses os.pread."""

    def __init__(self):
        self._hdr: dict[str, tuple[int, dict]] = {}
        self._fd: dict[str, int] = {}
        self.reads = 0  # real counter

    def header(self, path: str) -> tuple[int, dict]:
        h = self._hdr.get(path)
        if h is None:
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                h = (n, json.loads(f.read(n)))
            self._hdr[path] = h
        return h

    def entry(self, path: str, name: str) -> dict:
        return self.header(path)[1][name]

    def read(self, path: str, name: str, byte_off: int, nbytes: int) -> bytes:
        n, hdr = self.header(path)
        begin, end = hdr[name]["data_offsets"]
        if byte_off < 0 or byte_off + nbytes > end - begin:
            raise ValueError(f"{name}: read [{byte_off}, {byte_off + nbytes}) outside tensor of {end - begin} bytes")
        fd = self._fd.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fd[path] = fd
        data = os.pread(fd, nbytes, 8 + n + begin + byte_off)
        if len(data) != nbytes:
            raise IOError(f"{name}: short pread {len(data)} of {nbytes}")
        self.reads += 1
        return data

    def close(self) -> None:
        for fd in self._fd.values():
            os.close(fd)
        self._fd.clear()


# ----------------------------------------------------------------------------------------------
# (a) load check
# ----------------------------------------------------------------------------------------------
def tensor_table(state: dict) -> dict:
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in state.items()}


def check_layer_load(idx: int, src: sd.SafetensorsWeightSource, cfg, raw: RawSafetensors) -> dict:
    n_deq0 = src.dequantized_experts
    t0 = time.perf_counter()
    state = src.layer_state(idx)
    load_s = time.perf_counter() - t0
    n_deq = src.dequantized_experts - n_deq0

    ngram = src.ngram_embedding(idx)
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(cfg, idx)
    if ngram is not None:
        if layer.ple is None:
            raise ValueError(f"layer {idx}: source supplied an n-gram module but the layer has no PLE")
        layer.ple.ple_embedding.ngram_embedding = ngram
    expected = layer.state_dict()
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    shape_mismatch = [
        {"key": k, "state": list(state[k].shape), "module": list(expected[k].shape)}
        for k in expected
        if k in state and tuple(expected[k].shape) != tuple(state[k].shape)
    ]
    float_dtypes = sorted({str(v.dtype) for v in state.values() if v.is_floating_point()})
    strict_ok, strict_err = True, None
    try:
        layer.load_state_dict(state, strict=True, assign=True)
    except Exception as e:  # noqa: BLE001
        strict_ok, strict_err = False, repr(e)[:1500]

    # expert dequantization against the independent formula
    base = f"model.language_model.layers.{idx}.mlp.experts."
    dq = Fp8Dequantize(None)
    n_cmp = n_eq_hf = n_eq_state = n_nonzero = 0
    mismatches: list[dict] = []
    for e in SAMPLE_EXPERTS:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            q = raw.tensor(f"{base}{e}.{proj}.weight")
            s = raw.tensor(f"{base}{e}.{proj}.weight_scale_inv")
            if q.dtype != torch.float8_e4m3fn or s.dtype != torch.float32:
                raise ValueError(f"layer {idx} expert {e} {proj}: payload {q.dtype}, scale {s.dtype}")
            independent = (q.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)).to(torch.bfloat16)
            hf = dq._dequantize_one(q, s, output_dtype=torch.bfloat16)
            if proj == "down_proj":
                from_state = state["mlp.experts.down_proj"][e]
            else:
                half = q.shape[0]
                gu = state["mlp.experts.gate_up_proj"][e]
                from_state = gu[:half] if proj == "gate_proj" else gu[half:]
            eq_hf = bool(torch.equal(hf, independent))
            eq_state = bool(torch.equal(from_state, independent))
            n_cmp += 1
            n_eq_hf += int(eq_hf)
            n_eq_state += int(eq_state)
            n_nonzero += int(bool(independent.float().abs().sum() > 0))
            if not (eq_hf and eq_state):
                mismatches.append({"expert": e, "proj": proj, "hf_vs_independent": eq_hf, "state_vs_independent": eq_state})

    rec = {
        "layer": idx,
        "layer_type": cfg.layer_types[idx],
        "has_ple": layer.ple is not None,
        "load_state_seconds": round(load_s, 3),
        "state_bytes_mib": round(sum(v.numel() * v.element_size() for v in state.values()) / MIB, 1),
        "n_keys_state": len(state),
        "n_keys_module": len(expected),
        "missing_keys": missing,
        "extra_keys": extra,
        "shape_mismatch": shape_mismatch,
        "float_dtypes": float_dtypes,
        "strict_load_ok": strict_ok,
        "strict_load_error": strict_err,
        "dequantized_experts_counter": n_deq,
        "dequantized_experts_expected": 3 * cfg.num_experts,
        "dequant_compared": n_cmp,
        "dequant_equal_hf_vs_independent": n_eq_hf,
        "dequant_equal_state_vs_independent": n_eq_state,
        "dequant_nonzero_samples": n_nonzero,
        "dequant_mismatches": mismatches,
        "tensors": tensor_table(state),
    }
    rec["pass"] = bool(
        strict_ok and not missing and not extra and not shape_mismatch and float_dtypes == ["torch.bfloat16"]
        and n_deq == 3 * cfg.num_experts and n_cmp == 3 * len(SAMPLE_EXPERTS)
        and n_eq_hf == n_cmp and n_eq_state == n_cmp and n_nonzero == n_cmp
    )
    del state, layer, expected
    release()
    return rec


# ----------------------------------------------------------------------------------------------
# (b) n-gram rows
# ----------------------------------------------------------------------------------------------
def check_ngram(src: sd.SafetensorsWeightSource, cfg, raw: RawSafetensors) -> dict:
    idx = 1
    prefix = f"model.language_model.layers.{idx}.ple.ple_embedding.ngram_embedding."
    snapshot = raw.snapshot
    ng = src.ngram_embedding(idx)
    if not isinstance(ng, sd.StreamedNGramEmbedding):
        raise TypeError(f"layer {idx}: ngram_embedding() returned {type(ng)}")
    rps = ng.rows_per_shard
    dim = 128
    pr = PreadReader()
    try:
        # shard table: module names and files against names built from the shard number
        order_ok = len(ng._names) == cfg.split_ngram_parts and all(
            ng._names[s] == f"{prefix}shard_{s}.weight" and ng._files[s] == raw.path(f"{prefix}shard_{s}.weight")
            for s in range(len(ng._names))
        )
        rows_of_shard = [0, 1, 618123, rps - 1]
        samples = []  # (global id, shard, row, bytes)
        raw_checks = []
        for s in NGRAM_SHARDS:
            key = f"{prefix}shard_{s}.weight"
            path = raw.path(key)
            ent = pr.entry(path, key)
            hdr_ok = ent["dtype"] == "F8_E4M3" and ent["shape"] == [rps, dim]
            for r in rows_of_shard:
                via_pread = pr.read(path, key, r * dim, dim)
                t = raw.slice_rows(key, r, r + 1)
                via_slice = t.view(torch.uint8).reshape(-1).numpy().tobytes() if t.dtype == torch.float8_e4m3fn else None
                raw_checks.append({
                    "shard": s, "row": r, "header_ok": hdr_ok, "slice_dtype": str(t.dtype), "slice_shape": list(t.shape),
                    "pread_equals_get_slice": via_slice == via_pread, "nonzero_bytes": sum(1 for b in via_pread if b),
                })
                samples.append((s * rps + r, s, r, via_pread))

        # weight_scale (R10): file dtype from the header, dtype the source produced, value from pread
        scale_key = prefix + "weight_scale"
        scale_path = raw.path(scale_key)
        sent = pr.entry(scale_path, scale_key)
        if sent["dtype"] != "BF16" or sent["shape"] != [1]:
            raise ValueError(f"weight_scale header {sent}")
        scale_pread = torch.frombuffer(bytearray(pr.read(scale_path, scale_key, 0, 2)), dtype=torch.bfloat16).clone()
        scale_equal = bool(torch.equal(scale_pread, ng._scale.to(torch.bfloat16)))

        # module forward on shuffled ids with repeats
        gids = [g for g, _, _, _ in samples]
        order = gids[::-1] + gids[:4]
        ids_t = torch.tensor(order, dtype=torch.long).reshape(2, -1)
        rows_before = ng.rows_read
        out = ng(ids_t)
        rows_delta = ng.rows_read - rows_before
        by_gid = {g: b for g, _, _, b in samples}
        expect = torch.stack([
            (torch.frombuffer(bytearray(by_gid[g]), dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32) * scale_pread.float()).to(torch.bfloat16)
            for g in order
        ]).reshape(2, -1, dim)
        module_equal = bool(torch.equal(out, expect)) and out.shape == expect.shape
        try:
            ng(torch.tensor([ng.total_rows]))
            oob_raises = False
        except IndexError:
            oob_raises = True
    finally:
        pr.close()

    rec = {
        "layer": idx,
        "n_shards": len(ng._names),
        "rows_per_shard": rps,
        "total_rows": ng.total_rows,
        "shard_order_matches_numbers": order_ok,
        "raw_row_checks": raw_checks,
        "n_raw_compared": len(raw_checks),
        "n_raw_equal": sum(1 for c in raw_checks if c["pread_equals_get_slice"] and c["header_ok"]),
        "weight_scale_file_dtype": sent["dtype"],
        "weight_scale_loaded_dtype": str(ng._scale.dtype),
        "weight_scale_ngram_scale_dtype_override": None if src.ngram_scale_dtype is None else str(src.ngram_scale_dtype),
        "weight_scale_value": float(scale_pread.float()[0]),
        "weight_scale_pread_equals_loaded": scale_equal,
        "module_output_dtype": str(out.dtype),
        "module_output_shape": list(out.shape),
        "module_unique_ids": len(set(order)),
        "module_rows_read_delta": rows_delta,
        "module_equals_independent": module_equal,
        "module_out_of_range_raises": oob_raises,
        "pread_reads": pr.reads,
    }
    rec["pass"] = bool(
        order_ok and rec["n_raw_equal"] == rec["n_raw_compared"] == len(NGRAM_SHARDS) * len(rows_of_shard)
        and all(c["slice_dtype"] == "torch.float8_e4m3fn" and c["nonzero_bytes"] > 0 for c in raw_checks)
        and scale_equal and module_equal and rows_delta == len(set(order)) and oob_raises
        and ng.total_rows == cfg.split_ngram_parts * rps
    )
    return rec


# ----------------------------------------------------------------------------------------------
# (c) calibration
# ----------------------------------------------------------------------------------------------
def load_tokenizer(snapshot: str):
    """AutoTokenizer.from_pretrained(snapshot) when tiktoken is available (the reference tokenizer needs it and trust_remote_code);
    otherwise the snapshot's tokenizer-compat/ copy (same BPE vocabulary, README.md: differs only for control tokens, none in the text)."""
    from transformers import AutoTokenizer

    attempts = []
    if importlib.util.find_spec("tiktoken") is not None:
        try:
            return AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True), snapshot, attempts
        except Exception as e:  # noqa: BLE001
            attempts.append({"path": snapshot, "error": repr(e)[:500]})
    else:
        attempts.append({"path": snapshot, "error": "tiktoken is not installed, reference tokenizer skipped"})
    compat = os.path.join(snapshot, "tokenizer-compat")
    return AutoTokenizer.from_pretrained(compat), compat, attempts


def make_token_ids(tok, lengths: list[int], vocab_size: int, eos: int) -> tuple[dict[int, torch.Tensor], dict]:
    one = tok(TEXT, add_special_tokens=False)["input_ids"]
    if not one or not isinstance(one[0], int):
        raise TypeError(f"unexpected tokenizer output: {type(one)}")
    reps = math.ceil(max(lengths) / len(one)) + 1
    ids = tok(TEXT * reps, add_special_tokens=False)["input_ids"]
    if len(ids) < max(lengths):
        raise ValueError(f"tokenized text has {len(ids)} tokens, need {max(lengths)}")
    if max(ids) >= vocab_size or eos in ids:
        raise ValueError("token id out of vocabulary or eos inside the calibration text")
    out = {L: torch.tensor([ids[:L]], dtype=torch.long) for L in lengths}
    info = {
        "text_sha256": hashlib.sha256(TEXT.encode()).hexdigest(),
        "tokens_per_text_unit": len(one),
        "ids_sha256": {str(L): hashlib.sha256(out[L].numpy().tobytes()).hexdigest() for L in lengths},
    }
    return out, info


def build_inputs(drv: sd.Qwen4StreamDriver, ids: torch.Tensor) -> dict:
    """embed -> 4-stream copy exactly as Qwen4StreamDriver.forward does (stream_driver.py:509-513)."""
    embed, _mixer, _lm = drv._top()
    c = drv.config
    t0 = time.perf_counter()
    with torch.no_grad():
        emb = embed(ids)
        pos, mask, conv = drv._positions_and_masks(c, emb)
        pe = drv.rotary(emb, pos)
        h = emb.repeat(1, 1, c.hc_count)
    return {"ids": ids, "emb": emb, "h": h, "pe": pe, "mask": mask, "conv": conv, "build_s": time.perf_counter() - t0}


def lerp(T: int, t0: int, f0: float, t1: int, f1: float) -> float:
    return f0 + (T - t0) * (f1 - f0) / (t1 - t0)


def extrapolate(cfg, lens: list[int], layer_rec: dict, top_rec: dict) -> dict:
    """P2-2 pass estimate from the measured layers.

    Layer classes (cfg.layer_types, cfg.ple_layer_ids): GDN without PLE -> layer 0, GDN with PLE -> layer 1, sparse attention -> layer 3.
    MTP layer = one more sparse attention layer (config.mtp layer_types == ['full_attention']) -> layer 3.
    fwd(class, T) is affine between the two measured lengths (T0, T1): all P2-2 inputs lie inside [T0, T1];
    the attention part is convex in T so the line is an upper bound for it.
    """
    L = cfg.num_hidden_layers
    ple_layers = [i for i in range(L) if (i + 1) in cfg.ple_layer_ids]
    sparse_layers = [i for i in range(L) if cfg.layer_types[i] != "linear_attention"]
    gdn_plain = [i for i in range(L) if cfg.layer_types[i] == "linear_attention" and i not in ple_layers]
    counts = {"gdn_plain": len(gdn_plain), "gdn_ple": len(ple_layers), "sparse": len(sparse_layers), "mtp_as_sparse": 1}
    rep_layer = {"gdn_plain": 0, "gdn_ple": 1, "sparse": 3, "mtp_as_sparse": 3}
    if not (cfg.layer_types[0] == "linear_attention" and 1 in ple_layers and cfg.layer_types[1] == "linear_attention" and cfg.layer_types[3] != "linear_attention"):
        return {"ok": False, "error": "representative layers 0/1/3 do not match the config layer classes"}
    t0, t1 = min(lens), max(lens)
    missing = [f"layer{i}:T{T}" for i in LAYERS for T in (t0, t1) if T not in layer_rec.get(i, {}).get("fwd", {})]
    missing += [f"layer{i}:load" for i in LAYERS if "load_s" not in layer_rec.get(i, {})]
    missing += [f"top:T{T}" for T in (t0, t1) if T not in top_rec]
    if missing:
        return {"ok": False, "error": "missing measurements", "missing": missing, "counts": counts}

    def fwd(cls: str, T: int) -> float:
        r = layer_rec[rep_layer[cls]]["fwd"]
        return lerp(T, t0, r[t0]["fwd_s_used"], t1, r[t1]["fwd_s_used"])

    def top(T: int) -> float:
        a, b = top_rec[t0], top_rec[t1]
        f = lambda r: r["embed_s"] + 2 * r["mixer_s"] + 2 * r["lm_head_s"]  # noqa: E731
        return lerp(T, t0, f(a), t1, f(b))

    load_all = sum(counts[c] * layer_rec[rep_layer[c]]["load_s"] for c in counts)
    per_input = {T: sum(counts[c] * fwd(c, T) for c in counts) + top(T) for T in sorted(set(P22_LENGTHS))}
    total_fwd = sum(per_input[T] for T in P22_LENGTHS)
    total_stream_per_input = len(P22_LENGTHS) * load_all + total_fwd  # current driver: every forward re-reads every layer
    total_layer_major = load_all + total_fwd  # each layer read once, all inputs run through it
    peaks = {i: layer_rec[i]["fwd"][t1]["vmhwm_mib"] for i in LAYERS}
    hc_out_retention_mib = (cfg.num_hidden_layers + 1) * t1 * cfg.hc_count * cfg.hidden_size * 2 / MIB
    return {
        "ok": True,
        "model": "time = sum_over_classes(count * fwd(class, T)) + top(T); fwd affine in T between measured T0 and T1; load per layer measured once",
        "formulas": {
            "fwd(class,T)": "f(T0) + (T-T0)*(f(T1)-f(T0))/(T1-T0), f = fwd_s_used of the representative layer",
            "top(T)": "embed + 2*mixer + 2*lm_head (shared lm_head and mixer run again for the MTP layer), same interpolation",
            "load_all": "29*load(L0) + 1*load(L1) + 10*load(L3) + 1*load(L3 as MTP proxy)",
            "per_input(T)": "29*fwd(gdn_plain,T) + fwd(gdn_ple,T) + 10*fwd(sparse,T) + fwd(sparse,T) [MTP] + top(T)",
            "stream_per_input": "n_inputs*load_all + sum_T per_input(T)   (stream_driver.Qwen4StreamDriver.forward loads every layer on every call)",
            "layer_major": "load_all + sum_T per_input(T)",
            "peak_rss": "max over the measured classes of VmHWM at T1 (top-level modules resident); + hc_out retention if every layer boundary is kept",
        },
        "inputs": {
            "p2_2_lengths": P22_LENGTHS,
            "T0": t0,
            "T1": t1,
            "class_counts": counts,
            "representative_layer": rep_layer,
            "load_s": {str(i): layer_rec[i]["load_s"] for i in LAYERS},
            "fwd_s_used": {str(i): {str(T): layer_rec[i]["fwd"][T]["fwd_s_used"] for T in (t0, t1)} for i in LAYERS},
            "top_s": {str(T): top_rec[T] for T in (t0, t1)},
        },
        "load_all_seconds": round(load_all, 1),
        "per_input_seconds": {str(T): round(v, 1) for T, v in per_input.items()},
        "total_stream_per_input_seconds": round(total_stream_per_input, 1),
        "total_stream_per_input_minutes": round(total_stream_per_input / 60, 1),
        "total_layer_major_seconds": round(total_layer_major, 1),
        "total_layer_major_minutes": round(total_layer_major / 60, 1),
        "peak_vmhwm_mib_at_T1_by_layer": {str(i): v for i, v in peaks.items()},
        "peak_rss_mib_extrapolated": round(max(peaks.values()), 1),
        "hc_out_retention_mib_T1": round(hc_out_retention_mib, 1),
        "peak_rss_mib_with_hc_out_retention": round(max(peaks.values()) + hc_out_retention_mib, 1),
        "design_estimate": "P1_DESIGN_DRAFT.md section 7.3: P2-2 12~35 min, peak <= 12 GiB [estimate]",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="result JSON, rewritten after every step")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--lengths", default="128,4608", help="two calibration lengths (short, long)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    rep = Report(args.out)
    fail_ab: list[str] = []
    fail_c: list[str] = []
    lens = [int(x) for x in args.lengths.split(",")]
    if len(lens) != 2 or lens[0] >= lens[1]:
        raise SystemExit("--lengths needs two ascending values")

    hwm_reset_ok = reset_hwm()
    rep.step(
        "env", ok=True, torch=torch.__version__, transformers=transformers.__version__, threads=torch.get_num_threads(),
        cpu_count=os.cpu_count(), affinity=len(os.sched_getaffinity(0)), snapshot=args.snapshot, lengths=lens,
        hwm_reset_ok=hwm_reset_ok, layers=list(LAYERS), sample_experts=list(SAMPLE_EXPERTS), ngram_shards=list(NGRAM_SHARDS),
        attn_implementation="eager", experts_implementation="eager", **mem(),
    )

    cfg = sd.load_text_config(args.snapshot)
    src = sd.SafetensorsWeightSource(args.snapshot, cfg)
    raw = RawSafetensors(args.snapshot)
    drv = sd.Qwen4StreamDriver(cfg, src)
    rep.step(
        "config", ok=True, num_hidden_layers=cfg.num_hidden_layers, num_experts=cfg.num_experts, hidden_size=cfg.hidden_size,
        hc_count=cfg.hc_count, ple_layer_ids=list(cfg.ple_layer_ids), split_ngram_parts=cfg.split_ngram_parts,
        indexer_budget=cfg.indexer_budget, layer_types_01_3=[cfg.layer_types[i] for i in LAYERS], **mem(),
    )

    # ---- (a) load check
    a_recs: dict[int, dict] = {}
    for idx in LAYERS:
        r = guarded(rep, f"a_layer{idx}_load_check", lambda idx=idx: check_layer_load(idx, src, drv.config, raw), fail_ab)
        if r is not None:
            a_recs[idx] = r
            if not r["pass"]:
                fail_ab.append(f"a_layer{idx}_load_check:pass=false")
    rep.doc["checks"]["a_load"] = {"layers": {str(i): a_recs[i]["pass"] for i in a_recs}, "pass": len(a_recs) == len(LAYERS) and all(r["pass"] for r in a_recs.values())}
    rep.flush()

    # ---- (b) n-gram rows
    b = guarded(rep, "b_ngram_rows", lambda: check_ngram(src, cfg, raw), fail_ab)
    if b is not None and not b["pass"]:
        fail_ab.append("b_ngram_rows:pass=false")
    rep.doc["checks"]["b_ngram"] = {"pass": bool(b is not None and b["pass"])}
    rep.flush()
    raw.close()
    release()

    # ---- (c) calibration
    layer_rec: dict[int, dict] = {i: {"fwd": {}} for i in LAYERS}
    top_rec: dict[int, dict] = {}
    inputs: dict[int, dict] = {}

    def tokens():
        tok, used, attempts = load_tokenizer(args.snapshot)
        ids, info = make_token_ids(tok, lens, cfg.vocab_size, cfg.eos_token_id if isinstance(cfg.eos_token_id, int) else cfg.eos_token_id[0])
        inputs.update({L: {"ids": ids[L]} for L in lens})
        return {"tokenizer_path": used, "tokenizer_class": type(tok).__name__, "attempts": attempts, "text_repeat_unit": TEXT, **info}

    guarded(rep, "c_tokens", tokens, fail_c)

    def top_load():
        t0 = time.perf_counter()
        embed, mixer, lm_head = drv._top()
        return {"load_s": round(time.perf_counter() - t0, 3), "embed_dtype": str(embed.weight.dtype), "lm_head_dtype": str(lm_head.weight.dtype),
                "mixer_params": sum(p.numel() for p in mixer.parameters())}

    if inputs and guarded(rep, "c_top_load", top_load, fail_c) is not None:
        def build_all():
            res = {}
            for L in lens:
                inp = build_inputs(drv, inputs[L]["ids"])
                inputs[L].update(inp)
                res[str(L)] = {"embed_and_masks_s": round(inp["build_s"], 4), "h_shape": list(inp["h"].shape), "h_dtype": str(inp["h"].dtype)}
            return {"lengths": res}

        def top_ops():
            _embed, mixer, lm_head = drv._top()
            res = {}
            for L in lens:
                inp = inputs[L]
                with torch.no_grad():
                    t = time.perf_counter()
                    mixed = mixer(inp["h"])
                    mixer_s = time.perf_counter() - t
                    t = time.perf_counter()
                    n_chunks = 0
                    for i in range(0, L, 512):  # P2-2 keeps logsumexp + top-64 per position for the long inputs
                        logits = lm_head(mixed[:, i : i + 512]).float()
                        _ = logits.logsumexp(-1), logits.topk(64, dim=-1)
                        n_chunks += 1
                    lm_s = time.perf_counter() - t
                top_rec[L] = {"embed_s": inp["build_s"], "mixer_s": mixer_s, "lm_head_s": lm_s}
                res[str(L)] = {**top_rec[L], "lm_head_chunks": n_chunks, "mixed_shape": list(mixed.shape), "finite": bool(torch.isfinite(mixed).all())}
                del mixed, logits
                release()
            return {"lengths": res}

        if guarded(rep, "c_inputs", build_all, fail_c) is not None:
            guarded(rep, "c_top_ops", top_ops, fail_c)

    if all("h" in inputs.get(L, {}) for L in lens):
        for idx in LAYERS:
            try:
                ok_reset = reset_hwm()
                before = mem()
                t0 = time.perf_counter()
                layer = drv._build_layer(idx)
                load_s = time.perf_counter() - t0
                layer_rec[idx]["load_s"] = load_s
                n_bytes = sum(p.numel() * p.element_size() for p in layer.parameters()) + sum(b_.numel() * b_.element_size() for b_ in layer.buffers())
                rep.step(f"c_layer{idx}_load", ok=True, layer_type=layer.layer_type, has_ple=layer.ple is not None, load_s=round(load_s, 3),
                         module_bytes_mib=round(n_bytes / MIB, 1), hwm_reset_ok=ok_reset, before=before, **mem())
            except Exception as e:  # noqa: BLE001
                rep.step(f"c_layer{idx}_load", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
                fail_c.append(f"c_layer{idx}_load")
                continue
            for L in lens:
                inp = inputs[L]
                try:
                    ok_reset = reset_hwm()
                    reps = 2 if L <= 512 else 1
                    ngram = layer.ple.ple_embedding.ngram_embedding if layer.ple is not None else None
                    rows0 = ngram.rows_read if ngram is not None else 0
                    walls = []
                    with torch.no_grad():
                        for _ in range(reps):
                            t = time.perf_counter()
                            out = layer(inp["h"], position_embeddings=inp["pe"], attention_mask=inp["mask"], conv_mask=inp["conv"],
                                        cache=None, ple_input_ids=inp["ids"])
                            walls.append(time.perf_counter() - t)
                    m = mem()
                    rec = {
                        "fwd_s_all": [round(w, 3) for w in walls], "fwd_s_used": walls[-1], "vmhwm_mib": m["vmhwm_mib"],
                        "ru_maxrss_mib": m["ru_maxrss_mib"], "vmrss_after_mib": m["vmrss_mib"],
                    }
                    layer_rec[idx]["fwd"][L] = rec
                    rep.step(
                        f"c_layer{idx}_T{L}", ok=True, hwm_reset_ok=ok_reset, reps=reps, **rec, out_shape=list(out.shape), out_dtype=str(out.dtype),
                        finite=bool(torch.isfinite(out).all()), out_abs_mean=float(out.float().abs().mean()),
                        ngram_rows_read=(ngram.rows_read - rows0) if ngram is not None else None,
                    )
                    del out
                except Exception as e:  # noqa: BLE001
                    rep.step(f"c_layer{idx}_T{L}", ok=False, error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:], **mem())
                    fail_c.append(f"c_layer{idx}_T{L}")
            del layer
            release()
            rep.step(f"c_layer{idx}_released", ok=True, **mem())
    else:
        rep.step("c_layers_skipped", ok=False, reason="tokens or top-level inputs are missing, see earlier c_* steps")

    # ---- extrapolation (P2-2)
    try:
        ext = extrapolate(cfg, lens, layer_rec, top_rec)
    except Exception as e:  # noqa: BLE001
        ext = {"ok": False, "error": repr(e)[:1000], "traceback": traceback.format_exc()[-2000:]}
    rep.doc["extrapolation"] = ext
    rep.flush()
    rep.step("extrapolation", ok=bool(ext.get("ok")), summary={k: ext.get(k) for k in ("total_stream_per_input_minutes", "total_layer_major_minutes", "peak_rss_mib_extrapolated")})

    drv.source.close()
    rc = 1 if fail_ab else 0
    rep.doc["pass"] = {
        "a_b": not fail_ab,
        "c_complete": not fail_c and bool(ext.get("ok")),
        "failures_a_b": fail_ab,
        "failures_c": fail_c,
        "overall_peak_vmhwm_mib": round(max(_PEAK["max_vmhwm_kb"], _status_kb("VmHWM")) / 1024, 1),
        "ru_maxrss_mib": mem()["ru_maxrss_mib"],
    }
    rep.flush()
    return rc


if __name__ == "__main__":
    sys.exit(main())
