# Run (server, submitted by the conductor): bash /root/ksh/handoff/serving/task103/run_p2_inputs.sh
"""TASK-103 P2 inputs: fixes the input set of design P1_DESIGN_DRAFT.md v2.1 section 7.2 before any reference run.

Sets (human-written English prose from files that exist offline on the server, every input from a different file):
  S  8 x 128 tokens (prompt 96 + teacher-forced 32); S7 has eos 248044 inserted in the middle (position 63)
  M  1 x 700 tokens
  L  3 x 4608 / 3000 / 2200 tokens
Total 11,532 tokens. Token ids come from the tokenizer-compat/ tokenizer of the snapshot (same one P2-1 used).

Each input is cut at a paragraph boundary at or after a fixed byte offset of its source file; the text is tokenized and the
first N tokens are kept. The consumed byte range [byte_start, byte_end) is recomputed from the decoded tokens and recorded with
the sha256 of the source file, of the byte range and of the ids. No text is repeated inside an input (distinct 8-gram ratio is
checked). Existing output files are never overwritten: if any of them exists the script fails before writing.

Output (--out-dir): inputs_S.json, inputs_M.json, inputs_L.json, inputs_manifest.json. The manifest sha256 is printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time

SNAPSHOT_DEFAULT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
OUT_DEFAULT = "/root/ksh/handoff/serving/task103/inputs"
EOS = 248044
BASE_VOCAB = 248044  # ids >= this are special tokens; none may come from the text
PERL = "/usr/share/perl/5.34.0"
LIC = "/usr/share/common-licenses"

# (name, set, tokens, source path, byte offset hint). Paragraph start = first blank line at or after the hint.
# "$SNAP" is replaced by the snapshot directory.
PLAN = [
    ("S0", "S", 128, "$SNAP/README.md", 900),
    ("S1", "S", 128, f"{PERL}/Net/libnetFAQ.pod", 200),
    ("S2", "S", 128, f"{LIC}/Apache-2.0", 2500),
    ("S3", "S", 128, f"{PERL}/version.pod", 1500),
    ("S4", "S", 128, f"{PERL}/Test2/Transition.pod", 1200),
    ("S5", "S", 128, f"{PERL}/Pod/Simple.pod", 1800),
    ("S6", "S", 128, f"{LIC}/LGPL-2.1", 3000),
    ("S7", "S", 128, f"{LIC}/GFDL-1.3", 2500),  # eos inserted at position 63
    ("M0", "M", 700, "/usr/lib/python3.10/LICENSE.txt", 0),
    ("L0", "L", 4608, f"{PERL}/Locale/Maketext.pod", 3000),
    ("L1", "L", 3000, f"{LIC}/GPL-3", 3000),
    ("L2", "L", 2200, f"{LIC}/MPL-2.0", 600),  # Test/Tutorial.pod failed the 8-gram check (0.823, code repetition)
]
EOS_INPUT = "S7"
EOS_POS = 63
NGRAM = 8
MIN_DISTINCT_8GRAM = 0.85

NLL_RULE = {
    "target": "teacher forcing: the logits at position t score token t+1 (NLL = logsumexp - logit[target]); the last position has no target",
    "judged": "M and L pooled, token weighted",
    "mean_nll_max_nats_per_token": 3.0,
    "top1_min": 0.30,
    "record_only": ["S0-S7 (context 96 only)", "the eos input S7"],
    "on_failure": "reference values are invalid: look for loading / wiring errors first (design section 7.2)",
}
NPU_SPLIT_RULE_L = "prefill L-32 tokens, then teacher-forced decode of the last 32 tokens (c >= 2052 sparse decode U10/U11a enters the p5 comparison); the CPU reference stays one-shot"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def cut_source(path: str, hint: int, tok, n_tokens: int) -> dict:
    """Paragraph aligned segment of `path`; returns ids (n_tokens) and the exact consumed byte range."""
    data = open(path, "rb").read()
    m = re.compile(rb"\r?\n[ \t]*\r?\n").search(data, hint)  # LF or CRLF blank line (README.md uses CRLF)
    if m is None:
        raise ValueError(f"{path}: no paragraph boundary after byte {hint}")
    start = m.end()
    while start < len(data) and data[start : start + 1] in (b"\n", b" ", b"\t", b"\r"):
        start += 1
    text = data[start:].decode("utf-8", errors="ignore")
    ids_all = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids_all) < n_tokens:
        raise ValueError(f"{path}: {len(ids_all)} tokens after byte {start}, need {n_tokens}")
    ids = [int(i) for i in ids_all[:n_tokens]]
    if max(ids) >= BASE_VOCAB or min(ids) < 0:
        raise ValueError(f"{path}: special or invalid token id in the segment")
    decoded = tok.decode(ids, skip_special_tokens=False)
    exact = text.startswith(decoded)
    end = start + (len(decoded.encode("utf-8")) if exact else len(data) - start)
    return {"ids": ids, "byte_start": start, "byte_end": end, "range_exact": exact, "file_sha256": sha256_bytes(data),
            "file_bytes": len(data), "range_sha256": sha256_bytes(data[start:end]), "text_preview": decoded[:120]}


def distinct_ngram_ratio(ids: list[int], n: int = NGRAM) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    args = ap.parse_args()

    out_files = {s: os.path.join(args.out_dir, f"inputs_{s}.json") for s in ("S", "M", "L")}
    manifest_path = os.path.join(args.out_dir, "inputs_manifest.json")
    existing = [p for p in [*out_files.values(), manifest_path] if os.path.exists(p)]
    if existing:
        print(f"[inputs] REFUSE: inputs are fixed once written, these exist: {existing}", flush=True)
        return 1

    import transformers
    from transformers import AutoTokenizer

    tok_dir = os.path.join(args.snapshot, "tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(tok_dir)
    tok_info = {
        "path": tok_dir,
        "class": type(tok).__name__,
        "tokenizer_json_sha256": sha256_file(os.path.join(tok_dir, "tokenizer.json")),
        "tokenizer_config_json_sha256": sha256_file(os.path.join(tok_dir, "tokenizer_config.json")),
        "transformers": transformers.__version__,
        "note": "tokenizer-compat: same BPE vocabulary as the reference tokenizer; differs only for control tokens, none occur in the text",
    }

    sets: dict[str, list[dict]] = {"S": [], "M": [], "L": []}
    seen_sources: set[tuple] = set()
    for name, st, n, src, hint in PLAN:
        src = src.replace("$SNAP", args.snapshot)
        take = n - 1 if name == EOS_INPUT else n  # the eos takes one slot
        seg = cut_source(src, hint, tok, take)
        ids = seg.pop("ids")
        eos_positions: list[int] = []
        if name == EOS_INPUT:
            ids = ids[:EOS_POS] + [EOS] + ids[EOS_POS:]
            eos_positions = [EOS_POS]
        if len(ids) != n:
            raise ValueError(f"{name}: {len(ids)} ids, expected {n}")
        ratio = distinct_ngram_ratio(ids)
        if ratio < MIN_DISTINCT_8GRAM:
            raise ValueError(f"{name}: repeated text, distinct {NGRAM}-gram ratio {ratio:.3f} < {MIN_DISTINCT_8GRAM}")
        key = (src, seg["byte_start"])
        if key in seen_sources:
            raise ValueError(f"{name}: same source segment as an earlier input")
        seen_sources.add(key)
        sets[st].append({
            "name": name, "set": st, "length": n, "ids": ids, "eos_positions": eos_positions,
            "ids_sha256": sha256_bytes(b"".join(i.to_bytes(8, "little") for i in ids)),
            "source": {"path": src, "offset_hint": hint, **seg}, "distinct_8gram_ratio": round(ratio, 4),
        })

    # S: the prompt/teacher-forced split is part of the definition (96 + 32)
    os.makedirs(args.out_dir, exist_ok=True)
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest = {
        "task": "TASK-103", "stage": "P2-inputs", "design": "handoff/serving/task103/P1_DESIGN_DRAFT.md v2.1 section 7.2",
        "created": created, "script_sha256": sha256_file(os.path.abspath(__file__)), "eos_token_id": EOS,
        "tokenizer": tok_info, "sets": {}, "total_tokens": sum(len(x["ids"]) for v in sets.values() for x in v),
        "s_split": {"prompt_tokens": 96, "teacher_forced_tokens": 32},
        "l_npu_split_rule": NPU_SPLIT_RULE_L, "nll_rule": NLL_RULE,
    }
    for st in ("S", "M", "L"):
        doc = {"task": "TASK-103", "set": st, "created": created, "eos_token_id": EOS, "sequences": sets[st]}
        with open(out_files[st], "x") as f:  # "x": never overwrite
            json.dump(doc, f)
        manifest["sets"][st] = {
            "file": out_files[st], "sha256": sha256_file(out_files[st]), "bytes": os.path.getsize(out_files[st]),
            "inputs": [{k: x[k] for k in ("name", "length", "ids_sha256", "eos_positions", "distinct_8gram_ratio", "source")} for x in sets[st]],
        }
    if manifest["total_tokens"] != 11532:
        raise ValueError(f"total tokens {manifest['total_tokens']} != 11532")
    with open(manifest_path, "x") as f:
        json.dump(manifest, f, indent=1)
    print(f"[inputs] wrote {len(PLAN)} inputs, {manifest['total_tokens']} tokens to {args.out_dir}", flush=True)
    for st in ("S", "M", "L"):
        print(f"[inputs] {st}: {manifest['sets'][st]['file']} sha256={manifest['sets'][st]['sha256']}", flush=True)
    print(f"[inputs] inputs_manifest.json sha256={sha256_file(manifest_path)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
