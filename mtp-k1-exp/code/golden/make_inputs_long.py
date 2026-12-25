# Run (server, submitted by the conductor): bash /root/ksh/handoff/serving/task107/run_inputs.sh
"""TASK-107 long inputs (DEC-089 section 3): fixed token sequences for L_in in {1024, 4096, 16384, 32640}, written once with sha256.

Sets (the first letter of a name selects the file inputs_<letter>.json, like engine/run_model.py load_ids):
  A 8 x 1024    B 8 x 4096    C 8 x 16384    D 8 x 32640 (= 32768 - L_out 128)
Eight distinct sequences per length so up to 8 concurrent requests of one cell never share an input (DEC-089 section 3).
GOLDEN_NAMES (index 0 and 1 of every set) form the accuracy set: only they get a CPU reference (golden/long_golden.py).

Text: GNU info manuals of the server (/usr/share/info/*.info*.gz, English prose, offline), decompressed with gzip.
Allocation is deterministic: sets in the order D, C, B, A; for every slot the next source file in SOURCES (round robin) that
still has enough tokens after its cursor is used; the segment starts at the first blank line at or after the cursor and takes
the first N tokens of the tokenized remainder; the file cursor then moves to the segment's byte end. No byte range is used twice,
so no two inputs share text or a prefix. Recorded per input: source file sha256 (compressed and decompressed), byte range and its
sha256, ids sha256 (8-byte little endian per id, same as make_inputs.py / run_model.load_ids), distinct 8-gram ratio.
Checks: ids < BASE_VOCAB (no special token from the text), distinct 8-gram ratio >= MIN_DISTINCT_8GRAM, first 64 ids pairwise distinct.
Existing output files are never overwritten. --dry-run builds and checks everything but writes nothing.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_inputs import BASE_VOCAB, EOS, MIN_DISTINCT_8GRAM, NGRAM, NLL_RULE, SNAPSHOT_DEFAULT, distinct_ngram_ratio, sha256_bytes, sha256_file  # noqa: E402

OUT_DEFAULT = "/root/ksh/handoff/serving/task107/inputs"
CORPUS_DEFAULT = "/usr/share/info"
SOURCES = [  # round-robin order (largest first); every file is English prose of a GNU manual
    "coreutils.info.gz", "find.info-1.gz", "gnupg.info-1.gz", "gnupg.info-2.gz", "diffutils.info.gz", "wget.info.gz",
    "sed.info.gz", "grep.info.gz", "rluserman.info.gz", "find-maint.info.gz", "screen.info-5.gz", "screen.info-1.gz",
    "screen.info-4.gz", "screen.info-3.gz", "screen.info-2.gz", "gzip.info.gz",
]
SETS = [("D", 32640), ("C", 16384), ("B", 4096), ("A", 1024)]  # allocation order
PER_SET = 8
GOLDEN_NAMES = ["A0", "A1", "B0", "B1", "C0", "C1", "D0", "D1"]
L_OUT = 128
CAPACITY = 32768
PREFIX_CHECK = 64
BYTES_PER_TOKEN_WINDOW = 8  # tokenize this many bytes per wanted token first; the whole remainder if that is not enough


def paragraph_start(data: bytes, cursor: int) -> int | None:
    m = re.compile(rb"\r?\n[ \t]*\r?\n").search(data, cursor)
    if m is None:
        return None
    start = m.end()
    while start < len(data) and data[start : start + 1] in (b"\n", b" ", b"\t", b"\r"):
        start += 1
    return start


def cut(data: bytes, cursor: int, tok, n: int) -> dict | None:
    """First n tokens of the text after the first paragraph boundary at or after `cursor`; None if the file has too few."""
    start = paragraph_start(data, cursor)
    if start is None:
        return None
    for end_try in (min(len(data), start + n * BYTES_PER_TOKEN_WINDOW), len(data)):
        text = data[start:end_try].decode("utf-8", errors="ignore")
        ids_all = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids_all) > n or (end_try == len(data) and len(ids_all) == n):
            break
    else:
        return None
    if len(ids_all) < n:
        return None
    ids = [int(i) for i in ids_all[:n]]
    decoded = tok.decode(ids, skip_special_tokens=False)
    exact = text.startswith(decoded)
    if not exact:
        raise ValueError(f"decoded segment is not a prefix of the source text at byte {start}")
    end = start + len(decoded.encode("utf-8"))
    return {"ids": ids, "byte_start": start, "byte_end": end, "range_sha256": sha256_bytes(data[start:end]), "text_preview": decoded[:120]}


def build(corpus_dir: str, tok) -> tuple[dict[str, list[dict]], dict, list[dict]]:
    files = {}
    for name in SOURCES:
        path = os.path.join(corpus_dir, name)
        raw = open(path, "rb").read()
        data = gzip.decompress(raw)
        first_node = data.find(b"\x1f")  # skip the makeinfo header / copyright block (identical across the parts of a split manual)
        if first_node < 0:
            raise ValueError(f"{path}: no info node separator")
        files[name] = {"path": path, "gz_sha256": sha256_bytes(raw), "data": data, "data_sha256": sha256_bytes(data), "data_bytes": len(data),
                       "cursor": first_node + 1, "start_cursor": first_node + 1}
    sets: dict[str, list[dict]] = {}
    skipped: list[dict] = []  # segments that failed the 8-gram check: the file cursor moves past them, the slot tries the next file
    ptr = 0
    for letter, n in SETS:
        sets[letter] = []
        for k in range(PER_SET):
            name, seg, step = None, None, 0
            while step < len(SOURCES):
                name = SOURCES[(ptr + step) % len(SOURCES)]
                f = files[name]
                seg = cut(f["data"], f["cursor"], tok, n)
                if seg is None:
                    step += 1
                    continue
                if max(seg["ids"]) >= BASE_VOCAB or min(seg["ids"]) < 0:
                    raise ValueError(f"{letter}{k}: special or invalid token id ({name} byte {seg['byte_start']})")
                ratio = distinct_ngram_ratio(seg["ids"])
                if ratio >= MIN_DISTINCT_8GRAM:
                    ptr = (ptr + step + 1) % len(SOURCES)
                    break
                skipped.append({"slot": f"{letter}{k}", "file": name, "byte_start": seg["byte_start"], "byte_end": seg["byte_end"], "distinct_8gram_ratio": round(ratio, 4)})
                f["cursor"] = seg["byte_end"]
                seg = None
                step += 1
            if seg is None:
                raise ValueError(f"{letter}{k}: no source file has {n} tokens of non-repetitive text left")
            f = files[name]
            ids = seg.pop("ids")
            f["cursor"] = seg["byte_end"]
            sets[letter].append({
                "name": f"{letter}{k}", "set": letter, "length": n, "ids": ids, "eos_positions": [],
                "ids_sha256": sha256_bytes(b"".join(i.to_bytes(8, "little") for i in ids)),
                "source": {"path": f["path"], "gz_sha256": f["gz_sha256"], "data_sha256": f["data_sha256"], "data_bytes": f["data_bytes"], **seg},
                "distinct_8gram_ratio": round(ratio, 4),
            })
    allx = [x for v in sets.values() for x in v]
    prefixes = {}
    for x in allx:
        p = tuple(x["ids"][:PREFIX_CHECK])
        if p in prefixes:
            raise ValueError(f"{x['name']} and {prefixes[p]} share the first {PREFIX_CHECK} ids")
        prefixes[p] = x["name"]
    usage = {name: {"bytes_used_upto": f["cursor"], "data_bytes": f["data_bytes"]} for name, f in files.items()}
    return sets, usage, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--tokenizer-dir", default=None, help="default <snapshot>/tokenizer-compat (the tokenizer of make_inputs.py)")
    ap.add_argument("--corpus-dir", default=CORPUS_DEFAULT)
    ap.add_argument("--dry-run", action="store_true", help="build and check, write nothing")
    args = ap.parse_args()

    letters = [s for s, _ in SETS]
    out_files = {s: os.path.join(args.out_dir, f"inputs_{s}.json") for s in letters}
    manifest_path = os.path.join(args.out_dir, "inputs_manifest.json")
    existing = [p for p in [*out_files.values(), manifest_path] if os.path.exists(p)]
    if existing and not args.dry_run:
        print(f"[inputs_long] REFUSE: inputs are fixed once written, these exist: {existing}", flush=True)
        return 1

    import transformers
    from transformers import AutoTokenizer

    tok_dir = args.tokenizer_dir or os.path.join(args.snapshot, "tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(tok_dir)
    tok_info = {
        "path": tok_dir, "class": type(tok).__name__,
        "tokenizer_json_sha256": sha256_file(os.path.join(tok_dir, "tokenizer.json")),
        "tokenizer_config_json_sha256": sha256_file(os.path.join(tok_dir, "tokenizer_config.json")),
        "transformers": transformers.__version__,
    }
    t0 = time.perf_counter()
    sets, usage, skipped = build(args.corpus_dir, tok)
    total = sum(len(x["ids"]) for v in sets.values() for x in v)
    for s in letters:
        for x in sets[s]:
            src = x["source"]
            print(f"[inputs_long] {x['name']} {x['length']} {os.path.basename(src['path'])} bytes [{src['byte_start']}, {src['byte_end']}) "
                  f"8gram {x['distinct_8gram_ratio']} ids_sha256 {x['ids_sha256'][:16]}", flush=True)
    for s in skipped:
        print(f"[inputs_long] skipped (8-gram) {s}", flush=True)
    print(f"[inputs_long] {sum(len(v) for v in sets.values())} inputs, {total} tokens, tokenizer {tok_info['tokenizer_json_sha256'][:16]}, {time.perf_counter() - t0:.1f} s", flush=True)
    if args.dry_run:
        print("[inputs_long] dry run: nothing written", flush=True)
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest = {
        "task": "TASK-107", "stage": "inputs_long", "design": "DEC-089 section 3 (L_in 1024/4096/16384/32640, distinct inputs per concurrent request)",
        "created": created, "script_sha256": sha256_file(os.path.abspath(__file__)), "eos_token_id": EOS, "tokenizer": tok_info,
        "corpus_dir": args.corpus_dir, "source_usage": usage, "skipped_segments": skipped, "sets": {}, "total_tokens": total,
        "capacity": CAPACITY, "l_out": L_OUT, "golden_names": GOLDEN_NAMES,
        "nll_rule": {**NLL_RULE, "judged": "all golden_names inputs pooled, token weighted", "record_only": []},
    }
    for s in letters:
        doc = {"task": "TASK-107", "set": s, "created": created, "eos_token_id": EOS, "sequences": sets[s]}
        with open(out_files[s], "x") as f:  # "x": never overwrite
            json.dump(doc, f)
        manifest["sets"][s] = {
            "file": out_files[s], "sha256": sha256_file(out_files[s]), "bytes": os.path.getsize(out_files[s]),
            "inputs": [{k: x[k] for k in ("name", "length", "ids_sha256", "eos_positions", "distinct_8gram_ratio", "source")} for x in sets[s]],
        }
    with open(manifest_path, "x") as f:
        json.dump(manifest, f, indent=1)
    for s in letters:
        print(f"[inputs_long] {s}: {manifest['sets'][s]['file']} sha256={manifest['sets'][s]['sha256']}", flush=True)
    print(f"[inputs_long] inputs_manifest.json sha256={sha256_file(manifest_path)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
