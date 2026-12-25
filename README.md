# fbxk — Qwen4-35B-A3B serving on two FuriosaAI RNGD chips (source)

> **EXPERIMENTAL, UNCERTIFIED.** This repository is the source code of the experimental Hugging Face package
> [puggykk/Qwen4-35B-A3B-FP8-fbxk-RNGD-2chip-dyn-experimental](https://huggingface.co/puggykk/Qwen4-35B-A3B-FP8-fbxk-RNGD-2chip-dyn-experimental)
> (release `dyn-b4-exp-0.2`). It is published so the code can be read and reviewed. Running it needs that package
> (re-laid-out weights and compiled programs), two RNGD chips and the FuriosaAI SDK; none of these are in this repository.

**fbxk** is an OpenAI-style HTTP server with streaming (`/v1/models`, `/v1/completions`, `/v1/chat/completions`) and a
package tool (`pack` / `verify` / `extract`) for **Qwen/Qwen4-35B-A3B-FP8** on two RNGD chips in one host (tensor parallel).
Release `dyn-b4-exp-0.2` runs one engine with dynamic KV allocation: up to 4 concurrent requests, each up to 98,304 tokens
(prompt + max_tokens), reserved from one 131,072-token KV pool. Validation status, measured values and limits are on the
Hugging Face model card; they are not repeated here.

## Contents

| Path | What it is |
|---|---|
| `fbxk/` | Server, scheduler wrapper, OpenAI-style API, package build / verify / extract, CLI (`python -m fbxk serve \| pack \| verify \| extract`) |
| `engine/engine/`, `engine/host/`, `engine/npu/` | Qwen4 engine runtime for two RNGD chips: model runtime, host-side n-gram code, batch engine and S2 scheduler |
| `engine/kernels/` | Our TCL kernels (sparse-attention indexer, PLE, migration, staging reset, relayout, batch grouping) and host simulators. Four SDK-derived kernel files are **not** in this repository — see below |
| `engine/t158/` | Dynamic-KV engine of this release: KV pool, staging and migration into the pool, warm-up plan (`serving/qwen4_port/dynamic/`) |
| `engine/bench/` | Benchmark driver and statistics tools of the engine (`serve_bench.py`, `bench_stats.py`); fbxk builds the engine through `serve_bench.py` |
| `engine/golden/`, `engine/judge/`, `engine/runner/` | Independent CPU reference and judging scripts used to check NPU outputs |
| `engine/layout/` | Conversion of the original FP8 checkpoint into the per-layer, per-chip layout the kernels read |
| `SHA256SUMS` | sha256 of every file in this repository, as listed in the package manifest |

## Relation to the Hugging Face package

Every file in this repository (outside `NOTICE` and `README.md`) is byte-identical to the member of the same path in
`fbxk-qwen4-2chip-dyn-b4-exp-0.2.fbxk` (sha256 `eb125b9fd26d13f73c717ea7bb2ef458392d546b1a191a473a839ec83324765c`).
`SHA256SUMS` holds those sha256 values from the package's `manifest.json`. To check a copy:

```bash
sha256sum -c SHA256SUMS
```

**Removed from this repository** (SDK-derived, see License): `engine/kernels/bf16_variants.py`, `engine/kernels/attention.py`,
`engine/kernels/sdk_units.py`, `engine/kernels/hc.py`. These four files are FuriosaAI SDK kernels (`furiosa-kernels`, a
proprietary license) copied and minimally changed, or bound exactly like the SDK's own bindings. They are present in the
Hugging Face package (which needs them at run time) but are not redistributed here under the Apache license. Several other
`engine/kernels/` files and `engine/engine/` drivers reference them in imports, comments and docstrings; those references are
kept so the remaining files stay identical to the package, and they only resolve when the four files are taken from the package.

Not in this repository: the re-laid-out weights (`weights/`, about 40.6 GB), the compiled programs (`cache/`, FuriosaAI SDK
output), the warm-up reference, the package manifest and plan files. Install and run from the Hugging Face package as its card
describes.

## Notes on reading the code

- The code was written and run on one build server. Absolute paths such as `/root/ksh/...` and `/root/.cache/huggingface`
  are defaults of that server; `fbxk serve --package` takes every path from the extracted package instead.
- Comments refer to internal work records (`TASK-…`, `DEC-…`, `FAIL-…`, `KN-…`, `VER-…`). Those records are not public;
  the comments are kept unchanged so the files stay identical to the package.
- Required versions (from the package manifest): furiosa-torch, furiosa-kernels and furiosa-tcl 2026.6.0b0, torch 2.14.1+cpu,
  transformers 5.26.0. The FuriosaAI SDK is under a proprietary FuriosaAI license and is not included.
- Test files (`test_*.py`) are included as shipped in the package. They were not run from this tree.

## License

- `fbxk/` and the `engine/` code in this repository: Apache License 2.0 (`LICENSE`). Copyright 2026 Kim Sanghyun. See `NOTICE`
  for contributors and attributions.
- Four SDK-derived kernel files are **not** in this repository: `engine/kernels/bf16_variants.py`, `attention.py`,
  `sdk_units.py`, `hc.py`. They are original/derivative code of the FuriosaAI SDK (`furiosa-kernels`, proprietary license) and
  are excluded from the Apache-2.0 grant. The engine needs them at run time; they are obtainable from the Hugging Face package.
- Model weights are not part of this repository. The model is [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
  (Apache-2.0).
- Package format: FXB_EX as defined by [fxbX](https://github.com/smallstep-zzz/fxbX) (Apache-2.0); `fbxk/package.py`
  re-implements its archive rules, no fxbX code is included.

- [mtp-k1-exp/](mtp-k1-exp/): Qwen4 MTP K=1 reproduction code (experimental, uncertified); full package on [Hugging Face](https://huggingface.co/puggykk/Qwen4-35B-A3B-FP8-RNGD-2chip-mtp-k1-experimental)
