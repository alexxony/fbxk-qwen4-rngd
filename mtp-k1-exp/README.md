# mtp-k1-exp: Qwen4 MTP K=1 reproduction code (experimental, uncertified)

Engine code and measurement harness for MTP K=1 speculative decoding of Qwen/Qwen4-35B-A3B-FP8 on 2 FuriosaAI RNGD chips (package `mtp-k1-exp-0.1`).
**Experimental and uncertified. Not a server.**

- Full package (compiled caches, re-laid-out weights, snapshot files, about 68.5 GB): https://huggingface.co/puggykk/Qwen4-35B-A3B-FP8-RNGD-2chip-mtp-k1-experimental (folder `mtp-k1-exp-0.1/`). This directory holds only its source part.
- Contents: `code/` (engine), `harness/`, `inputs/`, `levers/on14.env`, `ref/` (small json/jsonl references), `task170/b_pair_stats.py`, `reproduce.sh`, `summarize_blocks.py`.
- **Not in this repository** (FuriosaAI SDK-derived, not under the Apache License 2.0): `code/kernels/{bf16_variants,attention,sdk_units,hc,u5v}.py`. They are in the HF package, on the FuriosaAI SDK's license terms; without them the engine does not run from this repository alone.
- License: Apache-2.0 for the files here (`LICENSE`, `NOTICE`); the FuriosaAI SDK itself is proprietary and not included.
- `SHA256SUMS` lists every file here; the values equal those of the HF package (`sha256sum -c SHA256SUMS`).
- Default paths under `/root/ksh/...` and `/root/.cache/huggingface/...` in the scripts are those of our build server and are only argument defaults; `reproduce.sh` passes every path explicitly, relative to the package root (and sets `T103_SNAPSHOT` / `QWEN4_SNAPSHOT` to the package's `snapshot/`).

## Acknowledgements / References

The choice of MTP K=1 speculative decode was guided by a design comparison with alesha-pro/llm.asm (https://github.com/alesha-pro/llm.asm, main 6cb8afafe636, MITNC-1.0). This is not a fork. No source code from llm.asm is included; the implementation was written independently from RNGD SDK sources.
