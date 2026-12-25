# P3 isolated unit runner (TASK-103)

`run_unit.py` runs ONE unit and ONE shape of a kernel module in ONE process on 2 RNGD chips (`set_multi_chip(2)`), cold call then hot call
with the same inputs. Contract: `kernels/spec.py` (`UNITS: dict[str, UnitSpec]`). Details and the order of stages: docstring of `run_unit.py`.

Deploy (one rsync line, see `handoff/serving/task103/DEPLOY.md`): `serving/qwen4_port/` is mirrored as `/root/ksh/handoff/serving/task103/code/`
(`code/{golden,layout,kernels,runner,judge,host,npu}/`), so the runner is `code/runner/run_unit.py` and the kernels are `code/kernels/<module>.py`.
The runner loads `kernels/spec.py` and `kernels/<module>.py` by file path (no `kernels` package import).

Job (one per unit and shape; the script runs the harness preflight first, sets `FURIOSA_TORCH_PROFILE=warn`):

    /root/ksh/tools/job run -n t103_p3_U2_decode --npu npu4,npu5 --rss-cap 24G --task TASK-103 -- \
      bash /root/ksh/handoff/serving/task103/run_p3_unit.sh --unit U2 --shape decode --module hc \
      --layer 0 --golden --input-set S0 --record-json '{"type":"numeric","gold":{"kind":"layer","layer":0,"input":"S0","key":"hc_out"},"tol":{...}}'

Options: `--cache iso|shared` (default iso: `/root/ksh/cache/t103/fc/iso/<unit>__<shape>/`), `--ensure`, `--out-dir`, `--no-reference` (skip the CPU `spec.reference` check),
`--state-prefix a.,b.` (load only these `out_key` prefixes of the layer weights), `--seed`, `--threads`,
`--layer-type {linear_attention,linear_attention_ple,indexed_attention}` (layer type whose `tol_keys` the runner CPU check uses; default derived from a numeric `--layer`:
idx 1 -> `linear_attention_ple`, `(idx+1)%4==0` -> `indexed_attention`, else `linear_attention`; for `--layer shared`/`MTP0` pass it explicitly, e.g. U15 on layer 39 data: `indexed_attention`).
The runner CPU check is reference only: if the layer type is unknown or the remaining tol keys give different thresholds, `runner_check.pass` is `null` and a warning is written.
The final verdict is `judge.py`'s.
Without `--layer`/`--golden` the inputs are the module's synthetic ones (`make_inputs(shape, None, None)`); such a record is written with `input_source: "synthetic"` and
judge.py fails it by design (p3 evidence needs golden inputs).

`layer_state` handed to `make_inputs`: `{out_key: SDK global array}` as stored (chip files concatenated along the manifest `shard_axis`; replicated tensors as stored).
Weight views of the unverified HF-layout tensors (U2/U3/U15 `hc_norm.weight` [8192]->[4,2048], U9 `index_qk_proj.weight` [640,2048]->[5,128,2048],
U14 `key_proj.weight` [8192,2048]->[4,2048,2048], norm weights [8192]->[4,2048], `conv1d.weight` [8192,1,4]->[8192,4]) are applied inside each kernel module's `make_inputs`
from the stored shape (a different stored shape is an error); the runner applies no view.
`golden` handed to `make_inputs`: all tensors of `golden_v1/<input>/layer_NN.pt` (or `final.pt` with `--golden-kind final`), plus `embed_out`, (layer >= 1) `prev_hc_out`,
and with `--golden-kind final` the layer-39 `hc_out` (U15 mixer input: `--unit U15 --module hc --layer shared --golden --golden-kind final`).
`make_inputs` may return a `spec.KernelInputs` (a tuple plus `reference_extra`, e.g. U10 carries the HF selection of the same call); the runner passes that same object to `reference`.

Collectives: `UnitSpec.collectives_by_shape[<Shape.name>]` is the static design count of that shape (decode usually 0, prefill P* from the t_shard kernels); a shape without an entry
uses `collectives_per_call`. The record's `collective.per_call_source` says which one was used.

Output dir (default `/root/ksh/handoff/serving/task103/out/p3_runs/<unit>__<shape>__<UTC>/`): `npu_meta.json` (judge format `qwen4_npu_result_v1`, gate `p3`, one record),
`cold.pt`, `hot.pt`, `run_log.jsonl`. Judge: `python3 judge.py --gate p3 --npu <out-dir> --collective-design '{"<design_key>": <collective.per_call*calls_ok>}' ...`.
The record's `type`/`gold`/`tol` come from `--record-json` (UnitSpec does not carry the golden mapping). Collective count is the static design value, not an execution count.
