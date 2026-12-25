[ "${DRY:-0}" = 1 ] || python3 /root/ksh/tools/harness/preflight.py --task-dir /root/ksh/handoff/serving/task172 --mode "${PF_MODE:-$([ "${DRY_CPU:-0}" = 1 ] && echo plain || echo long1000)}" --name "${PF_NAME:-$([ "${DRY_CPU:-0}" = 1 ] && echo s2_t_dry || echo mtp_live)}" || exit 2  # long1000 needs a PASS g3 gate named mtp_live (conductor: status.py set-gate --gate g3 --name mtp_live after S2-G3 / S2-E); DRY_CPU uses mode plain
# TASK-172 slice 2 S2-T (PREREG_slice2.md section 2 "S2-T", run structure of run_e3_pair.sh): process-separated blocks, arm A = the sealed b1 serve_bench process of TASK-170 (b) / E3 arm A
# (same arguments as run_e3_pair.sh armA_args: code root task108/code_s2, cache t170/fc_b, on14, --n-req rule = 20 (+1 warm-up), sampler off, idle 0, post-load 0, nan-check on,
# --max-consec-fail 5, --ensure, nice 10, 4 CPU threads; only --out-len follows the cell), arm B = s2_bench.py (live MTP V2(u5v) engine end to end: its own greedy, EOS ignored, fixed output
# length). One process per arm per cell per block; block = A0@1 pair -> B0@1 pair -> H@1 (chat-14) pair in the order of the PREREG_slice2.md line ORDER_S2_12 (seed 1722; replication
# ORDER_S2_12_RERUN, seed 2722), the pair order inside a cell follows the block's AB / BA. Cells (CELLS default "A0@1 B0@1 H@1"): A0@1 dense 1K = primary, B0@1 sparse 4K and H@1 = the 14 chat
# prompts of chat_gen_r1 as serve_bench input class H (inputs_H.json, round robin like arm A), 256 output tokens, both recorded only. out_len: 128 (A0, B0) / 256 (H).
# Server exclusive (DEC-137: job run --exclusive). After EVERY process one line goes to out/<PAIR>/blocks.jsonl at once (s2_stats.py proc; no block is excluded afterwards). The first invalid
# process stops the run (stop line, exit 1); the verdict is s2_stats.py stats (GO / MISS / GO_RERUN / STRADDLE_RERUN / VARIANCE_RERUN / INVALID / INCOMPLETE; verdict rule in its docstring).
# MODE (env, default measure), in the order they are run, each one job (the server commands are in the "Jobs" block):
#   inputs        CPU, seconds: chat_gen_r1/gen/seqs.json -> out/s2_inputs/inputs_H.json (s2_stats.py inputs; written once). Needed before every mode that has the cell H@1.
#   fill_a        arm A without --ensure, n-req 4, one process per cell: fills the t170 cache fc_b with the programs of every cell (H prompts are new there). Only if fc_b lacks them.
#   greedy-check  the OFF reference: arm B with --mtp off (V2 n=1 every round, same u5v programs, no MTP layer), no --ensure, per cell (2 requests per input, H@1 28), then
#                 s2_stats.py record-off -> out/s2_off_tokens.json (tokens identical in every request of an input, written once per cell; first divergence from out/e3_greedy.json is recorded only).
#                 Every live request of every later mode must equal these tokens (R-M1, PREREG "정확성 검증 전제").
#   short         arm B live 4-round short run per cell (KN-025, FAIL-031): cold (no --ensure) then hot (--ensure; cache unchanged), judged by s2_stats.py short (tokens = off prefix, RSS < 24 GiB,
#                 compile failures 0, MTP counters recounted). Needs greedy-check first.
#   fill_b        arm B live full length: cold (no --ensure, n-req = 2, H@1 = 14 so that every prompt compiles) then hot (--ensure, same n-req), judged by s2_stats.py proc B incl.
#                 --require-shapes (enumerate_shapes_v2 mtp=live == Kern.ok > 0) and cache files unchanged.
#   pilot         ONE block (BLOCKS=1, PAIR=s2_pilot) with the measurement's arguments: its process walls are the wall input of the measure mode (FAIL-067 / FAIL-069)
#   measure       BLOCKS (12) blocks. Refused (exit 2) unless: PREREG_slice2_T.sha256 verifies, the off reference holds every cell, a valid out/s2_pilot/blocks.jsonl exists, longjob_check.py passes
#                 (arm A per cell: --plan-args + --smoke = the pilot's arm A bench.jsonl of the cell; --arm-wall = every pilot process file, s2.jsonl of arm B carries a header and an end line
#                 with t_ns / run_status like serve_bench: sum x BLOCKS x 1.25 <= limit), AND the script-wall check (sum of the pilot processes' script walls x BLOCKS x 1.25 <= limit) holds.
#                 Inside the loop: elapsed + last block > limit -> stop line budget, exit 3.
# Usage: MODE=measure PAIR=s2_pair bash run_s2_pair.sh     env: PAIR (output directory / tag prefix, a re-run needs a new name), CELLS, PRIMARY, BLOCKS, LIMIT_MIN, ORDER_KEY, PROC_TIMEOUT (s, 1800),
#                      CODE_B, CACHE_B (default /root/ksh/cache/t172/fc/s2), PREREG_SHA (default out/PREREG_slice2_T.sha256), PILOT_NAME (s2_pilot), OFFREF, SEQS, PF_MODE / PF_NAME (preflight)
#   replication (PREREG R3, only after GO_RERUN / STRADDLE_RERUN / VARIANCE_RERUN): PAIR=s2_pair_r ORDER_KEY=ORDER_S2_12_RERUN RERUN_OF=out/s2_pair/stats.json MODE=measure ...
#   (a re-run needs its own pilot-independent limit: the first run's pilot is reused, PILOT_NAME unchanged)
# Jobs (conductor; server exclusive, one at a time, after S2-G1 .. S2-E PASS and the S2-T pin out/PREREG_slice2_T.sha256; the t172/fc/s2 cache is seeded by copying t172/fc/e3 (+ the S2-E caches) first):
#   bash /root/ksh/handoff/serving/task172/run_s2_pair.sh   with MODE=inputs                       (CPU, seconds: env MODE=inputs bash ...)
#   /root/ksh/tools/job run -n t172_s2_fill_a --npu npu4,npu5 --rss-cap 24G --timeout 40m --task TASK-172 --exclusive -- env MODE=fill_a bash /root/ksh/handoff/serving/task172/run_s2_pair.sh
#   /root/ksh/tools/job run -n t172_s2_greedy_check --npu npu4,npu5 --rss-cap 24G --timeout 40m --task TASK-172 --exclusive -- env MODE=greedy-check bash /root/ksh/handoff/serving/task172/run_s2_pair.sh
#   /root/ksh/tools/job run -n t172_s2_short --npu npu4,npu5 --rss-cap 24G --timeout 60m --task TASK-172 --exclusive -- env MODE=short bash /root/ksh/handoff/serving/task172/run_s2_pair.sh
#   /root/ksh/tools/job run -n t172_s2_fill_b --npu npu4,npu5 --rss-cap 24G --timeout 40m --task TASK-172 --exclusive -- env MODE=fill_b bash /root/ksh/handoff/serving/task172/run_s2_pair.sh
#   /root/ksh/tools/job run -n t172_s2_pilot --npu npu4,npu5 --rss-cap 24G --timeout 40m --task TASK-172 --exclusive -- env MODE=pilot bash /root/ksh/handoff/serving/task172/run_s2_pair.sh
#   /root/ksh/tools/job run -n t172_s2_pair --npu npu4,npu5 --rss-cap 24G --timeout <LIMIT> --task TASK-172 --exclusive --stop-reason "<reason>" -- env MODE=measure PAIR=s2_pair bash /root/ksh/handoff/serving/task172/run_s2_pair.sh
#   /root/ksh/tools/job run -n t172_s2_pair_r ... -- env MODE=measure PAIR=s2_pair_r ORDER_KEY=ORDER_S2_12_RERUN RERUN_OF=/root/ksh/handoff/serving/task172/out/s2_pair/stats.json bash .../run_s2_pair.sh
#   (<LIMIT> from the pilot: pilot block wall x 12 x 1.25, rounded up; the script reads timeout_s from $JOB_DIR/meta.json as run_e3_pair.sh does)
# Dry (CPU, no torch): DRY=1 DRY_INPUTS=<dir with inputs_A.json, inputs_B.json> SEQS=<seqs.json> bash run_s2_pair.sh for every mode in turn (serve_bench --dry-schedule, s2_bench --fake; DRY_OUT_LEN 12, DRY_NREQ 4;
#   DRY_A_MS / DRY_B_MS set the fake arm speeds; never a measurement, files under DRY_ROOT /tmp/t172_s2_dry).
# Dry on the server (job --npu none, FAIL-036): DRY_CPU=1 (preflight mode plain) = arm B on Runtime(simulate=True), layers 0 and 3, prompts cut to 48 ids, arm A dry-schedule; off file out/s2_off_tokens_drycpu.json.
#   /root/ksh/tools/job run -n t172_s2_dry_cpu --npu none --rss-cap 24G --timeout 60m --task TASK-172 -- env DRY_CPU=1 MODE=greedy-check CELLS=A0@1 bash /root/ksh/handoff/serving/task172/run_s2_pair.sh
set -uo pipefail
MODE=${MODE:-measure}; CELLS=${CELLS:-"A0@1 B0@1 H@1"}; PRIMARY=${PRIMARY:-A0@1}; BLOCKS=${BLOCKS:-12}; ORDER_KEY=${ORDER_KEY:-ORDER_S2_12}; PROC_TIMEOUT=${PROC_TIMEOUT:-1800}
PILOT_NAME=${PILOT_NAME:-s2_pilot}
case "$MODE" in inputs|fill_a|greedy-check|short|fill_b|pilot|measure) ;; *) echo "STAGE refused: MODE=$MODE"; exit 2 ;; esac
D=$(cd "$(dirname "$0")" && pwd)
read -r -a CELL_LIST <<< "$CELLS"
DRYMODE=0
if [ "${DRY:-0}" = 1 ]; then
  DRYMODE=1; R=${DRY_ROOT:-/tmp/t172_s2_dry}; CA=$(cd "$D/../../../serving/qwen4_port" && pwd); CB=$CA; PY=python3; CCA=$R/cache/fc_b; CCB=$R/cache/s2; OUT=$R/out
  INPUTS_BASE=${DRY_INPUTS:?DRY_INPUTS}; DRYA=(--dry-schedule --dry-decode-ms "${DRY_A_MS:-0.2}"); DRYB=(--fake --fake-round-ms "${DRY_B_MS:-0.3}"); PDRY=(--dry); LEV=$D/../task107/on14.env
  mkdir -p "$OUT" "$CCA" "$CCB"; SHA=${PREREG_SHA:-$OUT/PREREG_slice2_T.sha256}
  [ -s "$SHA" ] || ( cd "$D" && sha256sum run_s2_pair.sh s2_bench.py s2_stats.py PREREG_slice2.md > "$SHA" )
else
  CA=/root/ksh/handoff/serving/task108/code_s2; CB=${CODE_B:-$D/code}; PY=/root/ksh/env/conda_torch2606b0/bin/python; CCA=/root/ksh/cache/t170/fc_b; CCB=${CACHE_B:-/root/ksh/cache/t172/fc/s2}
  OUT=$D/out; SHA=${PREREG_SHA:-$D/out/PREREG_slice2_T.sha256}; INPUTS_BASE=/root/ksh/handoff/serving/task107/inputs,/root/ksh/handoff/serving/task103/inputs; DRYA=(); DRYB=(); PDRY=(); LEV=$D/../task107/on14.env
  if [ "${DRY_CPU:-0}" = 1 ]; then  # tiny simulator path on the server: never a measurement
    DRYMODE=1; DRYA=(--dry-schedule --dry-decode-ms 0.2); DRYB=(--dry-cpu --dry-prompt-len 48); PDRY=(--dry); CCB=${CACHE_B:-/root/ksh/cache/t172/fc/s2_drycpu}; CCA=${CACHE_A_DRY:-/root/ksh/cache/t170/fc_b_drycpu}
    mkdir -p "$CCA" "$CCB"
  fi
  sha256sum -c --quiet - <<EOF || { echo "STAGE code_sha_mismatch $CA $(date -u +%FT%TZ)"; exit 2; }
a01e4c8d8831ea15aece5a27993c6aad51f75851579edc1ccebaa1b8a90cb6bb  $CA/engine/engine.py
6f3886b98efe47685649f7ae4df864c3051166e2ff82f63fdc038decab2cb36b  $CA/engine/batch_engine_a.py
914dec93ea36b87bb22bb6bf2485c668d8fbdc990c508f9ec2a911c5f6101d0e  $CA/engine/warmup_a.py
6d4420832b47cc6ec5a91b03e842cb3694f2815e4a59d66dca77686098e2d4c7  $CA/bench/serve_bench.py
EOF
fi
refuse() { echo "STAGE refused: $* $(date -u +%FT%TZ)"; exit 2; }
if [ "$MODE" = measure ] || [ "$MODE" = pilot ]; then
  if [ "${DRY_CPU:-0}" = 1 ] && [ ! -s "$SHA" ]; then echo "STAGE prereg_sha skipped (DRY_CPU, no pin file $SHA yet): never a measurement"
  else ( cd "$D" && sha256sum -c "$SHA" ) || refuse "prereg_sha_mismatch $SHA"; fi
fi
export FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
SS=$D/s2_stats.py; SB=$D/s2_bench.py; SERVE=$CA/bench/serve_bench.py
OFFREF=${OFFREF:-$OUT/s2_off_tokens$([ "${DRY_CPU:-0}" = 1 ] && echo _drycpu).json}
INPUTS_H=$OUT/s2_inputs; INPUTS=$INPUTS_BASE,$INPUTS_H
FAILA=$OUT/compile_failures/serve_bench; FAILB=$OUT/compile_failures/s2_bench
# per-cell parameters (one place; s2_stats.py proc checks the header out_len it is given)
out_len_of() { if [ "$DRYMODE" = 1 ]; then echo "${DRY_OUT_LEN:-12}"; else case "$1" in H@1) echo 256 ;; *) echo 128 ;; esac; fi; }
nreq_rule() { if [ "$DRYMODE" = 1 ]; then echo "${DRY_NREQ:-4}"; else echo rule; fi; }
off_nreq() { case "$1" in H@1) echo 28 ;; *) echo 2 ;; esac; }   # 2 requests per input (+ the warm-up of the first input)
fill_nreq() { case "$1" in H@1) echo 14 ;; *) echo 2 ;; esac; }  # every chat prompt once, so that every program of every prompt is compiled before the measurement
# arm A: serve_bench b1, the arguments of run_e3_pair.sh armA_args + the out-len of the cell
armA_args() {  # $1 cell $2 n-req $3 ensure (1|0)
  ARM_A=(--engine b1 --cells "$1")
  COMMON_A=(--code-root "$CA" --cache-dir "$CCA" --levers-env "$LEV" --input-set "$INPUTS" --out-len "$(out_len_of "$1")" --n-req "$2" --sampler off --idle-s 0 --post-load-s 0
           --nan-check on --max-consec-fail 5 --failure-dir "$FAILA" --out-root "$OUT/serve_bench" "${DRYA[@]}")
  [ "$3" = 1 ] && COMMON_A+=(--ensure)
}
# arm B: s2_bench, ONE cell
armB_args() {  # $1 cell $2 n-req $3 ensure (1|0) $4 mtp live|off $5... extra
  local cell=$1 n=$2 ens=$3 mtp=$4; shift 4
  ARM_B=(--cell "$cell" --mtp "$mtp" --gdn u5v --out-len "$(out_len_of "$cell")" --code-root "$CB" --cache-dir "$CCB" --levers-env "$LEV" --input-set "$INPUTS" --n-req "$n"
         --max-consec-fail 5 --failure-dir "$FAILB" --out-root "$OUT/s2_bench" "${DRYB[@]}" "$@")
  [ "$mtp" = live ] && ARM_B+=(--off-ref "$OFFREF")
  [ "$ens" = 1 ] && ARM_B+=(--ensure)
  return 0
}
cache_files() { find "$1" -type f 2>/dev/null | wc -l; }
smi_ps() { if command -v furiosa-smi >/dev/null 2>&1; then { furiosa-smi ps 2>&1 || true; } | tr '\n' ' '; else echo n/a; fi; }
cell_tag() { echo "${1//@/_}"; }
need_inputs() { case " $CELLS " in *" H@1 "*) test -s "$INPUTS_H/inputs_H.json" || refuse "no $INPUTS_H/inputs_H.json (MODE=inputs first)" ;; esac; }
need_off() { for c in "${CELL_LIST[@]}"; do "$PY" "$SS" offcheck --off-ref "$OFFREF" --cell "$c" --out-len "$(out_len_of "$c")" || refuse "off reference $OFFREF lacks cell $c (MODE=greedy-check first)"; done; }
# run one process: $1 arm $2 cell $3 tag $4 block $5 pos $6 order -> proc line on stdout (caller appends), process rc in PROC_RC
run_proc() {
  local arm=$1 cell=$2 tag=$3 cc cf0 t0 rc ol proc_extra=()
  ol=$(out_len_of "$cell")
  if [ "$arm" = A ]; then
    armA_args "$cell" "$(nreq_rule)" 1; cc=$CCA
    [ -s "$OFFREF" ] && proc_extra=(--off-ref "$OFFREF")
    cf0=$(cache_files "$cc"); t0=$(date +%s.%N); echo "STAGE $tag start $(date -u +%FT%TZ) furiosa-smi-ps: $(smi_ps)" >&2
    nice -n 10 timeout --kill-after=30s "${PROC_TIMEOUT}s" "$PY" "$SERVE" "${ARM_A[@]}" "${COMMON_A[@]}" --process-tag "$tag" >&2
    rc=$?; bench=$OUT/serve_bench/$tag/bench.jsonl
  else
    armB_args "$cell" "${S2_NREQ:-$(nreq_rule)}" 1 live; cc=$CCB
    proc_extra=(--off-ref "$OFFREF" --expect-mtp live "${REQ_SHAPES[@]}")
    cf0=$(cache_files "$cc"); t0=$(date +%s.%N); echo "STAGE $tag start $(date -u +%FT%TZ) furiosa-smi-ps: $(smi_ps)" >&2
    nice -n 10 timeout --kill-after=30s "${PROC_TIMEOUT}s" "$PY" "$SB" "${ARM_B[@]}" --process-tag "$tag" >&2
    rc=$?; bench=$OUT/s2_bench/$tag/s2.jsonl
  fi
  echo "STAGE $tag finished rc=$rc $(date -u +%FT%TZ)" >&2
  "$PY" "$SS" proc --arm "$arm" --cell "$cell" --bench "$bench" --tag "$tag" --rc "$rc" --out-len "$ol" --block "$4" --pos "$5" --order "$6" --t0 "$t0" --t1 "$(date +%s.%N)" \
    --cache-files "$cf0" "$(cache_files "$cc")" "${proc_extra[@]}" "${PDRY[@]}"
}
REQ_SHAPES=()
# ----------------------------------------------------------------------------------------------------------- single-purpose modes
simple_proc() {  # $1 label, rest: command; logs the STAGE lines
  local label=$1; shift
  echo "STAGE $label start $(date -u +%FT%TZ) furiosa-smi-ps: $(smi_ps)"
  nice -n 10 timeout --kill-after=30s "${PROC_TIMEOUT}s" "$@"
  local rc=$?; echo "STAGE $label finished rc=$rc $(date -u +%FT%TZ)"; return $rc
}
case "$MODE" in
  inputs)
    SEQS=${SEQS:-/root/ksh/handoff/serving/task170/out/chat_gen_r1/gen/seqs.json}
    "$PY" "$SS" inputs --seqs "$SEQS" --out "$INPUTS_H/inputs_H.json"; exit $? ;;
  fill_a)
    need_inputs; rcs=0
    for cell in "${CELL_LIST[@]}"; do
      armA_args "$cell" 4 0
      simple_proc "s2_fill_a_$(cell_tag "$cell")" "$PY" "$SERVE" "${ARM_A[@]}" "${COMMON_A[@]}" --process-tag "s2_fill_a_$(cell_tag "$cell")_$(date +%s)" || rcs=1
    done
    exit $rcs ;;
  greedy-check)
    need_inputs; rcs=0
    for cell in "${CELL_LIST[@]}"; do
      tag="s2_off_$(cell_tag "$cell")_$(date +%s)"
      armB_args "$cell" "$(off_nreq "$cell")" 0 off --warmup 1
      simple_proc "$tag" "$PY" "$SB" "${ARM_B[@]}" --process-tag "$tag" || { rcs=1; continue; }
      sealed=(); [ -s "$OUT/e3_greedy.json" ] && sealed=(--sealed-greedy "$OUT/e3_greedy.json")
      "$PY" "$SS" record-off --bench "$OUT/s2_bench/$tag/s2.jsonl" --cell "$cell" --out "$OFFREF" "${sealed[@]}" "${PDRY[@]}" | tee -a "$OUT/s2_off_record.jsonl" || rcs=1
    done
    exit $rcs ;;
  short)
    need_inputs; need_off; rcs=0
    for cell in "${CELL_LIST[@]}"; do
      for ph in cold hot; do
        armB_args "$cell" 1 "$([ $ph = hot ] && echo 1 || echo 0)" live --warmup 1 --max-rounds 4
        tag="s2_short_${ph}_$(cell_tag "$cell")_$(date +%s)"; cf0=$(cache_files "$CCB")
        simple_proc "$tag" "$PY" "$SB" "${ARM_B[@]}" --process-tag "$tag"; rc=$?
        echo "STAGE $tag cache_files $cf0 -> $(cache_files "$CCB")"
        if [ $ph = cold ]; then cold=$OUT/s2_bench/$tag/s2.jsonl
        else "$PY" "$SS" short --cold "$cold" --hot "$OUT/s2_bench/$tag/s2.jsonl" --cell "$cell" --off-ref "$OFFREF" "${PDRY[@]}" | tee -a "$OUT/s2_short.jsonl" || rcs=1; fi
        [ $rc = 0 ] || rcs=1
      done
    done
    exit $rcs ;;
  fill_b)
    need_inputs; need_off; rcs=0
    for cell in "${CELL_LIST[@]}"; do
      n=$(fill_nreq "$cell")
      armB_args "$cell" "$n" 0 live --warmup 1; tag="s2_fillb_cold_$(cell_tag "$cell")_$(date +%s)"
      simple_proc "$tag" "$PY" "$SB" "${ARM_B[@]}" --process-tag "$tag" || rcs=1
      tag="s2_fillb_hot_$(cell_tag "$cell")_$(date +%s)"
      shp=(--require-shapes); [ "${DRY:-0}" = 1 ] && shp=()   # the fake model has no shape table
      line=$(REQ_SHAPES=("${shp[@]}"); S2_NREQ=$n run_proc B "$cell" "$tag" 0 0 AB) || rcs=1   # --ensure; judged by s2_stats.py proc B incl. the shape table and an unchanged cache
      echo "$line" >> "$OUT/s2_fill_b.jsonl"; echo "$line" | cut -c1-400
    done
    exit $rcs ;;
esac
# ----------------------------------------------------------------------------------------------------------- pilot / measure
[ "$MODE" = pilot ] && { BLOCKS=1; PAIR=${PAIR:-$PILOT_NAME}; [ "$PAIR" = "$PILOT_NAME" ] || refuse "pilot writes out/$PILOT_NAME (PAIR=$PAIR)"; }
PAIR=${PAIR:-s2_pair}
P=$OUT/$PAIR; BL=$P/blocks.jsonl
[ ! -e "$BL" ] || refuse "$BL exists (set PAIR to a new name)"
need_inputs; need_off
test -s "$LEV" || refuse "no levers file $LEV"
ORD=$("$PY" "$SS" order --prereg "$D/PREREG_slice2.md" --key "$ORDER_KEY") || refuse "order line $ORDER_KEY of PREREG_slice2.md missing / not the seeded generator output"
read -r -a ORDER <<< "$ORD"
[ "${#ORDER[@]}" = 12 ] && [ "$BLOCKS" -ge 1 ] && [ "$BLOCKS" -le 12 ] || refuse "PREREG_slice2.md $ORDER_KEY has ${#ORDER[@]} entries, BLOCKS=$BLOCKS"
if [ -n "${RERUN_OF:-}" ]; then
  [ "$ORDER_KEY" = ORDER_S2_12_RERUN ] || refuse "RERUN_OF set but ORDER_KEY=$ORDER_KEY (the re-run uses ORDER_S2_12_RERUN)"
  test -s "$RERUN_OF" || refuse "no first-run stats $RERUN_OF"
fi
CELLS_COMMA=$(IFS=,; echo "${CELL_LIST[*]}")
if [ -z "${LIMIT_MIN:-}" ] && [ -n "${JOB_DIR:-}" ]; then
  LIMIT_MIN=$("$PY" -c 'import json, sys; t = json.load(open(sys.argv[1] + "/meta.json")).get("timeout_s"); print(int(t // 60) if t else "")' "$JOB_DIR")
fi
[ -n "${LIMIT_MIN:-}" ] || refuse "no job timeout (JOB_DIR meta.json timeout_s) and no LIMIT_MIN"
if [ "$MODE" = measure ]; then
  PIL=$OUT/$PILOT_NAME/blocks.jsonl
  test -s "$PIL" || refuse "no pilot $PIL (MODE=pilot first)"
  PW=$("$PY" "$SS" wall "$PIL" --cells "$CELLS_COMMA") || refuse "pilot $PIL is not a valid complete block of cells $CELLS_COMMA"
  "$PY" - "$PW" "$BLOCKS" "$LIMIT_MIN" <<'EOF' || refuse "script-wall check: pilot block wall x BLOCKS x 1.25 does not fit the limit"
import sys
w, b, lim = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
exp = w * b * 1.25 / 60
print(f"pilot block wall {w:.1f} s x {b} blocks x 1.25 = {exp:.1f} min; limit {lim:g} min")
sys.exit(0 if exp <= lim else 1)
EOF
  LJ=$CA/bench/longjob_check.py; PILOT_FILES=()
  while IFS= read -r f; do PILOT_FILES+=("$f"); done < <("$PY" - "$PIL" <<'EOF'
import json, sys
for ln in open(sys.argv[1]):
    r = json.loads(ln)
    if r.get("kind") == "process":
        print(r["bench"])
EOF
)
  for cell in "${CELL_LIST[@]}"; do
    armA_args "$cell" "$(nreq_rule)" 1
    smk=$(printf '%s\n' "${PILOT_FILES[@]}" | grep -F "_A_$(cell_tag "$cell")/" | head -1)
    test -n "$smk" || refuse "no pilot arm A bench for cell $cell"
    "$PY" "$LJ" --plan-args "${ARM_A[*]} ${COMMON_A[*]}" --smoke "$smk" || refuse "longjob_check arm A cell $cell"
  done
  armA_args "${CELL_LIST[0]}" "$(nreq_rule)" 1
  "$PY" "$LJ" --plan-args "${ARM_A[*]} ${COMMON_A[*]}" --arm-wall "${PILOT_FILES[@]}" --blocks "$BLOCKS" --limit-min "$LIMIT_MIN" || refuse "longjob_check wall (limit $LIMIT_MIN min)"
fi
mkdir -p "$P"
{ echo "utc $(date -u +%FT%TZ) mode=$MODE pair=$PAIR blocks=$BLOCKS limit_min=$LIMIT_MIN cells=$CELLS order=${ORDER[*]:0:$BLOCKS}"; echo "loadavg $(cat /proc/loadavg)"
  echo "--- furiosa-smi ps"; furiosa-smi ps 2>&1 || true
  echo "--- job check"; if [ -x /root/ksh/tools/job ]; then /root/ksh/tools/job check 2>&1 || true; fi; } > "$P/env_start.txt"  # DEC-137 records before the measurement
stop_line() { printf '{"kind": "stop", "reason": "%s", "block": %d, "tag": "%s", "utc": "%s"}\n' "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$BL"; }
echo "ORDER $ORDER_KEY blocks=$BLOCKS ${ORDER[*]:0:$BLOCKS} cells=$CELLS"
t0=$(date +%s); last=0
for b in $(seq 1 "$BLOCKS"); do
  if [ "$b" -gt 1 ] && [ $(( $(date +%s) - t0 + last )) -gt $(( LIMIT_MIN * 60 )) ]; then
    stop_line budget "$b" ""; echo "STAGE budget_stop before block $b $(date -u +%FT%TZ)"; exit 3
  fi
  order=${ORDER[$((b - 1))]}; echo "BLOCK $b order: $order $(date -u +%FT%TZ)"; bs=$(date +%s)
  for cell in "${CELL_LIST[@]}"; do
    for pos in 1 2; do
      arm=${order:$((pos - 1)):1}; tag="${PAIR}_b${b}_${arm}_$(cell_tag "$cell")"
      line=$(run_proc "$arm" "$cell" "$tag" "$b" "$pos" "$order"); rc=$?
      printf '%s\n' "$line" >> "$BL"
      if [ "$rc" != 0 ]; then
        stop_line invalid_process "$b" "$tag"
        echo "STAGE stop block $b arm $arm cell $cell: process not valid (stop_reasons in the last process line of $BL) $(date -u +%FT%TZ)"; exit 1
      fi
    done
  done
  last=$(( $(date +%s) - bs )); echo "BLOCK $b finished seconds=$last $(date -u +%FT%TZ)"
done
if [ "$MODE" = pilot ]; then  # one block: no verdict, the walls are the product
  PW=$("$PY" "$SS" wall "$BL" --cells "$CELLS_COMMA"); rc=$?
  echo "STAGE pilot finished rc=$rc block_wall_s=$PW blocks=$BL $(date -u +%FT%TZ)"; exit "$rc"
fi
STATS_ARGS=(--expect-blocks "$BLOCKS" --primary "$PRIMARY"); [ -n "${RERUN_OF:-}" ] && STATS_ARGS+=(--rerun-of "$RERUN_OF")
"$PY" "$SS" stats "$BL" --out "$P/stats.json" "${STATS_ARGS[@]}" "${PDRY[@]}"
rc=$?
echo "STAGE all finished rc=$rc blocks=$BL stats=$P/stats.json $(date -u +%FT%TZ)"
exit "$rc"
