#!/usr/bin/env bash
# Measurement-harness reproduction entry of the package qwen4-35b-a3b-fp8-rngd-2chip-mtp-k1-exp-0.1 (EXPERIMENTAL, UNCERTIFIED).
# Lives in the package root; every path below is relative to that root (the script resolves it from its own location). Nothing is written inside the package.
#
#   bash reproduce.sh smoke            3 processes (about 5 min + package sha check): arm B live MTP A0@1 and B0@1 (n-req 2, warm-up 1, --ensure),
#                                       arm A (sealed serve_bench b1) A0@1 (n-req 2, --ensure); every process is judged by s2_stats.py proc
#                                       (arm B: --off-ref, --expect-mtp live, --require-shapes; compile cache file count equal before / after = miss 0),
#                                       then `sha256sum -c SHA256SUMS` and an unchanged file list prove that the package itself did not change. rc 1 if anything failed.
#   bash reproduce.sh block [N]        N blocks (default 1, at most 12) of the S2-T structure: cells A0@1 B0@1 H@1, in every cell one arm-A and one arm-B process in the
#                                       block's AB / BA order (the first N entries of ORDER_S2_12 of harness/PREREG_slice2.md, read by s2_stats.py order). One line per
#                                       process in OUT_DIR/blocks.jsonl at once; the first invalid process stops the run (rc 1). Then summarize_blocks.py prints the per
#                                       cell block ratios s_k = TPOT_A / TPOT_B and the acceptance rate. NOT A VERDICT.
#   bash reproduce.sh measure          the 12-block measurement (about 2.2 h) + `s2_stats.py stats` = the pre-registered verdict (GO / MISS / *_RERUN / INVALID / INCOMPLETE).
#   bash reproduce.sh verify           only `sha256sum -c SHA256SUMS` (reads the whole package, tens of GB).
#
# env: PY       python of an environment with furiosa-torch 2026.6.0b0 (+ tcl and kernels 2026.6.0b0) on a RNGD host with 2 free cards (default python3; the DRY mode needs
#               no furiosa and no torch). OUT_DIR  result directory (default ./runs); it must not be inside the package (refused) and a PKG-external path is recommended.
#               PROC_TIMEOUT seconds per process (1800). DRY=1  CPU pipeline test, never a measurement: arm B s2_bench --fake, arm A serve_bench --dry-schedule (the same
#               arguments as the DRY branch of harness/run_s2_pair.sh; DRY_OUT_LEN 12, DRY_NREQ 4, DRY_A_MS 0.2, DRY_B_MS 0.3), its own fake off reference in OUT_DIR.
#               PIN_CHECK  1 / 0: verify the sha256 pin of the measurement (ref/PREREG_slice2_T.sha256, paths mapped to this layout) before the first process
#               (default 1, 0 with DRY=1). ORDER_KEY  block order line of PREREG_slice2.md (default ORDER_S2_12; ORDER_S2_12_RERUN = the replication order).
#
# Differences to harness/run_s2_pair.sh (kept there byte for byte, reference only): no preflight.py / status.py gate, no longjob_check.py, no job meta (JOB_DIR timeout_s) and no
# pilot requirement: those are server-side bookkeeping of the original lab (/root/ksh/tools). The budget guard is dropped, so give the process a long enough limit yourself.
# The arguments of both arms are the ones of run_s2_pair.sh armA_args / armB_args; only the paths differ and are passed explicitly (--code-root --cache-dir --sdk-layout
# --snapshot --input-set --levers-env --off-ref --out-root --failure-dir). Both arms use code/ (see README: code/ = the sealed arm-A code + 9 MTP files that arm A never reads).
set -uo pipefail
MODE=${1:-}
case "$MODE" in smoke|block|measure|verify) ;; *) echo "usage: [PY=python3] [OUT_DIR=./runs] [DRY=1] bash reproduce.sh smoke | block [N] | measure | verify" >&2; exit 2 ;; esac
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT_DIR=${OUT_DIR:-$PWD/runs}
PY=${PY:-python3}
PROC_TIMEOUT=${PROC_TIMEOUT:-1800}
DRY=${DRY:-0}
PIN_CHECK=${PIN_CHECK:-$([ "$DRY" = 1 ] && echo 0 || echo 1)}
ORDER_KEY=${ORDER_KEY:-ORDER_S2_12}
BLOCKS=${2:-1}; [ "$MODE" = measure ] && BLOCKS=12

H=$PKG/harness; SS=$H/s2_stats.py; SB=$H/s2_bench.py
CA=$PKG/code; CB=$PKG/code; SERVE=$CA/bench/serve_bench.py
CCA=$PKG/cache/armA; CCB=$PKG/cache/armB
SDK=$PKG/weights/sdk_layout; SNAP=$PKG/snapshot; LEV=$PKG/levers/on14.env; INPUTS=$PKG/inputs
OFFREF=$PKG/ref/s2_off_tokens.json
CELLS_ALL=("A0@1" "B0@1" "H@1")

utc() { date -u +%FT%TZ; }
stage() { echo "STAGE $1 $(utc)"; }
refuse() { echo "STAGE refused: $* $(utc)" >&2; exit 2; }

[ -d "$PKG/harness" ] && [ -f "$PKG/SHA256SUMS" ] || refuse "$PKG is not a package root (no harness/ or SHA256SUMS)"
if [ "$MODE" = verify ]; then
  stage "sha_check start"; ( cd "$PKG" && sha256sum -c SHA256SUMS --quiet ); rc=$?; stage "sha_check finished rc=$rc"; exit "$rc"
fi
case "$BLOCKS" in ''|*[!0-9]*) refuse "block count '$BLOCKS' is not an integer" ;; esac
[ "$BLOCKS" -ge 1 ] && [ "$BLOCKS" -le 12 ] || refuse "block count $BLOCKS not in 1..12"
mkdir -p "$OUT_DIR" || refuse "cannot create OUT_DIR $OUT_DIR"
OUT=$(cd "$OUT_DIR" && pwd -P); PKGR=$(cd "$PKG" && pwd -P)
case "$OUT/" in "$PKGR"/*) refuse "OUT_DIR $OUT is inside the package $PKGR (the package must stay unchanged)" ;; esac

# ---- environment of every process (KN-013: profile level before the furiosa import; 4 CPU threads; no .pyc inside the package)
export FURIOSA_TORCH_PROFILE=warn PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
# the kernels read the snapshot config through these variables (kernels/ple.py:251,420, indexer.py:392, bf16_variants.py:1199); their default is a server path
export T103_SNAPSHOT=$SNAP QWEN4_SNAPSHOT=$SNAP

if [ "$DRY" = 1 ]; then
  DRYA=(--dry-schedule --dry-decode-ms "${DRY_A_MS:-0.2}"); DRYB=(--fake --fake-round-ms "${DRY_B_MS:-0.3}"); PDRY=(--dry); OFFREF=$OUT/dry_off_tokens.json
else DRYA=(); DRYB=(); PDRY=(); fi
FAILA=$OUT/compile_failures/serve_bench; FAILB=$OUT/compile_failures/s2_bench

out_len_of() { if [ "$DRY" = 1 ]; then echo "${DRY_OUT_LEN:-12}"; else case "$1" in H@1) echo 256 ;; *) echo 128 ;; esac; fi; }
nreq_rule() { if [ "$DRY" = 1 ]; then echo "${DRY_NREQ:-4}"; else echo rule; fi; }
off_nreq() { case "$1" in H@1) echo 28 ;; *) echo 2 ;; esac; }
cell_tag() { echo "${1//@/_}"; }
cache_files() { find "$1" -type f 2>/dev/null | wc -l; }
smi_ps() { if command -v furiosa-smi >/dev/null 2>&1; then { furiosa-smi ps 2>&1 || true; } | tr '\n' ' '; else echo n/a; fi; }
pkg_list() { ( cd "$PKG" && find . -type f | LC_ALL=C sort | sha256sum | cut -d' ' -f1 ); }

# arm A: serve_bench b1, run_s2_pair.sh armA_args + the explicit package paths
armA_args() {  # $1 cell $2 n-req
  ARM_A=(--engine b1 --cells "$1")
  COMMON_A=(--code-root "$CA" --cache-dir "$CCA" --sdk-layout "$SDK" --snapshot "$SNAP" --levers-env "$LEV" --input-set "$INPUTS" --out-len "$(out_len_of "$1")" --n-req "$2"
            --sampler off --idle-s 0 --post-load-s 0 --nan-check on --max-consec-fail 5 --failure-dir "$FAILA" --out-root "$OUT/serve_bench" "${DRYA[@]}" --ensure)
}
# arm B: s2_bench, ONE cell, run_s2_pair.sh armB_args
armB_args() {  # $1 cell $2 n-req $3 ensure 1|0 $4 mtp live|off, rest extra
  local cell=$1 n=$2 ens=$3 mtp=$4; shift 4
  ARM_B=(--cell "$cell" --mtp "$mtp" --gdn u5v --out-len "$(out_len_of "$cell")" --code-root "$CB" --cache-dir "$CCB" --sdk-layout "$SDK" --snapshot "$SNAP" --levers-env "$LEV"
         --input-set "$INPUTS" --n-req "$n" --max-consec-fail 5 --failure-dir "$FAILB" --out-root "$OUT/s2_bench" "${DRYB[@]}" "$@")
  [ "$mtp" = live ] && ARM_B+=(--off-ref "$OFFREF")
  [ "$ens" = 1 ] && ARM_B+=(--ensure)
  return 0
}

# one process judged by s2_stats.py proc. $1 arm $2 cell $3 tag $4 block $5 pos $6 order $7 n-req [$8... extra s2_stats proc args]
# result: PROC_LINE (the proc json line), PROC_RC (process rc), PROC_VALID (s2_stats rc 0), CF0 / CF1 (compile cache files before / after)
PROC_LINE=""; PROC_RC=0; PROC_VALID=1; CF0=0; CF1=0
run_proc() {
  local arm=$1 cell=$2 tag=$3 blk=$4 pos=$5 order=$6 nreq=$7 cc t0 rc ol bench; shift 7
  local extra=("$@") blkargs=()
  ol=$(out_len_of "$cell")
  [ -n "$blk" ] && blkargs=(--block "$blk" --pos "$pos" --order "$order")
  if [ "$arm" = A ]; then
    armA_args "$cell" "$nreq"; cc=$CCA; [ -s "$OFFREF" ] && extra+=(--off-ref "$OFFREF")
    CF0=$(cache_files "$cc"); t0=$(date +%s.%N); echo "STAGE $tag start $(utc) furiosa-smi-ps: $(smi_ps)" >&2
    nice -n 10 timeout --kill-after=30s "${PROC_TIMEOUT}s" "$PY" "$SERVE" "${ARM_A[@]}" "${COMMON_A[@]}" --process-tag "$tag" >&2
    rc=$?; bench=$OUT/serve_bench/$tag/bench.jsonl
  else
    armB_args "$cell" "$nreq" 1 live --warmup 1; cc=$CCB; extra+=(--off-ref "$OFFREF" --expect-mtp live)
    CF0=$(cache_files "$cc"); t0=$(date +%s.%N); echo "STAGE $tag start $(utc) furiosa-smi-ps: $(smi_ps)" >&2
    nice -n 10 timeout --kill-after=30s "${PROC_TIMEOUT}s" "$PY" "$SB" "${ARM_B[@]}" --process-tag "$tag" >&2
    rc=$?; bench=$OUT/s2_bench/$tag/s2.jsonl
  fi
  CF1=$(cache_files "$cc"); echo "STAGE $tag finished rc=$rc $(utc)" >&2
  PROC_LINE=$("$PY" "$SS" proc --arm "$arm" --cell "$cell" --bench "$bench" --tag "$tag" --rc "$rc" --out-len "$ol" "${blkargs[@]}" --t0 "$t0" --t1 "$(date +%s.%N)" \
    --cache-files "$CF0" "$CF1" "${extra[@]}" "${PDRY[@]}")
  PROC_VALID=$?; PROC_RC=$rc
}

# DRY only: the fake off reference (run_s2_pair.sh greedy-check, DRY branch) of the cells in use
make_dry_off() {
  local cell tag rcs=0
  for cell in "$@"; do
    tag="dry_off_$(cell_tag "$cell")"
    armB_args "$cell" "$(off_nreq "$cell")" 0 off --warmup 1
    stage "$tag start"
    "$PY" "$SB" "${ARM_B[@]}" --process-tag "$tag" >&2 || { rcs=1; continue; }
    "$PY" "$SS" record-off --bench "$OUT/s2_bench/$tag/s2.jsonl" --cell "$cell" --out "$OFFREF" "${PDRY[@]}" >> "$OUT/dry_off_record.jsonl" || rcs=1
    stage "$tag finished"
  done
  return $rcs
}
need_off() {
  local c
  for c in "$@"; do "$PY" "$SS" offcheck --off-ref "$OFFREF" --cell "$c" --out-len "$(out_len_of "$c")" || refuse "off reference $OFFREF lacks cell $c"; done
}
need_inputs() {
  local c; for c in "$@"; do test -s "$INPUTS/inputs_${c:0:1}.json" || refuse "no $INPUTS/inputs_${c:0:1}.json"; done
}
# the pin of the measured files (ref/PREREG_slice2_T.sha256, written for the lab layout): map its paths to this package and check them from harness/
pin_check() {
  local pin=$PKG/ref/PREREG_slice2_T.sha256
  test -s "$pin" || { echo "pin file $pin missing" >&2; return 1; }
  sed -e 's#  code/#  ../code/#' -e 's#  out/s2_inputs/#  ../inputs/#' -e 's#  \.\./task107/on14\.env$#  ../levers/on14.env#' "$pin" | ( cd "$H" && sha256sum -c --quiet - )
}
code_sha_check() {  # run_s2_pair.sh:61-65 (sealed arm-A files); not in DRY (the DRY code root is a local engine copy)
  ( cd "$CA" && sha256sum -c --quiet - <<'EOF'
a01e4c8d8831ea15aece5a27993c6aad51f75851579edc1ccebaa1b8a90cb6bb  engine/engine.py
6f3886b98efe47685649f7ae4df864c3051166e2ff82f63fdc038decab2cb36b  engine/batch_engine_a.py
914dec93ea36b87bb22bb6bf2485c668d8fbdc990c508f9ec2a911c5f6101d0e  engine/warmup_a.py
6d4420832b47cc6ec5a91b03e842cb3694f2815e4a59d66dca77686098e2d4c7  bench/serve_bench.py
EOF
  )
}

echo "package $PKGR mode=$MODE dry=$DRY out=$OUT py=$PY"
if [ "$DRY" != 1 ]; then
  stage "code_sha start"; code_sha_check; rc=$?; stage "code_sha finished rc=$rc"; [ "$rc" = 0 ] || exit 1
fi
if [ "$PIN_CHECK" = 1 ]; then stage "pin_check start"; pin_check; rc=$?; echo "SMOKE_PIN rc=$rc"; stage "pin_check finished rc=$rc"; [ "$rc" = 0 ] || exit 1; fi

# ======================================================================================================================= smoke
if [ "$MODE" = smoke ]; then
  SM=$OUT/smoke.jsonl; [ ! -e "$SM" ] || refuse "$SM exists (use a new OUT_DIR)"
  SMOKE_CELLS=("A0@1" "B0@1")
  need_inputs "${SMOKE_CELLS[@]}"
  [ "$DRY" = 1 ] && { make_dry_off "${SMOKE_CELLS[@]}" || refuse "fake off reference"; }
  need_off "${SMOKE_CELLS[@]}"
  L0=$(pkg_list); fails=0
  shp=(--require-shapes); [ "$DRY" = 1 ] && shp=()   # the fake model has no shape table
  smoke_one() {  # $1 arm $2 cell
    local arm=$1 cell=$2 tag="smoke_${1}_$(cell_tag "$2")" ex=() rec
    [ "$arm" = B ] && ex=("${shp[@]}")
    run_proc "$arm" "$cell" "$tag" "" "" "" 2 "${ex[@]}"
    printf '%s\n' "$PROC_LINE" | cut -c1-400
    rec=$(PROC_LINE=$PROC_LINE "$PY" -c 'import json, os, sys
a = sys.argv
try:
    row = json.loads(os.environ["PROC_LINE"])
except ValueError:
    row = {}
n0, n1 = int(a[5]), int(a[6])
print(json.dumps({"kind": "smoke_proc", "tag": a[1], "arm": a[2], "cell": a[3], "rc": int(a[4]), "valid": bool(row.get("valid")), "cache_files": [n0, n1], "cache_unchanged": n0 == n1,
                  "stop_reasons": row.get("stop_reasons", ["no proc line"]), "tpot_ms": row.get("value_ms")}))' "$tag" "$arm" "$cell" "$PROC_RC" "$CF0" "$CF1")
    echo "$rec" >> "$SM"; echo "SMOKE_PROC $rec"
    if [ "$PROC_RC" != 0 ] || [ "$PROC_VALID" != 0 ] || [ "$CF0" != "$CF1" ]; then fails=$((fails + 1)); fi
  }
  smoke_one B "A0@1"; smoke_one B "B0@1"; smoke_one A "A0@1"
  stage "sha_check start"; ( cd "$PKG" && sha256sum -c SHA256SUMS --quiet ); src=$?; echo "SMOKE_SHA rc=$src"; stage "sha_check finished rc=$src"
  L1=$(pkg_list); lrc=0; [ "$L0" = "$L1" ] || lrc=1; echo "SMOKE_FILELIST rc=$lrc"
  [ "$src" = 0 ] || fails=$((fails + 1)); [ "$lrc" = 0 ] || fails=$((fails + 1))
  echo "SMOKE_RESULT $([ "$fails" = 0 ] && echo PASS || echo FAIL) failures=$fails"; stage "smoke finished rc=$([ "$fails" = 0 ] && echo 0 || echo 1)"
  [ "$fails" = 0 ] && exit 0 || exit 1
fi

# ======================================================================================================================= block / measure
CELL_LIST=("${CELLS_ALL[@]}")
BL=$OUT/blocks.jsonl; [ ! -e "$BL" ] || refuse "$BL exists (use a new OUT_DIR)"
need_inputs "${CELL_LIST[@]}"
[ "$DRY" = 1 ] && { make_dry_off "${CELL_LIST[@]}" || refuse "fake off reference"; }
need_off "${CELL_LIST[@]}"
test -s "$LEV" || refuse "no levers file $LEV"
ORD=$("$PY" "$SS" order --prereg "$H/PREREG_slice2.md" --key "$ORDER_KEY") || refuse "order line $ORDER_KEY of PREREG_slice2.md missing / not the seeded generator output"
read -r -a ORDER <<< "$ORD"
[ "${#ORDER[@]}" = 12 ] || refuse "$ORDER_KEY has ${#ORDER[@]} entries"
{ echo "utc $(utc) mode=$MODE blocks=$BLOCKS cells=${CELL_LIST[*]} order=${ORDER[*]:0:$BLOCKS} dry=$DRY"; echo "loadavg $(cat /proc/loadavg 2>/dev/null)"
  echo "--- furiosa-smi ps"; furiosa-smi ps 2>&1 || true; } > "$OUT/env_start.txt"
stop_line() { printf '{"kind": "stop", "reason": "%s", "block": %d, "tag": "%s", "utc": "%s"}\n' "$1" "$2" "$3" "$(utc)" >> "$BL"; }
echo "ORDER $ORDER_KEY blocks=$BLOCKS ${ORDER[*]:0:$BLOCKS} cells=${CELL_LIST[*]}"
for b in $(seq 1 "$BLOCKS"); do
  order=${ORDER[$((b - 1))]}; echo "BLOCK $b order: $order $(utc)"; bs=$(date +%s)
  for cell in "${CELL_LIST[@]}"; do
    for pos in 1 2; do
      arm=${order:$((pos - 1)):1}; tag="blk_b${b}_${arm}_$(cell_tag "$cell")"
      run_proc "$arm" "$cell" "$tag" "$b" "$pos" "$order" "$(nreq_rule)"
      printf '%s\n' "$PROC_LINE" >> "$BL"
      if [ "$PROC_VALID" != 0 ]; then
        stop_line invalid_process "$b" "$tag"
        echo "STAGE stop block $b arm $arm cell $cell: process not valid (stop_reasons in the last line of $BL) $(utc)"; exit 1
      fi
    done
  done
  echo "BLOCK $b finished seconds=$(( $(date +%s) - bs )) $(utc)"
done
if [ "$MODE" = block ]; then
  "$PY" "$PKG/summarize_blocks.py" "$BL"; rc=$?; stage "block finished rc=$rc blocks=$BL"; exit "$rc"
fi
"$PY" "$SS" stats "$BL" --out "$OUT/stats.json" --expect-blocks "$BLOCKS" --primary A0@1 "${PDRY[@]}"; rc=$?
echo "STAGE all finished rc=$rc blocks=$BL stats=$OUT/stats.json $(utc)"
"$PY" "$PKG/summarize_blocks.py" "$BL" || true
exit "$rc"
