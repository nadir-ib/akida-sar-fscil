#!/usr/bin/env bash
# Addendum V7-M real run (Stage 2; NOT run in Stage 1). Preconditions: FREEZE_M.sha256 written by freeze_m.py, its hash
# timestamped (OpenTimestamps .ots + FreeTSA .tsr next to it), all addendum tests passed. Order (V7 §15.3 adapted):
# arrays (first read of 15 deg images) -> fine-tune -> backbone check -> occupancy grid (chip) -> C-lite choice ->
# binary extraction (chip) -> continuous extraction (CPU) -> host tuning -> software arms -> chip arm F -> chip replay
# (trials 0-2) -> replay check -> host heads -> analysis. Every step is skipped when its output exists; retries only on
# a signal (rc > 128), a timeout (rc 124) or a held chip lock / absent device (rc 75), as V7 §15.1: at most 5 attempts per
# chip step and 3 per CPU step; per-attempt timeouts 2 h chip, 8 h fine-tune and host-head runs, 4 h arrays, continuous
# extraction, host tuning and software arms, 10 min C-lite choice (and the host-only replay check). Chip steps take
# runs_v7/chip.lock themselves (v7_common.chip_lock) and wait up to V7_CHIP_WAIT s. Nothing is written under runs_v7/
# except that lock. After every successful step the SHA-256 of each file it wrote (run tree and evidence folder; no
# checkpoints, logs, partial or temp files) is appended to RESULT_HASHES.sha256; the logs are hashed once at the end.
set -uo pipefail
R=/home/umut/DEV/Radar-Classification
PY=/home/umut/DEV/neuromorphic/venv/bin/python
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3 TF_USE_LEGACY_KERAS=1
EV=$R/docs/paper/evidence/v7_addendum/mstar; FZ=$EV/FREEZE_M.sha256
for x in "$FZ" "$FZ.ots" "$FZ.tsr"; do [ -s "$x" ] || { echo "precondition: missing $x (freeze + OTS + FreeTSA)"; exit 2; }; done
taskset -c 0-3,6-31 "$PY" "$R/exp/addendum_mstar/mstar_common.py" verify || { echo "addendum freeze check failed"; exit 2; }
RUN=$R/runs_v7_addendum_mstar/MSTAR; LOG=$RUN/logs; mkdir -p "$LOG"
X=$R/exp/addendum_mstar

HL=$EV/RESULT_HASHES.sha256

hash_new() {   # hash_new MARKER LOGNAME: append sha256 of every file written since MARKER
  ( echo "# step $2 $(date -u +%FT%TZ)"
    cd "$R" && find "${RUN#$R/}" "${EV#$R/}" -type f -newer "$1" ! -path '*/ckpt/*' ! -path '*/logs/*' \
      ! -name '.part_*' ! -name '.tmp*' ! -name 'RESULT_HASHES.sha256' -print0 | sort -z | xargs -0 -r sha256sum
  ) >> "$HL"
}

step() {   # step OUT LOGNAME TIMEOUT TRIES cmd...
  local out=$1 lg=$2 to=$3 tries=$4; shift 4
  [ -e "$out" ] && return 0
  local mark="$LOG/.mark_$lg"; touch "$mark"; sleep 1
  for t in $(seq 1 "$tries"); do
    echo "### $(date -u +%FT%TZ) try $t: $*" >> "$LOG/$lg.log"
    timeout -k 60 "$to" taskset -c 0-3,6-31 "$PY" "$@" >> "$LOG/$lg.log" 2>&1; rc=$?
    if [ $rc -eq 0 ]; then
      [ -e "$out" ] || { echo "step rc=0 but no output $out: $*"; exit 1; }
      hash_new "$mark" "$lg"; rm -f "$mark"; return 0
    fi
    if [ $rc -le 128 ] && [ $rc -ne 75 ] && [ $rc -ne 124 ]; then echo "step failed rc=$rc: $* (see $LOG/$lg.log)"; exit 1; fi
  done
  echo "step failed after $tries tries: $*"; exit 1
}
CHIP="2h 5"; CPU4="4h 3"; CPU8="8h 3"; SHORT="10m 3"

step "$RUN/arrays.meta.json" arrays $CPU4 "$X/build_arrays.py" --require-freeze
step "$RUN/B1ft/manifest.json" finetune $CPU8 "$X/finetune.py" --require-freeze
taskset -c 0-3,6-31 "$PY" "$X/mstar_common.py" check-backbone || { echo "backbone predates the addendum freeze"; exit 1; }
for c in 0.125 0.25 0.5 0.75 1.0; do
  step "$RUN/occ/occ_$c.json" "occ_$c" $CHIP "$R/exp/extract_features_v7.py" "$RUN" --train-only --ceil $c --out "$RUN/occ/occ_$c.json" --require-freeze
done
step "$RUN/occ/clite_choice.json" clite $SHORT "$R/exp/extract_features_v7.py" --choose "$RUN/occ" --require-freeze
step "$RUN/feat/f_clite.json" extract $CHIP "$R/exp/extract_features_v7.py" "$RUN" --clite "$RUN/occ/clite_choice.json" --out "$RUN/feat/f_clite.npz" --require-freeze
step "$RUN/feat/c_cont.npz" extract_cont $CPU4 "$R/exp/extract_continuous_v7.py" "$RUN" --out "$RUN/feat/c_cont.npz" --require-freeze
F=$RUN/feat/f_clite.npz
step "$RUN/host/host_tuning.json" host_tune $CPU4 "$X/host_mstar.py" "$F" --out-dir "$RUN/host" --tune --require-freeze
for a in F_sw F_sw_alt; do
  step "$RUN/arms/$a.json" "$a" $CPU4 "$X/fscil_mstar.py" "$F" --arm $a --out-dir "$RUN/arms" --require-freeze
done
step "$RUN/arms/F.json" F $CHIP "$X/fscil_mstar.py" "$F" --arm F --out-dir "$RUN/arms" --require-freeze
step "$RUN/replay/F.json" F_replay $CHIP "$X/fscil_mstar.py" "$F" --arm F --repeats 3 --out-dir "$RUN/replay" --require-freeze
step "$RUN/replay/replay_result.json" replay_check $SHORT "$X/replay_check.py"
step "$RUN/host/host_aug.json" host_aug $CPU8 "$X/host_mstar.py" "$F" --out-dir "$RUN/host" --aug-shots --require-freeze
step "$RUN/host/host_plain.json" host_plain $CPU8 "$X/host_mstar.py" "$F" --out-dir "$RUN/host" --require-freeze
step "$EV/mstar_result.json" analysis $CPU4 "$X/analyze_mstar.py" --require-freeze
( echo "# logs $(date -u +%FT%TZ)"; cd "$R" && find "${LOG#$R/}" -type f -name '*.log' -print0 | sort -z | xargs -0 -r sha256sum ) >> "$HL"
echo "addendum V7-M done $(date -u +%FT%TZ)"
