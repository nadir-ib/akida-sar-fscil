#!/usr/bin/env bash
# Addendum (b) real run, slice by slice (FOLDS="0" first, project, then FOLDS="1 2 3 4 5 6 7"; fallback FOLDS="0 1 2").
# Chip steps (build_slice --extract, arms F/F1) take runs_v7/chip.lock themselves and wait up to V7_CHIP_WAIT s.
# Every step is skipped when its output exists; build_slice resumes from feat/.part_*.npz after a crash.
# Retries only on a signal (toolchain segfault, rc > 128) or a held chip lock (rc 75), as exp/v7_data.run_step.
set -uo pipefail
R=/home/umut/DEV/Radar-Classification
PY=/home/umut/DEV/neuromorphic/venv/bin/python
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3
ADD=$R/docs/paper/evidence/v7_addendum/ADDENDUM_V7_joint.md
[ -f "$ADD" ] || { echo "missing $ADD (precondition P4: write and timestamp the addendum first)"; exit 2; }
AD=$R/docs/paper/evidence/v7_addendum; SH=$AD/ADDENDUM_V7_J.sha256
for x in "$SH" "$SH.ots" "$SH.tsr"; do [ -s "$x" ] || { echo "P4: missing $x (hash + OTS + FreeTSA required)"; exit 2; }; done
(cd "$R" && sha256sum --quiet -c "$SH") || { echo "P4: addendum or code changed since timestamp ($SH)"; exit 2; }
FOLDS=${FOLDS:-"0 1 2 3 4 5 6 7"}
LOG=$R/runs_v7_addendum/joint/logs; mkdir -p "$LOG"

step() {   # step OUT LOGNAME cmd...
  local out=$1 lg=$2; shift 2
  [ -f "$out" ] && return 0
  for t in 1 2 3 4 5; do
    echo "### $(date -Is) try $t: $*" >> "$LOG/$lg.log"
    taskset -c 0-3,6-31 "$PY" "$@" >> "$LOG/$lg.log" 2>&1; rc=$?
    if [ $rc -eq 0 ]; then [ -f "$out" ] && return 0; echo "step rc=0 but no output $out: $*"; exit 1; fi
    if [ $rc -le 128 ] && [ $rc -ne 75 ]; then echo "step failed rc=$rc: $* (see $LOG/$lg.log)"; exit 1; fi
  done
  echo "step failed after 5 tries: $*"; exit 1
}

for f in $FOLDS; do
  S=$R/runs_v7_addendum/joint/EOC_f$f; F=$S/feat/f_clite.npz
  step "${F%.npz}.json" "f${f}_extract" "$R/exp/addendum_joint/build_slice.py" --fold "$f" --extract --require-freeze
  for a in F F1; do
    step "$S/arms/$a.json" "f${f}_$a" "$R/exp/fscil_chip_v7.py" "$F" --arm $a --repeats 10 --cases 5s --out-dir "$S/arms" --require-freeze
  done
  for a in F_sw F1_sw; do
    step "$S/arms/$a.json" "f${f}_$a" "$R/exp/fscil_chip_v7.py" "$F" --arm $a --repeats 30 --cases 5s --out-dir "$S/arms" --require-freeze
  done
  step "$S/host/host_aug_ncm.json" "f${f}_ncm" "$R/exp/addendum_joint/ncm_aug.py" "$F" --repeats 30 --cases 5s --out-dir "$S/host"
  echo "fold $f done $(date -Is)"
done
