#!/bin/bash
# V8-C job on the VENTUNO Q (ADDENDUM_V8C.md section 5). Usage: run_v8c_board.sh JOB BACKBONE
#   JOB = B0prime (BACKBONE = B0prime) | bitcheck | FX | F
#   B0prime  V7-R2 replay (V7 fold 0, arm F, repeats 0-2): must PASS before any other job (out/B0prime/PASS)
#   bitcheck 2,500-row bit identity of trunk.fbz on the chip against the software features
#   FX       fallback chip extraction of every image (input in/<bb>_fx); first moves any earlier F output of the backbone
#            (out/<bb>/arms, F.rc*) to out/<bb>/superseded_sw/ so that F re-runs on the chip features (VERIFY M-2)
#   F        chip arm F on in/<bb>/f_clite.npz
# Layout: ~/radar/v8c/code (frozen copies + CODE_SHA256SUMS), in/<bb>, out/<bb>, lock/, logs/.
# Refuses on any hash mismatch or (F) without its gate; an existing result is final (rc 0 written; VERIFY R2-m2). Holds ~/akida_lock.sh for the whole job.
# Writes out/<bb>/<JOB>.rc. Pattern: exp/addendum_energy/run_ve2.sh.
set -u
JOB=$1; BB=$2; R=~/radar/v8c; IN=$R/in/$BB; OUT=$R/out/$BB; PY=~/radar-venv/bin/python
mkdir -p "$OUT" "$R/lock" "$R/logs"
LOG=$R/logs/${BB}_${JOB}.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
( cd $R/code && sha256sum -c --quiet CODE_SHA256SUMS ) >> "$LOG" 2>&1 || { log "code hash mismatch"; echo 90 > "$OUT/$JOB.rc"; exit 90; }
[ "$JOB" = FX ] && IN=$R/in/${BB}_fx
( cd "$IN" && sha256sum -c --quiet SHA256SUMS ) >> "$LOG" 2>&1 || { log "input hash mismatch"; echo 91 > "$OUT/$JOB.rc"; exit 91; }
if [ "$JOB" != B0prime ] && [ ! -e $R/out/B0prime/PASS ]; then log "refusing $JOB: no B0' PASS"; echo 94 > "$OUT/$JOB.rc"; exit 94; fi
case $JOB in
  B0prime)
    [ -e "$OUT/b0prime_result.json" ] && { log "B0' result exists: final"; [ -e "$OUT/$JOB.rc" ] || echo 0 > "$OUT/$JOB.rc"; exit 0; }
    timeout 1h ~/akida_lock.sh radar-clasification taskset -c 0-6 $PY $R/code/v8c_board_b0prime.py "$IN" "$OUT" "$R/lock" >> "$LOG" 2>&1
    RC=$?;;
  bitcheck)
    [ -e "$OUT/bitcheck_result.json" ] && { log "bitcheck result exists: final"; [ -e "$OUT/$JOB.rc" ] || echo 0 > "$OUT/$JOB.rc"; exit 0; }
    timeout 2h ~/akida_lock.sh radar-clasification taskset -c 0-6 $PY $R/code/v8c_board_bitcheck.py "$IN" >> "$LOG" 2>&1
    RC=$?; [ -e "$IN/bitcheck_result.json" ] && cp "$IN/bitcheck_result.json" "$OUT/";;
  FX)
    [ -e "$OUT/FX_DONE" ] && { log "FX_DONE exists: final"; [ -e "$OUT/$JOB.rc" ] || echo 0 > "$OUT/$JOB.rc"; exit 0; }
    if [ -e "$OUT/arms" ] || ls "$OUT"/F.rc* >/dev/null 2>&1; then   # earlier F on software features: set aside, never reused
      mkdir -p "$OUT/superseded_sw"; mv "$OUT/arms" "$OUT"/F.rc* "$OUT/superseded_sw/" 2>/dev/null
      log "moved earlier F output of $BB to superseded_sw/"
    fi
    timeout 6h ~/akida_lock.sh radar-clasification taskset -c 0-6 $PY $R/code/v8c_board_extract.py "$IN" "$OUT" >> "$LOG" 2>&1
    RC=$?;;
  F)
    mkdir -p "$OUT/arms"
    if [ -e $R/code/FX_ENABLED ]; then   # F-X: arm F only on the re-exported chip features
      [ -e "$IN/FX_FEATURES" ] && [ -e "$OUT/FX_DONE" ] || { log "refusing F: F-X enabled but no chip features for $BB"; echo 93 > "$OUT/$JOB.rc"; exit 93; }
    else
      grep -q '"PASS": true' "$OUT/bitcheck_result.json" 2>/dev/null || { log "refusing F: no PASS bit check"; echo 92 > "$OUT/$JOB.rc"; exit 92; }
    fi
    [ -e "$OUT/arms/F.json" ] && { log "F result exists: final"; [ -e "$OUT/$JOB.rc" ] || echo 0 > "$OUT/$JOB.rc"; exit 0; }
    # fscil_chip_v7 resumes from per-repeat checkpoints (out/<bb>/arms/ckpt) if a timed-out attempt is retried
    timeout 4h ~/akida_lock.sh radar-clasification taskset -c 0-6 $PY $R/code/v8c_arms.py "$IN/f_clite.npz" --arm F \
        --out-dir "$OUT/arms" --lock-dir "$R/lock" >> "$LOG" 2>&1
    RC=$?;;
  *) log "unknown job $JOB"; echo 2 > "$OUT/$JOB.rc"; exit 2;;
esac
echo $RC > "$OUT/$JOB.rc"; log "$JOB $BB rc=$RC"
exit $RC
