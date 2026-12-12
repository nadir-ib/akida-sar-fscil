#!/bin/bash
# V8-C board scheduler (ADDENDUM_V8C.md section 5.5; VERIFY_prefreeze M-2, M-3, M-5, m-11). Chains on files, not PIDs.
# Usage (detached; no arguments, every setting is frozen here; V8C_BOARD_ROOT/V8C_BOARD_RUN/V8C_POLL are for tests only):
#   setsid nohup ~/radar/v8c/code/sched_v8c_board.sh > ~/radar/v8c/logs/sched.log 2>&1 &
# Frozen rules:
#   * B0' (V7-R2 replay) runs first; no other job starts without out/B0prime/PASS. B0' FAIL ends the scheduler.
#   * Deadline: DEADLINE_H = 48 h after B0' starts (written once to out/DEADLINE). No job starts after it; running jobs
#     finish. Backbones that miss it are incomplete for every hypothesis (protocol section 9).
#   * Phase 1: bit checks of all 16 backbones, fixed order EOC_f0_s0..EOC_f7_s0, EOC_f0_s1..EOC_f7_s1 (each waits for its
#     export). Phase 2 (arm F) starts only when all 16 bit checks are final. If ANY bit check has "PASS": false, no F job
#     starts: out/HALT_F is written and the scheduler ends; the main session decides on F-X (logged in GATE_LOG). A bit
#     check that ends without a result after its attempts (crash, assertion, two rc 75) is "not completed": that backbone
#     is incomplete; it does not trigger F-X and does not halt the others.
#   * Phase 2: F in the fixed order s0 folds 0..7, then s1 folds 0..7; a backbone is started only when every backbone
#     before it in this order is final (so a stop can never pick which backbones get F).
#   * F-X mode (code/FX_ENABLED, set by the main session after a FAIL): phase 1 is FX of all 16 in the same order; phase 2
#     as above, with in/<bb>/FX_FEATURES in place of the bit-check PASS.
#   * STOP file ~/radar/v8c/STOP: only for a hardware or safety fault. Its first line must state the reason; the scheduler
#     copies it to out/STOP_USED with the time and ends; every use needs a DEVIATIONS_V8C entry.
#   * A job runs at most twice (second attempt only after rc 124 timeout, rc 75 lock/device, or rc > 128 signal).
#   * ABANDONED (VERIFY R2-B1): a backbone that failed permanently on the host gets in/<bb>/ABANDONED (written by
#     v8c_run.py, pushed by sync_v8c.sh). Phase 1 (and FX) treats it as final; phase 2 skips it. It is incomplete for every
#     hypothesis (protocol section 9).
#   * F-X deadline (VERIFY R2-M1): in F-X mode the 48 h deadline is replaced by DEADLINE_FX_H = 72 h after the first FX job
#     (out/DEADLINE_FX, written once).
set -u
R=${V8C_BOARD_ROOT:-~/radar/v8c}; RUN=${V8C_BOARD_RUN:-$R/code/run_v8c_board.sh}; DEADLINE_H=48; DEADLINE_FX_H=72; POLL=${V8C_POLL:-300}   # env overrides: tests only
log() { echo "$(date -u +%FT%TZ) $*"; }
finish() { touch $R/out/SCHED_END; log "scheduler end: $1"; exit 0; }
ORDER="$(for f in 0 1 2 3 4 5 6 7; do echo EOC_f${f}_s0; done) $(for f in 0 1 2 3 4 5 6 7; do echo EOC_f${f}_s1; done)"
final() {  # 0 if the job is finished for good (success, non-retryable failure, or two attempts used)
  local rcf=$R/out/$1/$2.rc
  [ -e "$rcf" ] || return 1
  local rc=$(cat "$rcf"); [ "$rc" = 0 ] && return 0
  [ -e "$rcf.try2" ] && return 0
  case $rc in 124|75) return 1;; esac; [ "$rc" -gt 128 ] 2>/dev/null && return 1; return 0
}
stopcheck() {
  if [ -e $R/STOP ]; then
    { echo "time $(date -u +%FT%TZ)"; head -1 $R/STOP; } > $R/out/STOP_USED; log "STOP used: $(head -1 $R/STOP)"; return 0
  fi
  local dl=$R/out/DEADLINE; [ -e $R/code/FX_ENABLED ] && dl=$R/out/DEADLINE_FX
  if [ -e $dl ] && [ $(date -u +%s) -ge $(cat $dl) ]; then log "deadline reached ($(basename $dl))"; return 0; fi
  return 1
}
runjob() {  # $1 job, $2 backbone; handles the one retry
  local job=$1 bb=$2
  if [ -e "$R/out/$bb/$job.rc" ]; then
    mv "$R/out/$bb/$job.rc" "$R/out/$bb/$job.rc.try1"; touch "$R/out/$bb/$job.rc.try2"
    [ "$job" = bitcheck ] && rm -f "$R/out/$bb/bitcheck_result.json"
  fi
  log "start $job $bb (load $(cut -d' ' -f1 /proc/loadavg))"; $RUN $job $bb; log "end $job $bb rc=$?"
  [ -e "$R/out/$bb/$job.rc" ] || { log "no rc file after $job $bb: waiting"; sleep $POLL; }   # R2-m2: never a busy loop
}
abandoned() { [ -e $R/in/$1/ABANDONED ] || [ -e $R/in/$1_fx/ABANDONED ]; }
mkdir -p $R/out/B0prime
# ---- B0'
until final B0prime B0prime; do
  [ -e $R/in/B0prime/READY ] || { sleep $POLL; continue; }
  stopcheck && finish "stopped (deadline or STOP)"
  [ -e $R/out/DEADLINE ] || echo $(( $(date -u +%s) + DEADLINE_H * 3600 )) > $R/out/DEADLINE
  runjob B0prime B0prime
done
[ -e $R/out/B0prime/PASS ] || finish "B0' did not PASS: no V8-C chip job runs (protocol section 9)"
log "B0' PASS; deadline $(date -u -d @$(cat $R/out/DEADLINE) +%FT%TZ)"
P1=bitcheck; GATEIN=READY; [ -e $R/code/FX_ENABLED ] && { P1=FX; GATEIN=READY_FX; }
# ---- phase 1: bit checks (or FX) of all 16, fixed order
for bb in $ORDER; do
  in=$R/in/$bb; [ $P1 = FX ] && in=$R/in/${bb}_fx
  until final $bb $P1; do
    abandoned $bb && { log "$bb ABANDONED on the host: final for $P1"; break; }
    stopcheck && finish "stopped (deadline or STOP)"
    [ -e $in/$GATEIN ] || { sleep $POLL; continue; }
    [ $P1 = FX ] && [ ! -e $R/out/DEADLINE_FX ] && echo $(( $(date -u +%s) + DEADLINE_FX_H * 3600 )) > $R/out/DEADLINE_FX
    runjob $P1 $bb
  done
done
if [ $P1 = bitcheck ]; then
  for bb in $ORDER; do
    if [ -e $R/out/$bb/bitcheck_result.json ] && ! grep -q '"PASS": true' $R/out/$bb/bitcheck_result.json; then
      echo "bit check FAIL: $bb $(date -u +%FT%TZ)" >> $R/out/HALT_F
    fi
  done
  [ -e $R/out/HALT_F ] && { log "bit-check FAIL: no F job starts; main session decides on F-X"; cat $R/out/HALT_F; exit 0; }
fi
# ---- phase 2: arm F, fixed order; each backbone only after all earlier ones are final
for bb in $ORDER; do
  abandoned $bb && { log "skip F $bb: ABANDONED"; continue; }
  if [ $P1 = bitcheck ]; then grep -q '"PASS": true' $R/out/$bb/bitcheck_result.json 2>/dev/null || { log "skip F $bb: bit check not completed"; continue; }
  else [ -e $R/out/$bb/FX_DONE ] || { log "skip F $bb: FX not completed"; continue; }; fi
  until final $bb F; do
    abandoned $bb && { log "skip F $bb: ABANDONED"; break; }   # R3-1: marker may arrive while waiting (F-X)
    stopcheck && finish "stopped (deadline or STOP)"
    if [ $P1 = FX ] && [ ! -e $R/in/$bb/FX_FEATURES ]; then sleep $POLL; continue; fi
    runjob F $bb
  done
done
log "all jobs final"; touch $R/out/SCHED_END
ls $R/out/*/*.rc 2>/dev/null | while read f; do echo "$f $(cat $f)"; done
