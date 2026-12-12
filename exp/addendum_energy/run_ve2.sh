#!/bin/bash
# V7-E2 runner on the VENTUNO Q: sampler + workloads under the shared card lock. Usage: run_ve2.sh OUTDIR [runner args]
# Refuses an existing OUTDIR. The sampler is stopped on any exit; its liveness and exit code go into DONE.
set -u
OUT=$1; shift
[ -e "$OUT/events.jsonl" ] && { echo "refusing: $OUT/events.jsonl exists" >&2; exit 2; }
mkdir -p "$OUT"; cd ~/radar
sha256sum sampler2.py ve2_energy.py ve_energy.py v7_common.py run_ve2.sh sched_ve2.sh data/f_clite.npz > "$OUT/script_hashes.sha256"
rm -f "$OUT/STOP"
taskset -c 7 ~/radar-venv/bin/python sampler2.py "$OUT/power.txt" "$OUT/STOP" & SP=$!
trap 'touch "$OUT/STOP"' EXIT
sleep 3
kill -0 $SP 2>/dev/null || { echo "rc=99 sampler_dead_at_start" > "$OUT/DONE"; exit 99; }
timeout 3h ~/akida_lock.sh radar-clasification taskset -c 0-6 ~/radar-venv/bin/python ve2_energy.py data/f_clite.npz --out "$OUT/events.jsonl" "$@" > "$OUT/runner.log" 2>&1
RC=$?
kill -0 $SP 2>/dev/null && ALIVE=1 || ALIVE=0
touch "$OUT/STOP"; wait $SP; SRC=$?
echo "rc=$RC sampler_alive_at_end=$ALIVE sampler_rc=$SRC" > "$OUT/DONE"
