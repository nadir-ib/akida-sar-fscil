#!/bin/bash
# V7-E2 night run (CPU-busy control) on the VENTUNO Q (board clock is UTC). Waits until START_UTC (HH:MM), makes the board quiet,
# waits for load < 0.30 (at most 15 min), runs run_ve2.sh with the frozen settings, then restarts llama-server.
# Usage (detached): setsid nohup ~/radar/sched_ve2.sh 21:50 ~/radar/main_e2 > ~/radar/sched_e2.log 2>&1 &
set -u
START=$1; OUT=$2; CT=qwen3-8b
log() { echo "$(date -u +%FT%TZ) $*"; }
[ -e "$OUT" ] || [ -e "$OUT.gate" ] && { log "refusing: $OUT or $OUT.gate exists"; exit 2; }
now=$(date -u +%s); tgt=$(date -u -d "today $START" +%s); [ "$tgt" -le "$now" ] && tgt=$(date -u -d "tomorrow $START" +%s)
log "waiting until $(date -u -d @$tgt +%FT%TZ)"; sleep $((tgt - now))
log "quiet: closing firefox, stopping $CT"
pkill -u "$(id -u)" -x firefox; pkill -u "$(id -u)" -x firefox-bin; sleep 5
log "firefox left: $(pgrep -u "$(id -u)" -c -x firefox)"
was_running=$(docker inspect -f '{{.State.Running}}' $CT 2>/dev/null)
[ "$was_running" = "true" ] && docker stop $CT
log "llama-server running after stop: $(docker inspect -f '{{.State.Running}}' $CT 2>/dev/null)"
log "llama-server was_running=$was_running"
t0=$(date +%s); gate=ok
while :; do
  l=$(cut -d' ' -f1 /proc/loadavg)
  awk -v l="$l" 'BEGIN{exit !(l < 0.30)}' && break
  if [ $(( $(date +%s) - t0 )) -ge 900 ]; then gate="timeout load=$l"; break; fi
  sleep 15
done
log "load gate: $gate ($(cat /proc/loadavg))"; echo "$gate" > "$OUT.gate" 2>/dev/null || { mkdir -p "$OUT"; echo "$gate" > "$OUT.gate"; }
ps -eo pid,pcpu,comm --sort=-pcpu | head -8
~/radar/run_ve2.sh "$OUT" --rounds 6 --active-s 60 --idle-s 45
log "run finished: $(cat "$OUT/DONE" 2>/dev/null || echo NO_DONE_FILE)"
[ "$was_running" = "true" ] && docker start $CT && log "$CT restarted"
log "end"
