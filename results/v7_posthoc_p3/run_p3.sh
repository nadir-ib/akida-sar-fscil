#!/usr/bin/env bash
# Main-session runner for P3 (frozen spec §5). Logs to evidence/v7_posthoc_p3/logs/.
set -uo pipefail
cd /home/umut/DEV/Radar-Classification
PY="/home/umut/DEV/neuromorphic/venv/bin/python"; PRE="env CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31"
L=docs/paper/evidence/v7_posthoc_p3/logs
run(){ echo "[$(date -u +%FT%TZ)] start $1" >> $L/runner.log; $PRE $PY exp/$1 > $L/${1%.py}.log 2>&1; rc=$?; echo "[$(date -u +%FT%TZ)] end $1 rc=$rc" >> $L/runner.log; return $rc; }
run v7_posthoc_p3_tune_rule.py & a=$!
run v7_posthoc_p3_tune_host.py & b=$!
run v7_posthoc_p3_mech.py & c=$!
wait $a || { echo FAIL tune_rule >> $L/runner.log; exit 1; }
wait $b || { echo FAIL tune_host >> $L/runner.log; exit 1; }
wait $c || { echo FAIL mech >> $L/runner.log; exit 1; }
run v7_posthoc_p3_proto.py || { echo FAIL proto >> $L/runner.log; exit 1; }
df -h / | tail -1 >> $L/runner.log
run v7_posthoc_p3_test.py || { echo FAIL test >> $L/runner.log; exit 1; }
run v7_posthoc_p3_analyze.py || { echo FAIL analyze >> $L/runner.log; exit 1; }
echo ALL_DONE >> $L/runner.log
