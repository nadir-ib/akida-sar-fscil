#!/bin/bash
# F2.2 D3 taramasi (KESIFSEL, SAMPLE dev 0/1/2, B1-ft, C-lite tavani) — PLAN_V3 §3.1
PY=/home/umut/DEV/neuromorphic/venv/bin/python; F=docs/paper/evidence/exploratory_v6/features; E=docs/paper/evidence/exploratory_v6/d3; mkdir -p $E
try() { for i in 1 2 3 4 5; do [ -f "$1" ] && return 0; timeout 3600 "${@:2}" >> $E/run.log 2>&1; done; [ -f "$1" ] || echo "BASARISIZ $1" >> $E/run.log; }
for s in 0 1 2; do
  for cfg in "ref 10 30 --calib" "rule rule 30 --calib" "wv 10 vendor --calib" "rulewv rule vendor --calib" "aug 10 30 --aug-shots" "augwv 10 vendor --aug-shots"; do
    set -- $cfg; try $E/$1_s$s.json $PY exp/fscil_chip_v6.py $F/B1ftC_s$s.npz --out $E/$1_s$s.json --npc $2 --w $3 ${@:4} --repeats 5 --cases 1s,5s,10s
  done
done
echo BITTI >> $E/run.log
