#!/bin/bash
# FROZEN_PROTOCOL_V6_PRE (md5 1a1f5c37) — SAMPLE s5..s9, B0, kollar R/O/V
PY=/home/umut/DEV/neuromorphic/venv/bin/python
F=docs/paper/evidence/v6pre/features; E=docs/paper/evidence/v6pre; mkdir -p $F
declare -A RUN=([5]=20260918_011635_CONF_s5 [6]=20260918_011901_CONF_s6 [7]=20260918_012214_CONF_s7 [8]=20260918_012449_CONF_s8 [9]=20260918_012812_CONF_s9)
try() { for i in 1 2 3 4 5; do [ -f "$1" ] && return 0; timeout 3600 "${@:2}" >> $E/run.log 2>&1; done; [ -f "$1" ] || echo "BASARISIZ $1" >> $E/run.log; }
for s in 5 6 7 8 9; do
  C=$($PY -c "import json;print(json.load(open('docs/paper/evidence/clite/s$s.json'))['chosen_ceil'])")
  for c in 3.75 $C 1.0; do try $F/s${s}_c$c.npz $PY exp/extract_features_v6.py runs/${RUN[$s]} --ceil $c --out $F/s${s}_c$c.npz; done
  try $E/R_s$s.json $PY exp/fscil_chip_v6.py $F/s${s}_c3.75.npz --out $E/R_s$s.json --npc 10 --w 30 --repeats 10 --save-preds
  try $E/O_s$s.json $PY exp/fscil_chip_v6.py $F/s${s}_c$C.npz --out $E/O_s$s.json --npc rule --w 30 --repeats 10 --save-preds
  try $E/V_s$s.json $PY exp/fscil_chip_v6.py $F/s${s}_c1.0.npz --out $E/V_s$s.json --npc 1 --w vendor --repeats 10 --save-preds
done
echo BITTI >> $E/run.log
