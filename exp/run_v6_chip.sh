#!/bin/bash
# FROZEN_PROTOCOL_V6 (md5 61a0221f) — cip: C-lite secimi, oznitelik, kollar C10/CR/V/F/K10/B0R + host kollari.
PY=/home/umut/DEV/neuromorphic/venv/bin/python
try() { local f=$1; shift; for i in 1 2 3 4 5; do [ -f "$f" ] && return 0; timeout 7200 "$@" >> $LOG 2>&1; done; [ -f "$f" ] || echo "BASARISIZ $f" >> $LOG; }
choose() {  # $1 grid json'lari dizini -> 0.17'ye en yakin (esitlikte kucuk)
  $PY -c "
import json,glob,sys
r=[json.load(open(f)) for f in glob.glob('$1/occ_*.json')]
r.sort(key=lambda x:(abs(x['occupancy_train']-0.17), x['ceil'])); print(r[0]['ceil'])"; }
one() {  # $1 kosu dizini, $2 cases, $3 reps, $4 ek bayrak (fixed-order)
  local d=$1 CASES=$2 REP=$3 EXTRA=$4 E=$1/v6; mkdir -p $E/occ_b1 $E/occ_b0; LOG=$E/chip.log
  until [ -f $d/PREP_OK ]; do sleep 30; done
  for c in 0.125 0.25 0.5 0.75 1.0; do try $E/occ_b1/occ_$c.json $PY exp/extract_features_v6.py $d --backbone B1ft --model $d/B1ft --ceil $c --train-only --out $E/occ_b1/occ_$c.json; done
  for c in 0.5 1.0 1.5 2.0 2.5 3.0 3.75; do try $E/occ_b0/occ_$c.json $PY exp/extract_features_v6.py $d --backbone B0f --model $d/B0 --ceil $c --train-only --out $E/occ_b0/occ_$c.json; done
  C1=$(choose $E/occ_b1); C0=$(choose $E/occ_b0); echo "{\"B1ft\": $C1, \"B0f\": $C0}" > $E/clite_choice.json
  try $E/f_b1_clite.npz $PY exp/extract_features_v6.py $d --backbone B1ft --model $d/B1ft --ceil $C1 --aug-np 4 --out $E/f_b1_clite.npz
  try $E/f_b1_1.0.npz $PY exp/extract_features_v6.py $d --backbone B1ft --model $d/B1ft --ceil 1.0 --out $E/f_b1_1.0.npz
  try $E/f_b0_clite.npz $PY exp/extract_features_v6.py $d --backbone B0f --model $d/B0 --ceil $C0 --out $E/f_b0_clite.npz
  A="--repeats $REP --cases $CASES --save-preds $EXTRA"
  try $E/C10.json $PY exp/fscil_chip_v6.py $E/f_b1_clite.npz --out $E/C10.json --npc 10 --w 30 $A
  try $E/CR.json  $PY exp/fscil_chip_v6.py $E/f_b1_clite.npz --out $E/CR.json --npc rule --w 30 $A
  try $E/F.json   $PY exp/fscil_chip_v6.py $E/f_b1_clite.npz --out $E/F.json --npc 10 --w vendor --aug-shots $A
  try $E/V.json   $PY exp/fscil_chip_v6.py $E/f_b1_1.0.npz --out $E/V.json --npc 1 --w vendor $A
  try $E/K10.json $PY exp/fscil_chip_v6.py $E/f_b1_1.0.npz --out $E/K10.json --npc 10 --w 30 $A
  try $E/B0R.json $PY exp/fscil_chip_v6.py $E/f_b0_clite.npz --out $E/B0R.json --npc rule --w 30 $A
  try $E/host.json     $PY exp/host_baselines.py $E/f_b1_clite.npz --out $E/host.json --w vendor --repeats $REP --cases $CASES $EXTRA
  try $E/host_aug.json $PY exp/host_baselines.py $E/f_b1_clite.npz --out $E/host_aug.json --w vendor --repeats $REP --cases $CASES --aug-shots $EXTRA
  date -Iseconds > $E/DONE
}
for f in 0 1 2 3 4 5 6 7; do one runs_v6/atr/EOC_f$f 1s,5s,10s,5q 5 ""; done
one runs_v6/mstar/MSTAR_fscil 5q 10 --fixed-order
for f in 0 1 2 3 4 5 6 7; do one runs_v6/atr/SOC_f$f 1s,5s,10s,5q 5 ""; done
echo CHIP_BITTI > runs_v6/chip_done
