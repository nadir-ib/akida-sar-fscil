#!/bin/bash
# WARN-D1 / A13 / A5: ReLU tavani taramasi, DOGRULAMA dilimi uzerinde, KESIF bolmelerinde.
# Onaylayici bolmeler (5-9) bu taramada KULLANILMAZ.
set -uo pipefail
PY=/home/umut/DEV/neuromorphic/venv/bin/python
EXP=/home/umut/DEV/Radar-Classification/exp
OUT=/home/umut/DEV/Radar-Classification/docs/paper/evidence/relu_sweep
mkdir -p "$OUT"
for SPLIT in 0 1 2; do
  for MV in 2.0 3.75 6.0 -1; do
    for EQ in 30; do
      TAG="rs${MV}_e${EQ}_s${SPLIT}"
      D=$($EXP/retry.sh 8 $PY $EXP/stage1_float.py --split-id $SPLIT --relu-max $MV \
           --epochs-quant $EQ --name "$TAG" 2>/dev/null | sed -n 's/^ASAMA1_DIZIN=//p' | tail -1)
      if [ -z "$D" ]; then echo "$TAG: ASAMA1 BASARISIZ"; continue; fi
      $EXP/retry.sh 8 $PY $EXP/stage2_quant.py "$D" >/dev/null 2>&1 || { echo "$TAG: ASAMA2 BASARISIZ"; continue; }
      echo "$TAG -> $D"
    done
  done
  # ince ayar atlanmis kol (A6) yalniz dondurulmus tavanda
  TAG="rs3.75_e0_s${SPLIT}"
  D=$($EXP/retry.sh 8 $PY $EXP/stage1_float.py --split-id $SPLIT --relu-max 3.75 \
       --epochs-quant 0 --name "$TAG" 2>/dev/null | sed -n 's/^ASAMA1_DIZIN=//p' | tail -1)
  if [ -z "$D" ]; then echo "$TAG: ASAMA1 BASARISIZ"; continue; fi
  $EXP/retry.sh 8 $PY $EXP/stage2_quant.py "$D" >/dev/null 2>&1 || { echo "$TAG: ASAMA2 BASARISIZ"; continue; }
  echo "$TAG -> $D"
done
echo "TARAMA BITTI"
