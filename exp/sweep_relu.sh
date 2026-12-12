#!/bin/bash
PY=/home/umut/DEV/neuromorphic/venv/bin/python
EXP=/home/umut/DEV/Radar-Classification/exp
cd /home/umut/DEV/Radar-Classification
for MV in "$@"; do
  echo "########## relu_max=$MV ##########"
  LOG=/tmp/s1_$MV.log
  $EXP/retry.sh 3 $PY $EXP/stage1_float.py --name relu$MV --relu-max $MV > $LOG 2>&1
  D=$(sed -n 's/^ASAMA1_DIZIN=//p' $LOG | tail -1)
  if [ -z "$D" ]; then echo "  ASAMA1 BASARISIZ"; continue; fi
  echo "  float: $(grep -oP '^float: \K.*' $LOG)   dizin: $(basename $D)"
  $EXP/retry.sh 3 $PY $EXP/diag_quant.py "$D" 2>/dev/null | grep -vE '^$'
done
