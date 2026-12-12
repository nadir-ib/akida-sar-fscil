#!/bin/bash
# Oturum kesintisinden kalan kollar.
set -uo pipefail
PY=/home/umut/DEV/neuromorphic/venv/bin/python
EXP=/home/umut/DEV/Radar-Classification/exp
run_arm () {  # $1=split $2=relu $3=epochs_quant
  TAG="rs${2}_e${3}_s${1}"
  D=$($EXP/retry.sh 8 $PY $EXP/stage1_float.py --split-id "$1" --relu-max "$2" \
       --epochs-quant "$3" --name "$TAG" 2>/dev/null | sed -n 's/^ASAMA1_DIZIN=//p' | tail -1)
  if [ -z "$D" ]; then echo "$TAG: ASAMA1 BASARISIZ"; return; fi
  if $EXP/retry.sh 8 $PY $EXP/stage2_quant.py "$D" >/dev/null 2>&1; then
    echo "$TAG -> $D"
  else
    echo "$TAG: ASAMA2 BASARISIZ"
  fi
}
run_arm 0 3.75 0            # sifir-epoch duzeltmesinden once dusmustu
for MV in 2.0 3.75 6.0 -1; do run_arm 2 "$MV" 30; done
run_arm 2 3.75 0
echo "KALAN KOLLAR BITTI"
