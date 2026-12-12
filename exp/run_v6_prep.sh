#!/bin/bash
# FROZEN_PROTOCOL_V6 (md5 61a0221f) — CPU hazirlik: veri + B1-ft ince ayar + B0f egitimi. Her dizine PREP_OK yazar.
PY=/home/umut/DEV/neuromorphic/venv/bin/python; L=runs_v6/prep.log
retry() { local f=$1; shift; for i in 1 2 3 4 5 6; do [ -f "$f" ] && return 0; "$@" >> $L 2>&1; done; [ -f "$f" ] || echo "BASARISIZ $f" >> $L; }
prep() {  # $1 = kosu dizini
  local d=$1
  ( retry $d/B0/model_quant.h5 $PY exp/b0_train_v6.py $d ) &
  retry $d/B1ft/model_quant_trunk.h5 $PY exp/pt_finetune.py $d --out $d/B1ft --epochs 100 --lr 1e-4
  wait
  [ -f $d/B0/model_quant.h5 ] && [ -f $d/B1ft/model_quant_trunk.h5 ] && date -Iseconds > $d/PREP_OK
}
for f in 0 1 2 3 4 5 6 7; do d=runs_v6/atr/EOC_f$f; retry $d/arrays.npz $PY exp/atrnet_pipeline_v6.py EOC $f; prep $d; done
retry runs_v6/mstar/MSTAR_fscil/arrays.npz $PY exp/mstar_data.py; prep runs_v6/mstar/MSTAR_fscil
for f in 0 1 2 3 4 5 6 7; do d=runs_v6/atr/SOC_f$f; retry $d/arrays.npz $PY exp/atrnet_pipeline_v6.py SOC $f; prep $d; done
echo PREP_BITTI >> $L
