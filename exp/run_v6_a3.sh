#!/bin/bash
# FROZEN_PROTOCOL_V6 §4 A3-ATR: a3_confirm.py DEGISTIRILMEDEN, EOC katmanlari x {ResNet50, DenseNet121} x tohum {0,1}
PY=/home/umut/DEV/neuromorphic/venv/bin/python; O=docs/paper/evidence/v6/a3_atr; mkdir -p $O

for f in 0 1 2 3 4 5 6 7; do d=runs_v6/atr/EOC_f$f
  until [ -f $d/PREP_OK ]; do sleep 60; done
  for arch in resnet50 densenet121; do for s in 0 1; do
    m=$O/EOC_f${f}_${arch}_s$s.done; [ -f $m ] && continue
    for i in 1 2 3 4 5; do timeout 5400 $PY exp/a3_confirm.py $d $arch $s --out $O/results.jsonl >> $O/run.log 2>&1 && { touch $m; break; }; done
  done; done
done
echo A3_BITTI_2 >> $O/run.log
