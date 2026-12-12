#!/bin/bash
# Reanalysis A driver (FROZEN_PROTOCOL_V7 §18). Every python process pinned off logical CPUs 4-5; no GPU; no akida device.
# Outputs only under runs_reanalysis_A/. Inputs from runs_v6/ are read only.
set -u
cd /home/umut/DEV/Radar-Classification
PY="taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python"; export CUDA_VISIBLE_DEVICES=-1
O=runs_reanalysis_A; mkdir -p $O/arrays $O/features $O/host $O/agg $O/cmp
RUNS="atr/EOC_f0 atr/EOC_f1 atr/EOC_f2 atr/EOC_f3 atr/EOC_f4 atr/EOC_f5 atr/EOC_f6 atr/EOC_f7 mstar/MSTAR_fscil atr/SOC_f0 atr/SOC_f1 atr/SOC_f2 atr/SOC_f3 atr/SOC_f4 atr/SOC_f5 atr/SOC_f6 atr/SOC_f7"
echo "START $(date -Iseconds) affinity: $(taskset -c 0-3,6-31 taskset -pc \$\$ 2>/dev/null)"; taskset -c 0-3,6-31 bash -c 'taskset -pc $$'
# --- stage A: regenerate data arrays from raw ATRNet-STAR / MSTAR tifs with the V6 code, compare bit for bit
for r in $RUNS; do n=$(basename $r)
  if [ $n = MSTAR_fscil ]; then $PY exp/mstar_data.py --out $O/arrays/mstar/MSTAR_fscil
  else fam=${n%_f*}; f=${n#*_f}; $PY exp/atrnet_pipeline_v6.py $fam $f --out-root $O/arrays/atr; fi
  $PY exp/reanalysis_A/compare_arrays.py runs_v6/$r $O/arrays/$r $O/cmp/arrays_$n.json
done
echo "STAGE_A_DONE $(date -Iseconds)"
# --- stage B: re-extract the three V6 feature files + occupancy grids on the Akida software backend, compare bit for bit
for r in $RUNS; do n=$(basename $r)
  [ -f $O/features/$n.json ] || $PY exp/reanalysis_A/reextract_features.py runs_v6/$r $O/features/$n.json 2>&1 | grep -E "all_equal|ALL_EQUAL|Error|error"
done
echo "STAGE_B_DONE $(date -Iseconds)"
# --- stage C: recompute host heads from the saved V6 features (code version matched to each saved file)
for r in $RUNS; do n=$(basename $r); E=runs_v6/$r/v6; mkdir -p $O/host/$n
  if [ $n = MSTAR_fscil ]; then CA="--repeats 10 --cases 5q --fixed-order"; else CA="--repeats 5 --cases 1s,5s,10s,5q"; fi
  for spec in "host:--w vendor $CA" "host_aug:--w vendor $CA --aug-shots" "host_w30:--w 30 --repeats 5 --cases 5s"; do
    fn=${spec%%:*}; args=${spec#*:}; [ -f $E/$fn.json ] || continue
    code=exp/reanalysis_A/host_baselines_v6.py
    python3 -c "import json,sys; sys.exit(0 if 'before' in json.load(open('$E/$fn.json'))['runs'][0]['ncm'] else 1)" || code=exp/reanalysis_A/host_baselines_preedit.py
    $PY $code $E/f_b1_clite.npz --out $O/host/$n/$fn.json $args > /dev/null 2>&1
    echo "$n $fn code=$(basename $code) $(python3 exp/reanalysis_A/jsondiff.py $E/$fn.json $O/host/$n/$fn.json | python3 -c 'import json,sys; d=json.load(sys.stdin); print("leaves",d["n"],"ndiff",d["ndiff"],"max",d["max"],"struct",len(d["struct"]))')"
  done
done
echo "STAGE_C_DONE $(date -Iseconds)"
# --- stage D: re-aggregate (chip JSONs saved; host JSONs recomputed) and compare with the evidence summaries
for fam in EOC SOC; do $PY exp/reanalysis_A/v6_aggregate_ra.py --family $fam --out-dir $O/agg > $O/agg/aggregate_$fam.out 2>&1; done
$PY exp/reanalysis_A/mstar_aggregate_ra.py > $O/agg/mstar.out 2>&1
echo "STAGE_D_DONE $(date -Iseconds)"
echo DONE > $O/ALL_DONE
