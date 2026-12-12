#!/bin/bash
# Round 2 scheduler simulation (fake job runner r2_sched_fake.sh). Scenarios: missing export, bit-check crash, two rc 75.
S=${1:?scratch dir}; F=$(dirname $0)/r2_sched_fake.sh; SCHED=/home/umut/DEV/Radar-Classification/exp/v8c/board/sched_v8c_board.sh
run() { name=$1; shift; R=$S/$name; rm -rf $R; mkdir -p $R/in/B0prime $R/out; touch $R/in/B0prime/READY
  for f in 0 1 2 3 4 5 6 7; do for k in 0 1; do bb=EOC_f${f}_s$k; mkdir -p $R/in/$bb; [ "$bb" = "${MISSING:-none}" ] || touch $R/in/$bb/READY; done; done
  [ -n "${DL:-}" ] && echo $(( $(date +%s) + DL )) > $R/out/DEADLINE
  env "$@" V8C_BOARD_ROOT=$R V8C_BOARD_RUN=$F V8C_POLL=1 timeout 60 bash $SCHED > $R/sched.log 2>&1
  echo "== $name jobs $(wc -l < $R/order.txt) F $(grep -c '^F ' $R/order.txt) SCHED_END $([ -e $R/out/SCHED_END ] && echo yes || echo no)"; }
MISSING=EOC_f3_s0 DL=8 run missing_export X=1
run crash CRASHBB=EOC_f2_s1
run lock75 LOCKBB=EOC_f5_s0
