#!/bin/bash
# Round 3 verifier scheduler simulation (fake runner = the author's fake_r3.sh plus a FAIL option). Scenarios:
#  late_abandon_p1: EOC_f3_s0 has no export; ABANDONED appears 3 s after the start (phase-1 wait)
#  fx_late_abandon_p2: F-X mode, all FX done, EOC_f2_s0 never gets FX_FEATURES; its ABANDONED appears 3 s after start (phase-2 wait)
#  fx_abandon_fxdir: F-X mode, EOC_f4_s1 has no READY_FX but in/EOC_f4_s1_fx/ABANDONED
#  halt: bit-check FAIL on EOC_f6_s0 -> HALT_F, no F, no SCHED_END
S=${1:?scratch}; F=$S/fake.sh; SCHED=/home/umut/DEV/Radar-Classification/exp/v8c/board/sched_v8c_board.sh
cat > $F <<'EOS'
#!/bin/bash
JOB=$1; BB=$2; R=$V8C_BOARD_ROOT; OUT=$R/out/$BB; mkdir -p $OUT/arms; echo "$JOB $BB" >> $R/order.txt
case $JOB in
 B0prime) touch $OUT/PASS; echo 0 > $OUT/$JOB.rc;;
 bitcheck) if [ "$BB" = "${FAILBB:-none}" ]; then echo '{"PASS": false}' > $OUT/bitcheck_result.json; echo 4 > $OUT/$JOB.rc;
           else echo '{"PASS": true}' > $OUT/bitcheck_result.json; echo 0 > $OUT/$JOB.rc; fi;;
 FX) touch $OUT/FX_DONE; echo 0 > $OUT/$JOB.rc;;
 F) echo 0 > $OUT/$JOB.rc;;
esac
EOS
chmod +x $F
mk() { R=$S/$1; rm -rf $R; mkdir -p $R/in/B0prime $R/out $R/code; touch $R/in/B0prime/READY
  for f in 0 1 2 3 4 5 6 7; do for k in 0 1; do bb=EOC_f${f}_s$k; mkdir -p $R/in/$bb $R/in/${bb}_fx; touch $R/in/$bb/READY $R/in/${bb}_fx/READY_FX $R/in/$bb/FX_FEATURES; done; done; }
fx() { touch $R/code/FX_ENABLED; mkdir -p $R/out/B0prime; touch $R/out/B0prime/PASS; echo 0 > $R/out/B0prime/B0prime.rc; }
go() { env "$@" V8C_BOARD_ROOT=$R V8C_BOARD_RUN=$F V8C_POLL=1 timeout 40 bash $SCHED > $R/sched.log 2>&1; echo "== $name rc=$? jobs $(wc -l < $R/order.txt) bitcheck $(grep -c '^bitcheck' $R/order.txt) FX $(grep -c '^FX' $R/order.txt) F $(grep -c '^F ' $R/order.txt) SCHED_END $([ -e $R/out/SCHED_END ] && echo yes || echo no) HALT_F $([ -e $R/out/HALT_F ] && echo yes || echo no)"; }
name=late_abandon_p1; mk $name; rm $R/in/EOC_f3_s0/READY; ( sleep 3; echo '{}' > $R/in/EOC_f3_s0/ABANDONED ) & go X=1; wait
name=fx_late_abandon_p2; mk $name; fx; rm $R/in/EOC_f2_s0/FX_FEATURES; ( sleep 3; echo '{}' > $R/in/EOC_f2_s0/ABANDONED ) & go X=1; wait; tail -1 $R/sched.log
name=fx_abandon_fxdir; mk $name; fx; rm $R/in/EOC_f4_s1_fx/READY_FX; echo '{}' > $R/in/EOC_f4_s1_fx/ABANDONED; go X=1
name=halt; mk $name; go FAILBB=EOC_f6_s0
