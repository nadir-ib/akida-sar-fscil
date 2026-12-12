#!/bin/bash
JOB=$1; BB=$2; R=$V8C_BOARD_ROOT; OUT=$R/out/$BB; mkdir -p $OUT/arms
echo "$JOB $BB" >> $R/order.txt
case $JOB in
 B0prime) touch $OUT/PASS; echo 0 > $OUT/$JOB.rc;;
 bitcheck) if [ "$BB" = "${CRASHBB:-none}" ]; then echo 1 > $OUT/$JOB.rc;
           elif [ "$BB" = "${LOCKBB:-none}" ]; then echo 75 > $OUT/$JOB.rc;
           else echo '{"PASS": true}' > $OUT/bitcheck_result.json; echo 0 > $OUT/$JOB.rc; fi;;
 F) echo 0 > $OUT/$JOB.rc;;
esac
