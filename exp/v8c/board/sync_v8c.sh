#!/bin/bash
# V8-C host <-> board transfer (host side). NOT RUN IN THE DRAFT. Usage: sync_v8c.sh code | push | pull
#   code  copy the frozen board files (listed in board/CODE_SHA256SUMS) to ~/radar/v8c/code and check them there
#   push  copy every runs_v8c/board_in/<bb>/ with READY (or <bb>_fx/ with READY_FX) to ~/radar/v8c/in/<bb>/, check SHA256SUMS on the board, then
#         delete the local bitcheck.npz (disk rule D; its SHA-256 stays in SHA256SUMS)
#   pull  copy ~/radar/v8c/out/<bb>/ (bitcheck_result.json, *.rc, arms/*.json|*.npz, logs) to runs_v8c/board_out/<bb>/
set -eu
B=arduino@192.168.0.167; RB='~/radar/v8c'; REPO=/home/umut/DEV/Radar-Classification; L=$REPO/runs_v8c
case $1 in
  code)
    # m-13: copy only frozen code: the V8-C freeze must verify and list CODE_SHA256SUMS with its current hash
    /home/umut/DEV/neuromorphic/venv/bin/python -c "import sys; sys.path.insert(0, '$REPO/exp/v8c'); import v8c_common as v; v.apply(); v.verify_freeze8()" \
      || { echo "FREEZE_V8C does not verify: not copying"; exit 3; }
    grep -q "$(sha256sum $REPO/exp/v8c/board/CODE_SHA256SUMS | cut -d' ' -f1)  exp/v8c/board/CODE_SHA256SUMS" $REPO/docs/paper/evidence/v8c/FREEZE_V8C.sha256 \
      || { echo "CODE_SHA256SUMS is not the frozen one: not copying"; exit 3; }
    ssh $B "mkdir -p $RB/code $RB/in $RB/out $RB/lock $RB/logs"
    scp $REPO/exp/v7_common.py $REPO/exp/fscil_chip_v7.py $REPO/exp/v8c/v8c_arms.py $REPO/exp/v8c/v8c_config.json \
        $REPO/exp/v8c/board/v8c_board_bitcheck.py $REPO/exp/v8c/board/v8c_board_extract.py $REPO/exp/v8c/board/v8c_board_b0prime.py $REPO/exp/v8c/board/run_v8c_board.sh $REPO/exp/v8c/board/sched_v8c_board.sh \
        $REPO/exp/v8c/board/CODE_SHA256SUMS $REPO/docs/paper/evidence/v8c/FREEZE_V8C.sha256 $B:$RB/code/
    ssh $B "cd $RB/code && chmod +x *.sh && sha256sum -c CODE_SHA256SUMS";;
  push)
    for d in $L/board_in/*/; do                              # R2-B1: an ABANDONED marker is pushed on its own
      bb=$(basename $d)
      if [ -e $d/ABANDONED ] && [ ! -e $d/PUSHED_ABANDONED ]; then
        ssh $B "mkdir -p $RB/in/$bb" && rsync -a $d/ABANDONED $B:$RB/in/$bb/ && date -u +%FT%TZ > $d/PUSHED_ABANDONED && echo "abandoned $bb"
        continue
      fi
      M=READY; [ -e $d/READY_FX ] && M=READY_FX; [ -e $d/$M ] || continue; [ -e $d/PUSHED ] && continue
      rsync -a --exclude READY --exclude READY_FX $d $B:$RB/in/$bb/
      ssh $B "cd $RB/in/$bb && sha256sum -c --quiet SHA256SUMS" && rsync -a $d/$M $B:$RB/in/$bb/ && \
        rm -f $d/bitcheck.npz $d/X_*.npz && date -u +%FT%TZ > $d/PUSHED && echo "pushed $bb"
    done;;
  pull)
    mkdir -p $L/board_out; rsync -a --exclude 'arms/ckpt' $B:$RB/out/ $L/board_out/; rsync -a $B:$RB/logs/ $L/board_out/logs/;;
  *) echo "usage: $0 code|push|pull"; exit 2;;
esac
