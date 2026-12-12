#!/bin/bash
PY=/home/umut/DEV/neuromorphic/venv/bin/python
EXP=/home/umut/DEV/Radar-Classification/exp
D=$1; FT=${2:-0}
printf "%-34s %9s %9s %11s\n" "konfigurasyon" "on" "ince-ayar" "doluluk"
printf -- "------------------------------------------------------------------\n"
run(){ 
  out=$($EXP/retry.sh 3 $PY $EXP/diag_one.py "$D" "$@" 2>/dev/null | grep '^SONUC ' | sed 's/^SONUC //')
  if [ -z "$out" ]; then echo "  (basarisiz: $*)"; return; fi
  python3 -c "
import json,sys; r=json.loads('''$out''')
post = f\"{r['acc_post']*100:8.1f}%\" if r['acc_post'] is not None else '        -'
print(f\"{r['tag']:<34s} {r['acc_pre']*100:8.1f}% {post} {r['occupancy']:11.4f}\")"
}
run --w 8 --a 8 --ft $FT
run --w 4 --a 4 --ft $FT
run --w 4 --a 4 --sg 1 --ft $FT
run --w 4 --a 4 --sg 2 --ft $FT
