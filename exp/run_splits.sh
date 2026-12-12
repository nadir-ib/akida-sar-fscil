#!/bin/bash
# Bes bolmeyi sirayla kosar. Her bolme tam boru hattini (3 asama) gecer.
EXP=/home/umut/DEV/Radar-Classification/exp
for i in 0 1 2 3 4; do
  echo "############################## SPLIT $i ##############################"
  if "$EXP/run_all.sh" "$i" --name A1; then
    echo "### split $i TAMAM"
  else
    echo "### split $i BASARISIZ (devam ediliyor)" >&2
  fi
done
echo "############################## HEPSI BITTI ##############################"
