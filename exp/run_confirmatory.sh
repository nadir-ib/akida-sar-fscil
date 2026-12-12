#!/bin/bash
# ONAYLAYICI KOSU — docs/paper/FROZEN_PROTOCOL.md
# Bolme 5-9, protokol dondurulduktan sonra ILK kez kosuluyor.
# W=30, NPC=10, goreli marj skoru, 5 tekrar, rastgele-init kontrolu.
EXP=/home/umut/DEV/Radar-Classification/exp
for i in 5 6 7 8 9; do
  echo "########## ONAYLAYICI SPLIT $i ##########"
  if "$EXP/run_all.sh" "$i" --name CONF --npc 10 --num-weights 30 --n-repeats 5; then
    echo "### split $i TAMAM"
  else
    echo "### split $i BASARISIZ" >&2
  fi
done
echo "########## ONAYLAYICI KOSU BITTI ##########"
