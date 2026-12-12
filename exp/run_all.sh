#!/bin/bash
# Uc asamayi AYRI sureclerde zincirler (TF+akida ayni surecte kararsiz).
# W2: onceki surum `set -o pipefail` olmadigi icin asama-1 segfault'unu yutup CIKIS 0
# veriyordu — kanitlandi. Artik her asama retry ile sarili ve cikis kodu kontrol ediliyor.
set -euo pipefail
PY=/home/umut/DEV/neuromorphic/venv/bin/python
EXP=/home/umut/DEV/Radar-Classification/exp
SPLIT="${1:?kullanim: run_all.sh <split-id> [ek stage1 argumanlari]}"; shift || true
LOG=$(mktemp)

echo "### asama 1 (float) — split $SPLIT"
if ! "$EXP/retry.sh" 8 "$PY" "$EXP/stage1_float.py" --split-id "$SPLIT" "$@" >"$LOG" 2>&1; then
  tail -30 "$LOG" >&2; echo "### ASAMA1 BASARISIZ" >&2; exit 1
fi
grep -E '^(float:|\[not\]|\[UYARI\])' "$LOG" || true
D=$(sed -n 's/^ASAMA1_DIZIN=//p' "$LOG" | tail -1)
if [ -z "$D" ] || [ ! -f "$D/manifest.json" ]; then
  echo "### ASAMA1 dizin uretmedi (sessiz cokme?)" >&2; exit 1
fi
echo "### dizin: $D"

echo "### asama 2 (quantize)"
if ! "$EXP/retry.sh" 8 "$PY" "$EXP/stage2_quant.py" "$D" >"$LOG" 2>&1; then
  tail -30 "$LOG" >&2; echo "### ASAMA2 BASARISIZ" >&2; exit 1
fi
grep -E '^(4-bit:|\[not\]|\[UYARI\])' "$LOG" || true
"$PY" -c "import json,sys; m=json.load(open('$D/manifest.json')); sys.exit(0 if m.get('stage2_complete') else 1)" \
  || { echo "### ASAMA2 bayragi yok" >&2; exit 1; }

echo "### asama 3 (cip + acik kume)"
if ! "$EXP/retry.sh" 8 "$PY" "$EXP/stage3_chip.py" "$D" >"$LOG" 2>&1; then
  tail -30 "$LOG" >&2; echo "### ASAMA3 BASARISIZ" >&2; exit 1
fi
cat "$LOG"
"$PY" -c "import json,sys; m=json.load(open('$D/manifest.json')); sys.exit(0 if m.get('stage3_complete') else 1)" \
  || { echo "### ASAMA3 bayragi yok" >&2; exit 1; }
rm -f "$LOG"
echo "### TAMAMLANDI: $D"
