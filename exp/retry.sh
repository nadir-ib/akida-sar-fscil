#!/bin/bash
# Araliksiz segfault'lara karsi yeniden deneme (bkz. TOOLCHAIN_NOTES.md: ~%40 cokme).
# W3: onceki surum stdout'u her denemede tekrar basiyordu; asagi akistaki grep/json
# ayristiricilari bozuluyordu. Artik SADECE BASARILI denemenin stdout'u gecer.
N=$1; shift
if ! [[ "$N" =~ ^[0-9]+$ ]] || [ "$N" -lt 1 ]; then
  echo "[retry] deneme sayisi >=1 olmali, verilen: $N" >&2; exit 2
fi
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
for i in $(seq 1 "$N"); do
  set +e
  "$@" >"$tmp" 2>&1
  code=$?
  set -e
  if [ "$code" -eq 0 ]; then
    cat "$tmp"; exit 0
  fi
  if [ "$code" -eq 127 ]; then          # komut yok — gecici degil, tekrar deneme
    cat "$tmp" >&2; echo "[retry] komut bulunamadi (127), yeniden denenmiyor" >&2; exit 127
  fi
  echo "[retry] deneme $i/$N basarisiz (cikis $code)" >&2
  [ "$i" -lt "$N" ] && sleep 3
done
cat "$tmp" >&2
echo "[retry] $N denemenin hepsi basarisiz" >&2
exit 1
