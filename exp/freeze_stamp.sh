#!/usr/bin/env bash
# Usage: exp/freeze_stamp.sh OUT.sha256 file1 [file2 ...]   (paths relative to repo root)
# Writes "# frozen_at <UTC>" + sha256 lines, then FreeTSA (RFC 3161) and OpenTimestamps stamps.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1; shift
[ -e "$out" ] && { echo "refuse: $out exists"; exit 1; }
{ echo "# frozen_at $(date -u +%Y-%m-%dT%H:%M:%SZ)"; sha256sum "$@"; } > "$out"
openssl ts -query -data "$out" -no_nonce -sha512 -cert -out "$out.tsq"
curl -sS -H "Content-Type: application/timestamp-query" --data-binary "@$out.tsq" https://freetsa.org/tsr > "$out.tsr"
openssl ts -reply -in "$out.tsr" -text | grep -E "Status|Time stamp" || true
OTS=${OTS:-/home/umut/.venvs/ots/bin/ots}; if [ -x "$OTS" ]; then "$OTS" stamp "$out" && echo "OTS ok"; else echo "WARN: ots not found"; fi
cat "$out"
