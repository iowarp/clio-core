#!/bin/bash
# Run every IO500 case back to back on one node set (run it on the first
# host, inside the Slurm allocation, detached with nohup).
#   run_campaign.sh <results-root> "<case> <case> ..." <host1> [host2 ...]
# A case is <system>:<config>, e.g. cliofs:d50n50 cephfs:hdd daos:nvme.
# A failed case is logged and the campaign moves on; reruns skip cases that
# already have a [SCORE] line unless FORCE=1.
# Run from a private copy (bash reads scripts incrementally; an edit under
# a running campaign breaks it).
if [ -z "${RUN_CAMPAIGN_HERE:-}" ]; then
  export RUN_CAMPAIGN_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  mkdir -p "$1"; cp "${BASH_SOURCE[0]}" "$1/.run_campaign.sh"
  exec bash "$1/.run_campaign.sh" "$@"
fi
HERE=$RUN_CAMPAIGN_HERE
ROOT="$1"; CASES="$2"; shift 2; HOSTS="$*"; mkdir -p "$ROOT"
for c in $CASES; do
  sys=${c%%:*}; cfg=${c##*:}; out="$ROOT/${sys}_${cfg}"
  if [ "${FORCE:-0}" != 1 ] && grep -q '^\[SCORE' "$out/run.log" 2>/dev/null; then
    echo "[$(date +%T)] skip $c (has score)" >> "$ROOT/campaign.log"; continue
  fi
  echo "[$(date +%T)] start $c on $(wc -w <<< "$HOSTS") nodes" >> "$ROOT/campaign.log"
  "$HERE/run_io500.sh" "$sys" "$cfg" "$out" $HOSTS > "$out.console" 2>&1
  echo "[$(date +%T)] end $c rc=$? $(grep '^\[SCORE' "$out/run.log" 2>/dev/null)" >> "$ROOT/campaign.log"
done
echo "[$(date +%T)] campaign done" >> "$ROOT/campaign.log"
