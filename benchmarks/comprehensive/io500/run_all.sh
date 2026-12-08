#!/bin/bash
# Every workload on every case, back to back on one node set (run it on the
# first host inside the Slurm allocation, detached with nohup).
#   run_all.sh <results-root> "<case> ..." "<workload> ..." <host1> [host2 ...]
# A case is <system>:<config> (clio:hash clio:filesystem daos:nvme ...); a
# case with a trailing @1 runs on the first host only (clio:single_fs@1).
# A workload is io500 | linux | wfc:<workflow.json>. Cases run in order and,
# within a case, workloads in order, so each system sees the same nodes in
# the same state. A cell that already has a result is skipped unless FORCE=1.
if [ -z "${RUN_ALL_HERE:-}" ]; then
  export RUN_ALL_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  mkdir -p "$1"; cp "${BASH_SOURCE[0]}" "$1/.run_all.sh"
  exec bash "$1/.run_all.sh" "$@"
fi
HERE=$RUN_ALL_HERE
ROOT="$1"; CASES="$2"; WLS="$3"; shift 3; ALL="$*"; mkdir -p "$ROOT"
clog() { echo "[$(date +%F' '%T)] $*" >> "$ROOT/campaign.log"; }
for c in $CASES; do
  hosts=$ALL; case "$c" in *@1) hosts=${ALL%% *}; c=${c%@1} ;; esac
  sys=${c%%:*}; cfg=${c##*:}
  for wl in $WLS; do
    tag=$wl; case "$wl" in wfc:*) tag=wfc_$(basename "${wl#wfc:}" .json) ;; esac
    out="$ROOT/${sys}_${cfg}_$(wc -w <<< "$hosts")n/$tag"
    if [ "${FORCE:-0}" != 1 ] && grep -qE '^\[SCORE|LINUX clone_s|WFCELL' "$out/run.log" 2>/dev/null; then
      clog "skip $c $tag (has result)"; continue
    fi
    mkdir -p "$(dirname "$out")"
    clog "start $c $tag on $(wc -w <<< "$hosts") nodes"
    if [ "$wl" = io500 ]; then
      "$HERE/run_io500.sh" "$sys" "$cfg" "$out" $hosts > "$out.console" 2>&1; rc=$?
      res=$(grep '^\[SCORE' "$out/run.log" 2>/dev/null)
    else
      "$HERE/run_app.sh" "$wl" "$sys" "$cfg" "$out" $hosts > "$out.console" 2>&1; rc=$?
      res=$(grep -E 'LINUX clone_s|WFCELL' "$out/run.log" 2>/dev/null | sed 's/^\[[^]]*\] //')
    fi
    clog "end $c $tag rc=$rc $res"
  done
done
clog "campaign done"
