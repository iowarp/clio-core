#!/bin/bash
# One IO500 run of one storage system configuration.
#   run_io500.sh <system> <config> <outdir> <host1> [host2 ...]
# <system>: clio | orangefs | daos (cephfs | minio cases are on the
#   bench/comprehensive-2026-11 branch)
# <config>: clio -> hash | filesystem | single_fs (fs-split build, see
#   clio/deploy.sh) ; others -> hdd | nvme
# Deploys with <system>/deploy.sh, runs IO500 with PPN ranks/node on every
# host, records per-device usage, tears down with <system>/teardown.sh.
# Knobs: PPN (16), STONEWALL (300), IO500_VERBOSITY (1; >=3 makes IOR print
# every data-check mismatch with its offset and expected vs got), DATASET_GB (40, per node; bounds every
# phase so a full stonewall cannot write more than the tiers hold),
# MDTEST_EASY_N / MDTEST_HARD_N (files per rank caps), IO500_EXTRA_INI.
set -uo pipefail
# Run from a private copy: bash reads a script as it executes, so editing this
# file under a running case breaks that case mid-run (it did, twice).
if [ -z "${RUN_IO500_HERE:-}" ]; then
  export RUN_IO500_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  mkdir -p "$3"; cp "${BASH_SOURCE[0]}" "$3/.run_io500.sh"
  exec bash "$3/.run_io500.sh" "$@"
fi
HERE=$RUN_IO500_HERE; source "$HERE/../util/env.sh"
SYS="$1"; CFG="$2"; OUT="$3"; shift 3; HOSTS="$*"
NN=$(wc -w <<< "$HOSTS"); PPN=${PPN:-16}; SW=${STONEWALL:-300}
IO500=/mnt/common/llogan/builds/io500
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
log() { echo "[$(date +%F' '%T)] $*" | tee -a "$OUT/run.log"; }

case "$SYS" in
  clio)   MNT=${CLIO_LOCAL_ROOT:-/mnt/nvme/$USER/clio_bench}/mnt ;;
  cephfs) MNT=/mnt/$CFG/$USER/cephfs/mnt
          # OSD file must fit the smallest node's free space on that device.
          export CEPHFS_OSD_GB=${CEPHFS_OSD_GB:-52} ;;
  daos)   MNT=/mnt/$CFG/$USER/mnt_daos
          # Emulated-NVMe file must fit the smallest node's free NVMe; the
          # pool then has ~39 GiB (42 GB) data/node, above the 40 GB budget.
          export BDEV_GB=${BDEV_GB:-54} ;;
  *)      MNT=/mnt/$CFG/$USER/mnt_$SYS ;;
esac
# Per-rank bounds from the per-node dataset budget D (MB):
#   ior-easy 60% of D, ior-hard 15% of D, mdtest-hard (3901 B files) <= 15%.
D_MB=$(( DATASET_GB * 1024 ))
EASY_BLOCK_MB=$(( D_MB * 60 / 100 / PPN / 2 * 2 ))
HARD_SEGS=$(( D_MB * 15 / 100 * 1048576 / PPN / 47008 ))
MDH_N=${MDTEST_HARD_N:-$(( D_MB * 15 / 100 * 1048576 / PPN / 3901 ))}
# mdtest-easy cap: 8000 files/rank (2.56M at 20x16). IO500's wear-out after
# the stonewall runs every rank up to the fastest rank's count, and the
# delete phase must remove them all: uncapped, DAOS made 42.6M files (filled
# its metadata tier); at 80k/rank its 60 s run made 7.8M files that its
# ~700/s dfuse unlink needed ~3 h to delete. 8000 is above what clio-fs
# reached (5.9k-7.0k/rank), so the cap binds only the fastest creators.
MDE_N=${MDTEST_EASY_N:-8000}

# Before teardown deletes them: node-local daemon logs (OrangeFS and MinIO
# server logs live on the data device).
save_node_logs() {
  case "$SYS" in orangefs|minio) ;; *) return 0 ;; esac
  mkdir -p "$OUT/nodelogs"
  for h in $HOSTS; do
    ssh -n -o BatchMode=yes "$h" "tail -c 200000 /mnt/$CFG/\$USER/orangefs/*.log /mnt/$CFG/\$USER/minio/logs/*.log 2>/dev/null; dmesg 2>/dev/null | tail -20" \
      > "$OUT/nodelogs/$h.log" 2>&1
  done
}
teardown() { save_node_logs; RUN_DIR="$OUT/deploy" "$HERE/../$SYS/teardown.sh" $( [ "$SYS" = clio ] && echo "$CFG" ) $HOSTS >> "$OUT/teardown.log" 2>&1; }
log "system=$SYS config=$CFG nodes=$NN ppn=$PPN stonewall=${SW}s D=${DATASET_GB}GB/node hosts=[$HOSTS]"
log "bounds: ior-easy block=${EASY_BLOCK_MB}m/rank ior-hard segments=$HARD_SEGS mdtest-hard n=$MDH_N mdtest-easy n=$MDE_N"
log "build: $(git -C "$REPO_ROOT" rev-parse --short HEAD) io500: $(git -C $IO500 describe --tags 2>/dev/null)"

teardown
# Gate: every host clean, unshared, with room for this system's footprint.
# Another user's job on a shared node is transient: wait (re-check every
# 60 s, up to PREFLIGHT_WAIT_MIN) instead of skipping the case. Any other
# failure (space, leftovers, Slurm time) fails at once.
waited=0
until "$HERE/preflight.sh" "$SYS" "$CFG" $HOSTS > "$OUT/preflight.log" 2>&1; do
  if grep -qv 'other users busy' "$OUT/preflight.log" || (( waited >= ${PREFLIGHT_WAIT_MIN:-240} )); then
    log "PREFLIGHT FAILED (waited ${waited} min)"; tee -a "$OUT/run.log" < "$OUT/preflight.log"; exit 4
  fi
  (( waited % 10 == 0 )) && log "preflight: waiting for other users: $(tr '\n' ' ' < "$OUT/preflight.log")"
  sleep 60; waited=$(( waited + 1 ))
done
log "$(tail -1 "$OUT/preflight.log")"
t0=$(date +%s)
if [ "$SYS" = clio ]; then
  RUN_DIR="$OUT/deploy" "$HERE/../clio/deploy.sh" "$CFG" "$MNT" $HOSTS > "$OUT/deploy.log" 2>&1
else
  "$HERE/../$SYS/deploy.sh" "$CFG" "$MNT" $HOSTS > "$OUT/deploy.log" 2>&1
fi
rc=$?
grep -q READY "$OUT/deploy.log" && [ $rc = 0 ] || { log "DEPLOY FAILED rc=$rc"; tail -20 "$OUT/deploy.log" | tee -a "$OUT/run.log"; teardown; exit 3; }
log "deployed in $(( $(date +%s) - t0 )) s"

cat > "$OUT/io500.ini" <<INI
[global]
datadir = $MNT/io500
timestamp-datadir = TRUE
resultdir = $OUT/results
timestamp-resultdir = FALSE
api = POSIX
drop-caches = FALSE
verbosity = ${IO500_VERBOSITY:-1}
[debug]
stonewall-time = $SW
[ior-easy]
transferSize = 2m
blockSize = ${EASY_BLOCK_MB}m
filePerProc = TRUE
[mdtest-easy]
n = $MDE_N
[ior-hard]
segmentCount = $HARD_SEGS
[mdtest-hard]
n = $MDH_N
[find]
nproc = $(( NN * 4 ))
${IO500_EXTRA_INI:-}
INI

# MinIO: ior-hard cannot be a shared POSIX file over any S3 FUSE client
# (each node uploads the whole object; last writer wins), so its three
# ior-hard sections use IOR's S3-libs3 backend (patched IOR, see
# minio/README.md) against each rank's local MinIO server; everything else
# runs POSIX over the s3fs mount, as for every other system.
if [ "$SYS" = minio ]; then
  IO500=/mnt/common/llogan/builds/minio/io500-s3
  S3API=$("$HERE/../minio/s3_args.sh" "$PPN" ini)
  python3 - "$OUT/io500.ini" "$S3API" <<'PY'
import sys
path, api = sys.argv[1], sys.argv[2]
ini = open(path).read().replace("[ior-hard]\n", "[ior-hard]\n" + api + "\n", 1)
ini += "\n[ior-hard-write]\n" + api + "\n\n[ior-hard-read]\n" + api + "\n"
open(path, "w").write(ini)
PY
fi

# Device usage sampler: where the data actually lands, every 30 s.
( while [ ! -e "$OUT/.stop" ]; do
    for h in $HOSTS; do
      echo "$(date +%T) $h $(ssh -n -o BatchMode=yes $h "for d in nvme ssd hdd; do printf '%s=%s ' \$d \$(du -smx /mnt/\$d/\$USER 2>/dev/null | cut -f1); done; free -m | awk '/Mem/{printf \"mem_used=%s \", \$3}'; ps -u \$USER -o rss=,comm= | awk '/clio_run|clio_cte_fuse|daos_engine|pvfs2-server/{r+=\$1} END{printf \"srv_rss_mb=%d \", r/1024}'; timeout 10 stat -f $MNT >/dev/null 2>&1 && echo mnt=up || echo mnt=DOWN")"
    done
    sleep 30
  done > "$OUT/usage.log" 2>&1 ) &
SAMPLER=$!

log "io500 start"
t1=$(date +%s)
export LD_LIBRARY_PATH="$MPI_HOME/lib:$IO500/lib:${LD_LIBRARY_PATH:-}"
timeout ${IO500_TIMEOUT:-10800} bash -c "source '$HERE/../util/env.sh'; mpirun_hosts '$HOSTS' $PPN $IO500/io500 '$OUT/io500.ini'" \
  > "$OUT/io500.out" 2>&1
rc=$?
log "io500 rc=$rc wall=$(( $(date +%s) - t1 )) s"
touch "$OUT/.stop"; wait $SAMPLER 2>/dev/null; rm -f "$OUT/.stop"
grep -E '^\[RESULT|^\[SCORE' "$OUT/io500.out" | tee -a "$OUT/run.log"
teardown
# Verify the teardown left nothing behind for the next case.
if ! "$HERE/preflight.sh" "$SYS" "$CFG" $HOSTS > "$OUT/postflight.log" 2>&1; then
  log "POSTFLIGHT: hosts not clean after teardown"; tee -a "$OUT/run.log" < "$OUT/postflight.log"
fi
log "done"
