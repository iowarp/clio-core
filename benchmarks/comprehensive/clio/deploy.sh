#!/bin/bash
# Deploy a clio filesystem (fs-split build) for the comprehensive harness.
#   deploy.sh <backend> <mountpoint> <host1> [host2 ...]
# <backend>: hash | shm_hash | filesystem | single_fs | shm_single.
# <mountpoint> must be $CLIO_LOCAL_ROOT/mnt (the suite Cluster's fixed
# mount); it is checked.
# Env: CLIO_BIN (default <repo>/build-bench/bin), CLIO_DISK_GB, RUN_DIR,
# CLIO_REPLICATION (none = one copy, like DAOS SX rd_fac:0 [default] | remote),
# CLIO_RUNTIME (separate [default] | embedded: the runtime inside the FUSE daemon).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/../util/env.sh"
BACKEND="$1"; MNT="$2"; shift 2
export CLIO_BIN=${CLIO_BIN:-$REPO_ROOT/build-bench/bin}
export CLIO_LOCAL_ROOT=${CLIO_LOCAL_ROOT:-/mnt/nvme/$USER/clio_bench}
[ "$MNT" = "$CLIO_LOCAL_ROOT/mnt" ] || { echo "mountpoint must be $CLIO_LOCAL_ROOT/mnt"; exit 2; }
RUN_DIR=${RUN_DIR:-$BENCH_DIR/results/deploy/clio_$BACKEND}; mkdir -p "$RUN_DIR"
echo "clio $BACKEND bin=$CLIO_BIN build=$(git -C "$REPO_ROOT" rev-parse --short HEAD) disk_gb=${CLIO_DISK_GB:-48} replication=${CLIO_REPLICATION:-none} runtime=${CLIO_RUNTIME:-separate}"
python3 "$HERE/clio_up.py" up "$BACKEND" "$RUN_DIR" "$@"
