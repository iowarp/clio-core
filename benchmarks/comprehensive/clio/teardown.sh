#!/bin/bash
# Tear a clio filesystem down and delete its node-local data.
#   teardown.sh <backend> <host1> [host2 ...]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/../util/env.sh"
BACKEND="$1"; shift
export CLIO_BIN=${CLIO_BIN:-$REPO_ROOT/build-bench/bin}
export CLIO_LOCAL_ROOT=${CLIO_LOCAL_ROOT:-/mnt/nvme/$USER/clio_bench}
RUN_DIR=${RUN_DIR:-$BENCH_DIR/results/deploy/clio_$BACKEND}; mkdir -p "$RUN_DIR"
python3 "$HERE/clio_up.py" down "$BACKEND" "$RUN_DIR" "$@"
