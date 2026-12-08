#!/bin/bash
# Build the IO500 harness (io500 + its pinned IOR/mdtest + pfind) against the
# Spack OpenMPI used for every run. Installs to /mnt/common/llogan/builds/io500.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../util/env.sh"
DEST=/mnt/common/llogan/builds/io500
TAG=${IO500_TAG:-io500-sc26_v4}
export TMPDIR=/mnt/common/llogan/builds/tmp; mkdir -p "$TMPDIR"
export PATH="$MPI_HOME/bin:$PATH" CC=mpicc
[ -d "$DEST/.git" ] || git clone -q https://github.com/IO500/io500.git "$DEST"
cd "$DEST"
git fetch -q --tags
git checkout -q "$TAG" 2>/dev/null || { echo "tag $TAG missing; available:"; git tag | tail -5; exit 1; }
./prepare.sh > prepare.log 2>&1
ls -la io500 bin/ior bin/mdtest bin/pfind 2>&1
