#!/usr/bin/env bash
# Mount one filesystem pool with clio_cte_fuse and exercise it (#1518).
#
# clio_cte_fuse names no filesystem: CLIO_FS_POOL picks the pool and GenericFs
# loads the client of whichever chimod runs it. ctest runs this once per
# filesystem chimod (hash_fs, shm_hashfs, single_fs, shm_singlefs, ...), each
# with a compose that has only that filesystem.
#
# Besides namespace and data operations through the mount, it checks that
# the mount and the POSIX adapter see the same files: written through one,
# read back byte-for-byte through the other.
#
# Environment:
#   CLIO_SERVER_CONF  the compose to start the runtime with (required)
#   CLIO_FS_POOL      the filesystem pool to mount (required)
#   CLIO_BIN_DIR      directory holding clio_run, clio_cte_fuse and the adapters
#   CLIO_FUSE_SCRATCH where the mount point and local files go
set -u

BIN="${CLIO_BIN_DIR:?CLIO_BIN_DIR is not set}"
: "${CLIO_SERVER_CONF:?CLIO_SERVER_CONF is not set}"
: "${CLIO_FS_POOL:?CLIO_FS_POOL is not set}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_NODE="${SCRIPT_DIR}/../../../../../CI/cluster_node.sh"

SCRATCH_ROOT="${CLIO_FUSE_SCRATCH:-/mnt/ssd/${USER:-clio}}"
mkdir -p "$SCRATCH_ROOT" 2>/dev/null || SCRATCH_ROOT="$BIN"
WORK="$(mktemp -d "${SCRATCH_ROOT}/clio_cte_fuse_${CLIO_FS_POOL}.XXXXXX")"
MNT="$WORK/mnt"
LOCAL="$WORK/local"
mkdir -p "$MNT" "$LOCAL"

RUNTIME_PID=""
FUSE_PID=""
FAILS=0

pass() { echo "  [PASS] $1"; }
fail() { echo "  [FAIL] $1"; FAILS=$((FAILS + 1)); }
check() {  # check <description> <command...>
  local d="$1"; shift
  if "$@"; then pass "$d"; else fail "$d"; fi
}

cleanup() {
  if mountpoint -q "$MNT" 2>/dev/null; then
    fusermount3 -u "$MNT" 2>/dev/null || fusermount3 -uz "$MNT" 2>/dev/null
  fi
  if [ -n "$FUSE_PID" ]; then
    kill "$FUSE_PID" 2>/dev/null
    wait "$FUSE_PID" 2>/dev/null
  fi
  if [ -n "$RUNTIME_PID" ]; then
    stop_runtime
    kill "$RUNTIME_PID" 2>/dev/null
    for _ in $(seq 1 30); do
      kill -0 "$RUNTIME_PID" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$RUNTIME_PID" 2>/dev/null
    wait "$RUNTIME_PID" 2>/dev/null
  fi
  # Keep the logs of a failed run next to the binaries.
  if [ "${KEEP_LOGS:-0}" = 1 ]; then
    local keep="$BIN/../clio_cte_fuse_logs/$CLIO_FS_POOL"
    mkdir -p "$keep" && cp "$WORK"/*.log "$keep"/ 2>/dev/null
    echo "logs kept in $keep"
  fi
  rm -rf "$WORK"
}

runtime_up() {
  CLIO_WAIT_SERVER=2 timeout 20 "$BIN/clio_run" status >/dev/null 2>&1
}

# Stop whatever runtime answers on this node, and wait until none does: the
# next test's mount must not reach this one's pools.
stop_runtime() {
  timeout 30 "$BIN/clio_run" runtime stop >/dev/null 2>&1
  for _ in $(seq 1 30); do
    runtime_up || return 0
    sleep 1
  done
  echo "a runtime is still answering after stop"
  return 1
}
trap cleanup EXIT

export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
export CLIO_REPO_PATH="$BIN"
export CLIO_BIND_ADDR="${CLIO_BIND_ADDR:-127.0.0.1}"

echo "== clio_cte_fuse over pool '$CLIO_FS_POOL' ($(basename "$CLIO_SERVER_CONF"))"

if runtime_up; then
  echo "a runtime is already running here; stopping it first"
  stop_runtime || exit 1
fi

CLIO_WITH_RUNTIME=1 "$BIN/clio_run" runtime start --fresh \
  >"$WORK/runtime.log" 2>&1 &
RUNTIME_PID=$!
if ! CLIO_RUN_BIN="$BIN/clio_run" bash "$CLUSTER_NODE" ready - clio_cte_fuse \
    "$RUNTIME_PID" 120; then
  echo "runtime did not come up:"; tail -40 "$WORK/runtime.log"
  KEEP_LOGS=1
  exit 1
fi

# RUNNING comes before the compose finishes: wait for its pools.
for _ in $(seq 1 120); do
  grep -q "Compose: All .* pools created" "$WORK/runtime.log" && break
  kill -0 "$RUNTIME_PID" 2>/dev/null || break
  sleep 1
done
if ! grep -q "Compose: All .* pools created" "$WORK/runtime.log"; then
  echo "the compose did not finish:"; tail -40 "$WORK/runtime.log"
  KEEP_LOGS=1
  exit 1
fi

CLIO_WITH_RUNTIME=0 "$BIN/clio_cte_fuse" "$MNT" -f >"$WORK/fuse.log" 2>&1 &
FUSE_PID=$!
for _ in $(seq 1 60); do
  mountpoint -q "$MNT" && break
  kill -0 "$FUSE_PID" 2>/dev/null || break
  sleep 1
done
if ! mountpoint -q "$MNT"; then
  echo "mount did not appear:"; tail -40 "$WORK/fuse.log"
  KEEP_LOGS=1
  exit 1
fi
# Init connects to the pool; a mount that could not connect exits.
ls "$MNT" >/dev/null 2>&1
if ! kill -0 "$FUSE_PID" 2>/dev/null; then
  echo "clio_cte_fuse exited:"; tail -40 "$WORK/fuse.log"
  FUSE_PID=""
  KEEP_LOGS=1
  exit 1
fi

M="$MNT/t"

# ---- namespace ----
check "mkdir" mkdir "$M"
check "mkdir -p nested" mkdir -p "$M/a/b/c"
check "stat says directory" test -d "$M/a/b/c"
check "readdir lists child" sh -c "ls '$M/a/b' | grep -qx c"
check "rmdir" rmdir "$M/a/b/c"
check "rmdir removed it" sh -c "! test -e '$M/a/b/c'"
check "rmdir of non-empty fails" sh -c "! rmdir '$M/a' 2>/dev/null"

# ---- small file ----
check "create + write" sh -c "echo 'hello clio' > '$M/hello.txt'"
check "read back" sh -c "[ \"\$(cat '$M/hello.txt')\" = 'hello clio' ]"
check "size" sh -c "[ \"\$(stat -c %s '$M/hello.txt')\" = 11 ]"
check "regular file" test -f "$M/hello.txt"
check "append" sh -c "echo one >> '$M/hello.txt' && echo two >> '$M/hello.txt'"
check "append content" sh -c "[ \"\$(tail -n 2 '$M/hello.txt' | tr '\n' ' ')\" = 'one two ' ]"
check "overwrite (O_TRUNC)" sh -c "echo new > '$M/hello.txt' && [ \"\$(cat '$M/hello.txt')\" = new ]"

# ---- large file, random data ----
dd if=/dev/urandom of="$LOCAL/big" bs=1M count=24 status=none
check "write 24 MiB" cp "$LOCAL/big" "$M/big"
check "24 MiB reads back identical" cmp -s "$LOCAL/big" "$M/big"
check "size 24 MiB" sh -c "[ \"\$(stat -c %s '$M/big')\" = $((24 << 20)) ]"
check "partial overwrite in place" sh -c "dd if=/dev/zero of='$M/big' bs=4096 count=3 seek=1000 conv=notrunc status=none && dd if=/dev/zero of='$LOCAL/big' bs=4096 count=3 seek=1000 conv=notrunc status=none && cmp -s '$LOCAL/big' '$M/big'"

# ---- truncate ----
check "truncate shrink" sh -c "truncate -s 1000 '$M/big' && [ \"\$(stat -c %s '$M/big')\" = 1000 ]"
check "truncate keeps prefix" sh -c "head -c 1000 '$LOCAL/big' | cmp -s - '$M/big'"
check "truncate grow reads zeros" sh -c "truncate -s 5000 '$M/big' && [ \"\$(tail -c 4000 '$M/big' | tr -d '\0' | wc -c)\" = 0 ]"

# ---- rename / unlink ----
check "rename" mv "$M/big" "$M/a/moved"
check "rename: old name gone" sh -c "! test -e '$M/big'"
check "rename: new name has data" sh -c "[ \"\$(stat -c %s '$M/a/moved')\" = 5000 ]"
check "unlink" rm "$M/a/moved"
check "unlink: gone" sh -c "! test -e '$M/a/moved'"

# ---- attributes ----
check "chmod" sh -c "chmod 600 '$M/hello.txt' && [ \"\$(stat -c %a '$M/hello.txt')\" = 600 ]"
check "utimens" sh -c "touch -m -d @1000000000 '$M/hello.txt' && [ \"\$(stat -c %Y '$M/hello.txt')\" = 1000000000 ]"
check "symlink" ln -s hello.txt "$M/link"
check "readlink" sh -c "[ \"\$(readlink '$M/link')\" = hello.txt ]"

# ---- many files in one directory ----
check "create 200 files" sh -c "mkdir '$M/many' && for i in \$(seq 1 200); do echo \$i > '$M/many/f'\$i || exit 1; done"
check "readdir 200 files" sh -c "[ \"\$(ls '$M/many' | wc -l)\" = 200 ]"
check "read file 137" sh -c "[ \"\$(cat '$M/many/f137')\" = 137 ]"
check "rm -r" rm -r "$M/many"

# ---- the mount and the POSIX adapter see the same files ----
POSIX="$BIN/libclio_cte_posix.so"
if [ -f "$POSIX" ]; then
  mkdir -p "$M/x"
  dd if=/dev/urandom of="$LOCAL/x1" bs=1M count=6 status=none
  cp "$LOCAL/x1" "$M/x/from_mount"
  # The adapter's clio:: marker: /t/x/clio::from_mount is /t/x/from_mount.
  check "mount -> POSIX adapter" sh -c "CLIO_WITH_RUNTIME=0 LD_PRELOAD='$POSIX' cat /t/x/clio::from_mount | cmp -s - '$LOCAL/x1'"
  dd if=/dev/urandom of="$LOCAL/x2" bs=1M count=6 status=none
  # open/write/close through the adapter (dd and shell redirection dup2 the
  # descriptor onto stdout, which the adapter does not support yet).
  check "POSIX adapter -> mount" sh -c "CLIO_WITH_RUNTIME=0 LD_PRELOAD='$POSIX' python3 -c 'import os,sys
src, dst = sys.argv[1], sys.argv[2]
data = open(src, \"rb\").read()
fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
off = 0
while off < len(data):
    off += os.write(fd, data[off:off + (1 << 20)])
os.close(fd)' '$LOCAL/x2' /t/x/clio::from_adapter && cmp -s '$LOCAL/x2' '$M/x/from_adapter'"
elif [ "${CLIO_FUSE_REQUIRE_POSIX:-0}" = 1 ]; then
  fail "POSIX adapter not built: $POSIX"
else
  echo "  [SKIP] mount <-> POSIX adapter cross-check: adapter not in this build"
fi

check "rm -r everything" rm -r "$M"
check "root is empty again" sh -c "out=\$(ls -A '$MNT') && [ -z \"\$out\" ]"

if [ "$FAILS" -ne 0 ]; then
  echo "== $FAILS check(s) failed for pool '$CLIO_FS_POOL'"
  echo "-- clio_cte_fuse log:"; tail -30 "$WORK/fuse.log"
  KEEP_LOGS=1
  exit 1
fi
echo "== all checks passed for pool '$CLIO_FS_POOL'"
