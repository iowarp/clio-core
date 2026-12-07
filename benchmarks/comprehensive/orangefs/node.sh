#!/bin/bash
# Per-node OrangeFS actions, invoked over ssh by deploy.sh / teardown.sh.
# Lives on NFS, so every node runs the same copy. Never call by hand unless
# debugging:   bash node.sh <action> [args...]
#
#   mkfs   <dev> <alias> <conf> <min_free_gb>   create storage space (pvfs2-server -f)
#   start  <dev> <alias> <conf>                 start the server daemon (pidfile)
#   mount  <dev> <mnt> <fs_spec>                mount with pvfs2fuse (userspace)
#   check  <mnt> <tag>                          mount is live and writable
#   readx  <mnt> <tag>                          read+verify a file another node wrote
#   clean  <logdir|->                           unmount, kill, delete, verify
#
# Process matching uses `pgrep/pkill -x <comm>` (exact process name), never
# `-f <pattern>`, so it cannot match the ssh'd shell that runs this script.
set -u
OFS=${OFS_PREFIX:-/mnt/common/llogan/builds/orangefs}
export LD_LIBRARY_PATH=$OFS/lib:/mnt/common/llogan/builds/libfuse2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$OFS/bin:$OFS/sbin:$PATH
H=$(hostname -s)
UIDN=$(id -u)

root_of() { echo "/mnt/$1/$USER/orangefs"; }

# Mount points of this user's pvfs2fuse mounts on this node (one per line).
my_mounts() {
  awk -v u="user_id=$UIDN" '$1 ~ /^pvfs2fuse/ && $4 ~ u {print $2}' /proc/mounts
}

act_mkfs() {
  local dev=$1 alias=$2 conf=$3 min_gb=$4 root; root=$(root_of "$dev")
  [ -d "/mnt/$dev" ] || { echo "$H: /mnt/$dev missing" >&2; return 1; }
  local free_gb; free_gb=$(df -BG --output=avail "/mnt/$dev" | tail -1 | tr -dc 0-9)
  if [ "$free_gb" -lt "$min_gb" ]; then
    echo "$H: /mnt/$dev has ${free_gb}G free < required ${min_gb}G" >&2; return 1
  fi
  mkdir -p "$root" || return 1
  pvfs2-server -f -a "$alias" "$conf" > "$root/mkfs.log" 2>&1 \
    || { echo "$H: mkfs failed:" >&2; tail -5 "$root/mkfs.log" >&2; return 1; }
}

act_start() {
  local dev=$1 alias=$2 conf=$3 root; root=$(root_of "$dev")
  # pvfs2-server daemonizes; -p records the daemon's pid.
  pvfs2-server -a "$alias" -p "$root/server.pid" "$conf" > "$root/start.log" 2>&1 \
    || { echo "$H: server start failed:" >&2; tail -5 "$root/start.log" >&2; return 1; }
  local i
  for i in $(seq 50); do
    [ -s "$root/server.pid" ] && kill -0 "$(cat "$root/server.pid")" 2>/dev/null && return 0
    sleep 0.2
  done
  echo "$H: server not running after start; log tail:" >&2
  tail -5 "$root/server.log" >&2; return 1
}

act_mount() {
  local dev=$1 mnt=$2 spec=$3 root; root=$(root_of "$dev")
  mkdir -p "$mnt" || return 1
  if [ -n "$(ls -A "$mnt" 2>/dev/null)" ]; then
    echo "$H: mountpoint $mnt is not empty" >&2; return 1
  fi
  # pvfs2fuse itself forces -s (single-threaded), direct_io, attr_timeout=0,
  # max_write=512K. big_writes is a no-op on 5.15 but harmless on old kernels.
  pvfs2fuse "$mnt" -o "fs_spec=$spec,big_writes" > "$root/fuse.log" 2>&1 \
    || { echo "$H: pvfs2fuse failed:" >&2; cat "$root/fuse.log" >&2; return 1; }
  local i
  for i in $(seq 50); do
    my_mounts | grep -qx "$mnt" && return 0
    sleep 0.2
  done
  echo "$H: $mnt not in /proc/mounts after pvfs2fuse" >&2; return 1
}

act_check() {
  local mnt=$1 tag=$2
  my_mounts | grep -qx "$mnt" || { echo "$H: $mnt not mounted" >&2; return 1; }
  # 4 MiB of node-specific data; another node reads it back in act_readx.
  timeout 60 bash -c "yes '$H $tag' | head -c 4194304 > '$mnt/.ready_$H'" \
    || { echo "$H: write to $mnt failed" >&2; return 1; }
  [ "$(stat -c %s "$mnt/.ready_$H")" = 4194304 ] || { echo "$H: short write" >&2; return 1; }
}

act_readx() {
  local mnt=$1 tag=$2 f
  for f in "$mnt"/.ready_*; do
    local src=${f##*/.ready_}
    local got want
    got=$(timeout 60 md5sum < "$f" | cut -d' ' -f1) || { echo "$H: read $f failed" >&2; return 1; }
    want=$(yes "$src $tag" | head -c 4194304 | md5sum | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "$H: $f content mismatch" >&2; return 1; }
  done
}

act_clean() {
  local logdir=$1 m pids i rc=0
  # 1. unmount every pvfs2fuse mount of this user (lazy: never blocks).
  for m in $(my_mounts); do
    fusermount -u -z "$m" 2>/dev/null || fusermount3 -u -z "$m" 2>/dev/null \
      || { echo "$H: cannot unmount $m" >&2; rc=1; }
    rmdir "$m" 2>/dev/null
  done
  # 2. client daemons, then servers: TERM, wait, KILL.
  for p in pvfs2fuse pvfs2-server; do
    pkill -u "$USER" -x "$p" 2>/dev/null
    for i in $(seq 50); do pgrep -u "$USER" -x "$p" >/dev/null || break; sleep 0.2; done
    pkill -9 -u "$USER" -x "$p" 2>/dev/null
  done
  sleep 0.5
  # 3. keep logs (NFS), then delete storage on both devices.
  local dev root
  for dev in hdd nvme; do
    root=$(root_of "$dev")
    [ -d "$root" ] || continue
    if [ "$logdir" != - ]; then
      mkdir -p "$logdir/$H-$dev" && cp -f "$root"/*.log "$logdir/$H-$dev/" 2>/dev/null
    fi
    # --one-file-system: never descend into a mount that refused to go away.
    rm -rf --one-file-system "$root"
  done
  # 4. verify nothing is left.
  if [ -n "$(my_mounts)" ]; then echo "$H: mounts left: $(my_mounts)" >&2; rc=1; fi
  for p in pvfs2fuse pvfs2-server; do
    pgrep -u "$USER" -x "$p" >/dev/null && { echo "$H: $p still running" >&2; rc=1; }
  done
  for dev in hdd nvme; do
    [ -e "$(root_of "$dev")" ] && { echo "$H: $(root_of "$dev") still exists" >&2; rc=1; }
  done
  return $rc
}

action=$1; shift
case "$action" in
  mkfs|start|mount|check|readx|clean) "act_$action" "$@" ;;
  *) echo "unknown action $action" >&2; exit 2 ;;
esac
