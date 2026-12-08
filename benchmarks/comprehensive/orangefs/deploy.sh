#!/bin/bash
# Deploy OrangeFS on N nodes, unprivileged. Every host is a data server, a
# metadata server, and a client (pvfs2fuse mount at the same path everywhere).
#
#   deploy.sh <hdd|nvme> <mountpoint> <host1> [host2 ...]
#
# Exits 0 and prints READY only when every host's mount is writable and
# data written on each host reads back correctly on another host.
#
# Tunables (env):
#   OFS_PORT        server TCP port                       (3340)
#   OFS_TROVE       TroveMethod: directio | alt-aio        (directio)
#   OFS_SYNC_DATA   TroveSyncData yes|no                   (no; genconfig default)
#   OFS_SYNC_META   TroveSyncMeta yes|no                   (yes; genconfig default)
#   OFS_STRIP       simple_stripe strip size, bytes        (65536; OrangeFS default)
#   OFS_MIN_FREE_GB minimum free space on /mnt/<dev>       (45)
#   OFS_RUN_DIR     NFS dir for config, tab, logs          (<this dir>/run)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../util/env.sh"

usage() { echo "usage: $0 <hdd|nvme> <mountpoint> <host1> [host2 ...]" >&2; exit 2; }
[ $# -ge 3 ] || usage
DEV=$1 MNT=$2; shift 2; HOSTS=("$@")
case "$DEV" in hdd|nvme) ;; *) usage ;; esac
case "$MNT" in /tmp|/tmp/*) echo "mountpoint must not be under /tmp" >&2; exit 2 ;; /*) ;; *) echo "mountpoint must be absolute" >&2; exit 2 ;; esac

OFS=${OFS_PREFIX:-/mnt/common/llogan/builds/orangefs}
PORT=${OFS_PORT:-3340}
TROVE=${OFS_TROVE:-directio}
SYNC_DATA=${OFS_SYNC_DATA:-no}
SYNC_META=${OFS_SYNC_META:-yes}
STRIP=${OFS_STRIP:-65536}
MIN_FREE=${OFS_MIN_FREE_GB:-45}
RUN=${OFS_RUN_DIR:-$HERE/run}
CONF=$RUN/orangefs.conf
NODE="bash $HERE/node.sh"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
T0=$(date +%s.%N)

log() { printf '[%6.1fs] %s\n' "$(echo "$(date +%s.%N) - $T0" | bc)" "$*" >&2; }
die() { log "FAILED: $*"; exit 1; }

# Run node.sh <action> args on every host in parallel; fail if any fails.
# "%h" in args is replaced with the host name.
on_all() {
  local pids=() h rc=0
  for h in "${HOSTS[@]}"; do
    $SSH "$h" "$NODE ${*//%h/$h}" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

# --- 0. clean slate (idempotent) -------------------------------------------
log "teardown of any previous instance on ${HOSTS[*]}"
"$HERE/teardown.sh" "${HOSTS[@]}" >/dev/null 2>&1 || die "pre-deploy teardown did not leave hosts clean"
mkdir -p "$RUN/logs" || die "cannot create $RUN"

# --- 1. resolve 40 GbE addresses -----------------------------------------
declare -A IP
for h in "${HOSTS[@]}"; do
  IP[$h]=$(data_ip "$h")
  [[ "${IP[$h]}" == 172.25.* ]] || die "$h: no 172.25.x address on $DATA_IF (got '${IP[$h]}')"
done
log "data IPs: $(for h in "${HOSTS[@]}"; do printf '%s=%s ' "$h" "${IP[$h]}"; done)"

# --- 2. generate config ----------------------------------------------------
# Alias = short hostname; address = the 40 GbE IP (no DNS dependency).
servers=$(IFS=,; echo "${HOSTS[*]}")
"$OFS/bin/pvfs2-genconfig" --quiet --protocol tcp --tcpport "$PORT" \
  --ioservers "$servers" --metaservers "$servers" \
  --storage "/mnt/$DEV/$USER/orangefs/data" --metadata "/mnt/$DEV/$USER/orangefs/meta" \
  --logfile "/mnt/$DEV/$USER/orangefs/server.log" \
  --trove-method "$TROVE" \
  --dist-name simple_stripe --dist-params "strip_size:$STRIP" \
  --dbmaxsize 4294967296 --filesystem-dbmaxsize 17179869184 \
  "$CONF.tmp" >/dev/null || die "pvfs2-genconfig failed"
for h in "${HOSTS[@]}"; do
  sed -i "s#tcp://$h:$PORT#tcp://${IP[$h]}:$PORT#" "$CONF.tmp"
done
sed -i -e "s/TroveSyncMeta .*/TroveSyncMeta $SYNC_META/" \
       -e "s/TroveSyncData .*/TroveSyncData $SYNC_DATA/" "$CONF.tmp"
grep -q "tcp://172.25" "$CONF.tmp" || die "config does not use the 40 GbE addresses"
mv "$CONF.tmp" "$CONF"
SPEC0="tcp://${IP[${HOSTS[0]}]}:$PORT/orangefs"
echo "$SPEC0 $MNT pvfs2 defaults,noauto 0 0" > "$RUN/pvfs2tab"
printf '%s\n' "$DEV" > "$RUN/dev"; printf '%s\n' "$MNT" > "$RUN/mnt"
printf '%s\n' "${HOSTS[@]}" > "$RUN/hosts"
log "config: $CONF (trove=$TROVE syncdata=$SYNC_DATA syncmeta=$SYNC_META strip=$STRIP)"

# --- 3. push config node-local, mkfs + start servers -----------------------
# Servers read a node-local copy: a config rewritten on NFS can be seen with a
# stale cached size on the compute nodes ("Failed to read fs config file").
LROOT=/mnt/$DEV/$USER/orangefs
LCONF=$LROOT/orangefs.conf
SUM=$(md5sum < "$CONF" | cut -d' ' -f1)
pids=(); rc=0
for h in "${HOSTS[@]}"; do
  $SSH "$h" "mkdir -p $LROOT && cat > $LCONF && echo '$(cat "$RUN/pvfs2tab")' > $LROOT/pvfs2tab && [ \$(md5sum < $LCONF | cut -d' ' -f1) = $SUM ]" < "$CONF" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || die "config push"
on_all mkfs "$DEV" %h "$LCONF" "$MIN_FREE" || die "mkfs"
log "storage created under /mnt/$DEV/$USER/orangefs"
on_all start "$DEV" %h "$LCONF" || die "server start"
ok=0
for i in $(seq 60); do
  if $SSH "${HOSTS[0]}" "PVFS2TAB_FILE=$LROOT/pvfs2tab LD_LIBRARY_PATH=$OFS/lib timeout 20 $OFS/bin/pvfs2-ping -m $MNT" \
     > "$RUN/logs/ping.log" 2>&1; then ok=1; break; fi
  sleep 1
done
[ $ok = 1 ] || { tail -20 "$RUN/logs/ping.log" >&2; die "pvfs2-ping never succeeded"; }
log "all ${#HOSTS[@]} servers answer pvfs2-ping"

# --- 4. mount on every host (each uses its own server for the config) -----
pids=(); rc=0
for h in "${HOSTS[@]}"; do
  $SSH "$h" "$NODE mount $DEV $MNT tcp://${IP[$h]}:$PORT/orangefs" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || die "mount"
log "pvfs2fuse mounted at $MNT on all hosts"

# --- 5. verify: every host writes; the next host reads everything back -----
TAG=$RANDOM$RANDOM
on_all check "$MNT" "$TAG" || die "write check"
nxt=${HOSTS[$(( 1 % ${#HOSTS[@]} ))]}
$SSH "$nxt" "$NODE readx $MNT $TAG" || die "cross-node read check"
$SSH "${HOSTS[0]}" "rm -f $MNT/.ready_*" || die "cleanup of check files"
log "write + cross-node read verified on all hosts"
echo READY
