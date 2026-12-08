#!/usr/bin/env bash
# Tear down a DAOS system started by deploy.sh.  Idempotent.
#
#   teardown.sh <host1> [host2 ...]
#
# On every host: unmount dfuse (mountpoint recorded by deploy.sh, plus any
# fuse.daos mount of ours), stop dfuse/daos_agent/daos_server/daos_engine,
# then delete /mnt/{hdd,nvme}/$USER/daos.  The tmpfs SCM tier lives in the
# server's private mount namespace and disappears with it.
set -uo pipefail
[[ $# -ge 1 ]] || { echo "usage: $0 <host1> [host2 ...]" >&2; exit 2; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"

# Bracketed patterns ([d]aos_...) so pkill never matches this ssh'd shell.
read -r -d '' REMOTE <<'EOF'
mnts=$(for d in hdd nvme; do cat /mnt/$d/$USER/daos/mountpoint 2>/dev/null; done)
mnts="$mnts $(awk '$3=="fuse.daos" {print $2}' /proc/mounts)"
for m in $(echo $mnts | tr ' ' '\n' | sort -u); do
  grep -q " $m fuse" /proc/mounts && { fusermount3 -u "$m" 2>/dev/null || fusermount3 -uz "$m"; }
done
pkill -u $USER -x dfuse 2>/dev/null
pkill -u $USER -TERM -f '[d]aos_agent -o' 2>/dev/null
pkill -u $USER -TERM -x daos_server 2>/dev/null
for i in $(seq 1 30); do
  pgrep -u $USER -x daos_server >/dev/null || pgrep -u $USER -x daos_engine >/dev/null \
    || pgrep -u $USER -x daos_agent >/dev/null || pgrep -u $USER -x dfuse >/dev/null || break
  sleep 1
done
pkill -u $USER -KILL -x daos_engine 2>/dev/null
pkill -u $USER -KILL -x daos_server 2>/dev/null
pkill -u $USER -KILL -x daos_agent 2>/dev/null
pkill -u $USER -KILL -x dfuse 2>/dev/null
pkill -u $USER -KILL -x daos_server_helper 2>/dev/null
sleep 1
for m in $(echo $mnts | tr ' ' '\n' | sort -u); do
  grep -q " $m fuse" /proc/mounts && fusermount3 -uz "$m" 2>/dev/null
  rmdir "$m" 2>/dev/null
done
rm -rf /mnt/hdd/$USER/daos /mnt/nvme/$USER/daos
left=$(pgrep -u $USER -l -x 'daos_server|daos_engine|daos_agent|dfuse|daos_server_helper')
fm=$(awk '$3=="fuse.daos"' /proc/mounts)
if [[ -n $left || -n $fm || -e /mnt/hdd/$USER/daos || -e /mnt/nvme/$USER/daos ]]; then
  echo "$(hostname -s): LEFTOVER procs=[$left] mounts=[$fm]"; exit 1
fi
echo "$(hostname -s): clean"
EOF

rc=0; pids=()
for h in "$@"; do $SSH "$h" "bash -s" <<< "$REMOTE" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
