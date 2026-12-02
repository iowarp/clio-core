#!/bin/bash
# Tear down OrangeFS on the given hosts. Idempotent; safe on hosts where
# nothing is deployed.
#
#   teardown.sh <host1> [host2 ...]
#
# Per host: lazy-unmount every pvfs2fuse mount owned by $USER, kill
# pvfs2fuse and pvfs2-server (TERM, then KILL), copy node-local logs to
# $OFS_RUN_DIR/logs, delete /mnt/{hdd,nvme}/$USER/orangefs, then verify that
# no mount, process or directory is left. Exits non-zero if anything is.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -ge 1 ] || { echo "usage: $0 <host1> [host2 ...]" >&2; exit 2; }
RUN=${OFS_RUN_DIR:-$HERE/run}
LOGDIR=-
[ -d "$RUN" ] && { LOGDIR=$RUN/logs; mkdir -p "$LOGDIR"; }
pids=(); rc=0
for h in "$@"; do
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "bash $HERE/node.sh clean $LOGDIR" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] && echo CLEAN || echo "teardown: something was left (see above)" >&2
exit $rc
