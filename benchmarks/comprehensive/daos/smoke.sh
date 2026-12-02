#!/usr/bin/env bash
# Smoke test a deployed DAOS/dfuse mount: IOR easy-ish + mdtest via MPI.
#   smoke.sh <dev> <mountpoint> <ppn> <host1> [host2 ...]
set -euo pipefail
DEV=$1; MNT=$2; PPN=$3; shift 3; HOSTS="$*"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../util/env.sh"
IORBIN=$(ls -d $SP/ior-3.3.0-*/bin | head -1)
export PATH=$IORBIN:$MPI_HOME/bin:$PATH
DIR=$MNT/smoke.$$
ssh -o BatchMode=yes ${HOSTS%% *} "mkdir -p $DIR/ior $DIR/md"
# Sectors written to the block device backing /mnt/$DEV (field 10 of diskstats).
wsect() { ssh -o BatchMode=yes $1 "d=\$(basename \$(findmnt -no SOURCE /mnt/$DEV)); awk -v d=\$d '\$3==d {print \$10}' /proc/diskstats"; }
declare -A W0; for h in $HOSTS; do W0[$h]=$(wsect $h); done
echo "== IOR file-per-process, 1 MiB xfer, 1 GiB/rank =="
mpirun_hosts "$HOSTS" "$PPN" ior -a POSIX -w -r -e -C -F -t 1m -b 1g -o $DIR/ior/f
echo "== bytes written to /mnt/$DEV device during IOR, and bdev file usage =="
for h in $HOSTS; do echo "$h: $(( ($(wsect $h) - ${W0[$h]}) * 512 / 1024**3 )) GiB written to device"; done
for h in $HOSTS; do ssh -o BatchMode=yes $h "echo \$(hostname -s): \$(du -sh --apparent-size /mnt/$DEV/\$USER/daos/bdev | cut -f1) apparent, \$(du -sh /mnt/$DEV/\$USER/daos/bdev | cut -f1) allocated; df -h /mnt/$DEV | tail -1"; done
echo "== mdtest -n 1000 -u =="
mpirun_hosts "$HOSTS" "$PPN" mdtest -n 1000 -u -d $DIR/md
ssh -o BatchMode=yes ${HOSTS%% *} "rm -rf $DIR"
