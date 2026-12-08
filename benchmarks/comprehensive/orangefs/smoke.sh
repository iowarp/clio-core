#!/bin/bash
# Smoke test of a deployed OrangeFS (deploy.sh) with IOR 3.3.0 / mdtest.
# Run ON a compute node that is part of the deployment (never the head node):
#   ssh ares-comp-18 bash <this dir>/smoke.sh <dev> <mountpoint> <ppn> <host1> [host2 ...]
# Writes the full output to $OFS_RUN_DIR/smoke_<dev>_<timestamp>.log.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../util/env.sh"
DEV=$1 MNT=$2 PPN=$3; shift 3; HOSTS="$*"
IOR_BIN=$(ls -d $SP/ior-3.3.0-*/bin | head -1)
RUN=${OFS_RUN_DIR:-$HERE/run}
OUT=$RUN/smoke_${DEV}_$(date +%Y%m%d_%H%M%S).log
export PATH=$IOR_BIN:$MPI_HOME/bin:$PATH
D=$MNT/smoke

nic() { for h in $HOSTS; do ssh -o BatchMode=yes $h "echo $h \$(cat /sys/class/net/$DATA_IF/statistics/tx_bytes) \$(cat /sys/class/net/$MGMT_IF/statistics/tx_bytes)"; done; }
step() { echo; echo "=== $* ==="; }
{
echo "hosts=$HOSTS ppn=$PPN dev=$DEV mnt=$MNT"; date
nic > "$RUN/.nic0"
mkdir -p $D

step "IOR file-per-process 1m x 1g (-k: keep for device check)"
mpirun_hosts "$HOSTS" $PPN ior -a POSIX -w -r -e -C -F -k -t 1m -b 1g -o $D/fpp
step "on-device usage after fpp write (expect ~$(( $(wc -w <<< "$HOSTS") * PPN ))G total)"
for h in $HOSTS; do ssh $h "echo $h \$(du -sh /mnt/$DEV/\$USER/orangefs/data | cut -f1) on \$(df --output=source /mnt/$DEV/\$USER/orangefs/data | tail -1)"; done
rm -f $D/fpp*

step "IOR shared file 1m x 1g"
mpirun_hosts "$HOSTS" $PPN ior -a POSIX -w -r -e -C -t 1m -b 1g -o $D/shared
rm -f $D/shared

step "IOR ior-hard pattern: shared file, 47008 B strided, 1000 segments"
mpirun_hosts "$HOSTS" $PPN ior -a POSIX -w -r -t 47008 -b 47008 -s 1000 -e -o $D/hard
rm -f $D/hard
step "IOR ior-hard pattern with data verification (-W -R, -C reread on another node)"
mpirun_hosts "$HOSTS" $PPN ior -a POSIX -w -r -W -R -C -t 47008 -b 47008 -s 1000 -e -o $D/hardv
rm -f $D/hardv

step "mdtest -n 1000 -u"
mpirun_hosts "$HOSTS" $PPN mdtest -n 1000 -u -d $D/md
rm -rf $D

step "NIC tx bytes delta (MiB): host data_if mgmt_if"
nic > "$RUN/.nic1"
paste "$RUN/.nic0" "$RUN/.nic1" | awk '{printf "%s %s=%.0f %s=%.0f\n",$1,"'$DATA_IF'",($5-$2)/1048576,"'$MGMT_IF'",($6-$3)/1048576}'
rm -f "$RUN/.nic0" "$RUN/.nic1"
date
} 2>&1 | tee "$OUT"
echo "log: $OUT"
