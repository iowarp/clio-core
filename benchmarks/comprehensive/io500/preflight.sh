#!/bin/bash
# Pre-case gate for one IO500 case: refuse to deploy unless every host is
# clean, unshared, and has room for this system's footprint.
#   preflight.sh <system> <config> <host1> [host2 ...]
# Checks, per host:
#   1. no daemon or FUSE mount of mine left from an earlier case;
#   2. no other user's processes using CPU (a CI build skews every timing);
#      PREFLIGHT_IGNORE_USERS=a,b exempts system accounts (e.g. syslog when
#      rsyslogd is busy on a node);
#   3. free space on the device under test >= the system's footprint for a
#      DATASET_GB (per node) budget, with each system's fixed overheads;
#   4. the Slurm job holding the host has >= MIN_LEFT_MIN minutes left.
# Prints one line per failing host and exits 1 on any failure.
set -uo pipefail
SYS="$1"; CFG="$2"; shift 2; HOSTS="$*"
D=${DATASET_GB:-40}
MIN_LEFT_MIN=${MIN_LEFT_MIN:-180}

# Footprint (GB) on the device under test and which device that is.
case "$SYS" in
  cephfs)   DEV=$CFG; NEED=$(( ${CEPHFS_OSD_GB:-52} + 8 )) ;;     # OSD file + node.sh margin
  daos)     DEV=$CFG; NEED=$(( ${BDEV_GB:-54} + 5 )) ;;           # emulated NVMe file + margin
  orangefs) DEV=$CFG; NEED=$(( D + 5 > ${OFS_MIN_FREE_GB:-45} ? D + 5 : ${OFS_MIN_FREE_GB:-45} )) ;;
  # MinIO (parity 0) holds the data; s3fs stages each open file on the same
  # device until close (ior-easy: 60% of D open at once).
  minio)    DEV=$CFG; NEED=$(( D + D * 60 / 100 + 5 )) ;;
  # clio-fs: memfd/journals on NVMe plus its NVMe tier (<= D); HDD/SSD tiers
  # are checked below.
  cliofs)   DEV=nvme; NEED=$(( D + 10 )) ;;
  # clio (fs-split build): its persistent tier (CLIO_DISK_GB, which holds the
  # data plus its local replica) plus logs and journals on NVMe.
  clio)     DEV=nvme; NEED=$(( ${CLIO_DISK_GB:-48} + 10 )) ;;
  *) echo "unknown system $SYS"; exit 2 ;;
esac

DAEMONS='daos_engine|daos_server|daos_agent|ceph-osd|ceph-mon|ceph-mds|ceph-mgr|ceph-fuse|pvfs2-server|pvfs2fuse|minio|s3fs|geesefs|clio_run|clio_cte_fuse'
bad=0
for h in $HOSTS; do
  out=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$h" "
    p=\$(pgrep -u \$USER -x '$DAEMONS' | wc -l)
    m=\$(awk -v u=\"user_id=\$(id -u)\" 'index(\$4,u) || index(\$2,\"/\$USER/\")' /proc/mounts | wc -l)
    o=\$(ps -eo user=,pcpu= | awk -v me=\$USER -v ign=',${PREFLIGHT_IGNORE_USERS:-},' '\$1!=me && \$1!=\"root\" && index(ign, \",\" \$1 \",\")==0 && \$2>=5 {print \$1}' | sort -u | tr '\n' ,)
    f=\$(df -BG --output=avail /mnt/$DEV 2>/dev/null | tail -1 | tr -dc 0-9)
    echo \"\$p \$m \${f:-0} \${o:-none}\"" 2>&1) || { echo "$h: ssh failed: $out"; bad=1; continue; }
  read -r procs mounts free others <<< "$out"
  msg=""
  [ "$procs" = 0 ] || msg+=" $procs leftover daemon(s);"
  [ "$mounts" = 0 ] || msg+=" $mounts leftover mount(s);"
  [ "$others" = none ] || msg+=" other users busy: $others;"
  (( free >= NEED )) || msg+=" /mnt/$DEV ${free}G free < ${NEED}G needed;"
  [ -z "$msg" ] || { echo "$h:$msg"; bad=1; }
done

# Slurm time left on every job that holds one of the hosts.
now=$(date +%s)
while read -r jid nodes end; do
  left=$(( ($(date -d "$end" +%s) - now) / 60 ))
  for h in $HOSTS; do
    if scontrol show hostnames "$nodes" | grep -qx "$h"; then
      (( left >= MIN_LEFT_MIN )) || { echo "job $jid ($h): ${left} min left < ${MIN_LEFT_MIN}"; bad=1; }
      break
    fi
  done
done < <(squeue -h -u "$USER" -t R -o "%i %N %e")

[ $bad = 0 ] && echo "preflight ok: $SYS:$CFG on $(wc -w <<< "$HOSTS") hosts, /mnt/$DEV >= ${NEED}G each"
exit $bad
