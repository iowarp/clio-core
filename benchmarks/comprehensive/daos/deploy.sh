#!/usr/bin/env bash
# Deploy an unprivileged DAOS system: every host is an engine + a client.
#
#   deploy.sh <hdd|nvme> <mountpoint> <host1> [host2 ...]
#
# Per host:  daos_server (inside an unprivileged user+mount namespace, so it
# can mount the tmpfs "ram" SCM tier) -> one daos_engine with 8 targets,
# a ram tier (SCM_GB of DRAM) + one emulated-NVMe `file` bdev (BDEV_GB) at
# /mnt/<dev>/$USER/daos/bdev/.  Metadata layout (MD_MODE):
#   ssd (default) MD-on-SSD: the bdev has roles wal+meta+data; metadata is
#                 cached in the ram tier and persisted to the device through a
#                 WAL + checkpoints.  Everything is durable on /mnt/<dev>.
#   ram           classic layout, ram tier = emulated PMem: metadata (and
#                 sub-4 KiB values) live only in DRAM, bulk data on the device.
#                 Not durable across engine restarts; faster metadata on HDD.
# SPDK runs without hugepages (patched, see README) using DMA_MB of anonymous
# memory.  Then daos_agent + dfuse at <mountpoint>.  Prints READY on success.
#
# Tunables (env): MD_MODE=ssd SCM_GB=4 DMA_MB=2048 BDEV_GB=70 TARGETS=8 HELPERS=0
#                 POOL_SCM_GB=SCM_GB-1 (ssd) | SCM_GB-2 (ram)
#                 POOL_NVME_GB=95% of BDEV_GB - 3*POOL_SCM_GB - 3 (ssd) | 90% (ram)
#                 POOL=bench CONT=posix OCLASS=SX DFUSE_OPTS=""
#
# Clock skew: DAOS' hybrid logical clock rejects messages from a node whose
# clock is > 1 s ahead (DER_HLC_SYNC).  ares-comp-17's clock is ~76 s off and
# unsynced, so deploy measures each host's offset to the first host and
# exports D_HLC_CLOCK_OFFSET_NS (local patch 0002) to that host's DAOS
# processes (engine, agent, dfuse, daos/dmg tools).
set -euo pipefail

usage() { echo "usage: $0 <hdd|nvme> <mountpoint> <host1> [host2 ...]" >&2; exit 2; }
[[ $# -ge 3 ]] || usage
DEV=$1; MNT=$2; shift 2; HOSTS=("$@")
[[ $DEV == hdd || $DEV == nvme ]] || usage
[[ $MNT == /* && $MNT != /tmp* ]] || { echo "mountpoint must be absolute, not under /tmp" >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
D=/mnt/$DEV/$USER/daos        # node-local root (same path on every host)
source "$HERE/../util/env.sh"
PREFIX=${DAOS_PREFIX:-/mnt/common/llogan/builds/daos/install}
SCM_GB=${SCM_GB:-4}          # tmpfs (DRAM) metadata tier per engine (~8 GB DAOS DRAM/node total)
DMA_MB=${DMA_MB:-2048}       # SPDK DMA buffer memory per engine (anon, no hugepages)
BDEV_GB=${BDEV_GB:-70}       # emulated NVMe file per engine on /mnt/<dev>
MD_MODE=${MD_MODE:-ssd}
[[ $MD_MODE == ssd || $MD_MODE == ram ]] || { echo "MD_MODE must be ssd or ram" >&2; exit 2; }
TARGETS=${TARGETS:-8}
HELPERS=${HELPERS:-0}         # 8 targets + 0 helpers + 2 sys = the 10 cores of NUMA 0
# Per-engine data.  The bdev (MD-on-SSD, roles wal+meta+data) also holds the
# meta blobs (= POOL_SCM_GB), the WAL blobs (2x meta, DAOS default), and the
# pool-service rdb (1 GiB meta + 2 GiB WAL), plus ~5% blobstore overhead.
if [[ $MD_MODE == ssd ]]; then
  POOL_SCM_GB=${POOL_SCM_GB:-$((SCM_GB - 1))}   # per-engine metadata (DRAM tier); rdb is on the bdev
  POOL_NVME_GB=${POOL_NVME_GB:-$((BDEV_GB * 95 / 100 - 3 * POOL_SCM_GB - 3))}
  CTLMETA="control_metadata: {path: $D/ctlmeta}"
  ROLES="    bdev_roles: [wal, meta, data]"
else
  POOL_SCM_GB=${POOL_SCM_GB:-$((SCM_GB - 2))}   # the 1 GiB pool-service rdb also lives in the tmpfs
  POOL_NVME_GB=${POOL_NVME_GB:-$((BDEV_GB * 90 / 100))}
  CTLMETA="# control_metadata: only used in MD-on-SSD mode"
  ROLES="    # no bdev_roles: classic layout, metadata in the ram (emulated PMem) tier"
fi
POOL=${POOL:-bench}
CONT=${CONT:-posix}
OCLASS=${OCLASS:-SX}
DFUSE_OPTS=${DFUSE_OPTS:-}
CTL_PORT=${CTL_PORT:-10001}
FAB_PORT=${FAB_PORT:-31416}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
T0=$(date +%s)
log() { printf '[daos-deploy %4ss] %s\n' $(( $(date +%s) - T0 )) "$*"; }
die() { log "ERROR: $*"; exit 1; }

# Data-network (40 GbE) IPs; access points = first 1 or 3 hosts (odd count).
IPS=(); for h in "${HOSTS[@]}"; do IPS+=("$(data_ip "$h")"); done
for i in "${!IPS[@]}"; do [[ ${IPS[$i]} == 172.25.* ]] || die "no $DATA_IF IP on ${HOSTS[$i]}"; done
NAP=1; [[ ${#HOSTS[@]} -ge 3 ]] && NAP=3
AP_LIST=$(printf "'%s'," "${IPS[@]:0:$NAP}" | sed 's/,$//')
HOST_LIST=$(printf "'%s'," "${IPS[@]}" | sed 's/,$//')
ALL_LIST=$(IFS=,; echo "${IPS[*]}")

# Configs are identical on every host; written to NFS once, copied node-local.
CFG=$(mktemp -d "/mnt/common/llogan/builds/daos/cfg.XXXX")
trap 'rm -rf "$CFG"' EXIT
cat > "$CFG/daos_server.yml" <<EOF
name: daos_server
access_points: [$AP_LIST]
port: $CTL_PORT
provider: ofi+tcp
transport_config: {allow_insecure: true}
socket_dir: $D/run/server
control_log_file: $D/log/daos_server.log
control_log_mask: INFO
helper_log_file: $D/log/daos_server_helper.log
$CTLMETA
disable_vfio: true
disable_vmd: true
nr_hugepages: $(( DMA_MB / 2 ))
engines:
- targets: $TARGETS
  nr_xs_helpers: $HELPERS
  pinned_numa_node: 0
  fabric_iface: $DATA_IF
  fabric_iface_port: $FAB_PORT
  log_file: $D/log/daos_engine.log
  log_mask: ERR
  env_pass_through: [D_HLC_CLOCK_OFFSET_NS]
  env_vars:
  - DAOS_SPDK_NO_HUGE=1
  - FI_TCP_IFACE=$DATA_IF
  storage:
  - class: ram
    scm_mount: $D/scm
    scm_size: $SCM_GB
  - class: file
    bdev_list: [$D/bdev/daos-bdev0]
    bdev_size: $BDEV_GB
$ROLES
EOF
cat > "$CFG/daos_agent.yml" <<EOF
name: daos_server
access_points: [$AP_LIST]
port: $CTL_PORT
transport_config: {allow_insecure: true}
runtime_dir: $D/run/agent
log_file: $D/log/daos_agent.log
control_log_mask: ERROR
fabric_ifaces:
- numa_node: 0
  devices: [{iface: $DATA_IF, domain: $DATA_IF}]
- numa_node: 1
  devices: [{iface: $DATA_IF, domain: $DATA_IF}]
EOF
cat > "$CFG/daos_control.yml" <<EOF
name: daos_server
port: $CTL_PORT
hostlist: [$HOST_LIST]
transport_config: {allow_insecure: true}
EOF

# Clock offset of host $1 relative to this node, in ns (best of 5 ssh samples).
clock_off() {
  local best_rtt=999999999999 best_off=0 t0 t1 r i
  for i in 1 2 3 4 5; do
    t0=$(date +%s%N); r=$($SSH "$1" 'date +%s%N'); t1=$(date +%s%N)
    if (( t1 - t0 < best_rtt )); then best_rtt=$((t1 - t0)); best_off=$((r - (t0 + t1) / 2)); fi
  done
  echo "$best_off"
}
declare -A HLC_OFF
ref=$(clock_off "${HOSTS[0]}")
for h in "${HOSTS[@]}"; do
  d=$(( $(clock_off "$h") - ref ))   # >0: host is ahead of HOSTS[0]
  # Correct only real skew (> 100 ms); otherwise keep upstream behaviour.
  if (( d > 100000000 || d < -100000000 )); then HLC_OFF[$h]=$(( -d )); else HLC_OFF[$h]=0; fi
done

# Remote environment: binaries + agent socket + control-plane no-hugepage patch
# + per-host HLC clock correction.
ENVS="export PATH=$PREFIX/bin:\$PATH DAOS_AGENT_DRPC_DIR=$D/run/agent DAOS_NOHUGE_DMA_MB=$DMA_MB"
DMG="$PREFIX/bin/dmg -o $D/cfg/daos_control.yml"
on() { local h=$1; shift; $SSH "$h" "$ENVS D_HLC_CLOCK_OFFSET_NS=${HLC_OFF[$h]}; $*"; }
on_all() {  # run the same command on every host in parallel; fail if any fails
  local pids=() rc=0 h
  for h in "${HOSTS[@]}"; do on "$h" "$@" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done; return $rc
}
H0=${HOSTS[0]}

# ---------------------------------------------------------------- 1. prepare
log "hosts: ${HOSTS[*]}  data IPs: ${IPS[*]}  APs: ${IPS[*]:0:$NAP}"
log "dev=$DEV md_mode=$MD_MODE root=$D scm=${SCM_GB}GiB dma=${DMA_MB}MiB bdev=${BDEV_GB}GiB targets=$TARGETS helpers=$HELPERS"
for h in "${HOSTS[@]}"; do
  [[ ${HLC_OFF[$h]} == 0 ]] || log "$h clock is off by $(( -HLC_OFF[$h] / 1000000 )) ms vs ${HOSTS[0]}; D_HLC_CLOCK_OFFSET_NS=${HLC_OFF[$h]}"
done
for h in "${HOSTS[@]}"; do
  on "$h" "pgrep -u \$USER -x daos_server >/dev/null || pgrep -u \$USER -x daos_engine >/dev/null" \
    && die "DAOS already running on $h; run teardown.sh first"
  free_gb=$(on "$h" "mkdir -p /mnt/$DEV/\$USER && df -BG --output=avail /mnt/$DEV/\$USER | tail -1 | tr -dc 0-9")
  (( free_gb >= BDEV_GB + 5 )) || die "$h: /mnt/$DEV has ${free_gb}GB free, need $((BDEV_GB + 5))"
done
on_all "rm -rf $D && mkdir -p $D/{cfg,log,run/server,run/agent,scm,bdev,ctlmeta} $MNT \
  && cp $CFG/daos_server.yml $CFG/daos_agent.yml $CFG/daos_control.yml $D/cfg/ \
  && echo '$MNT' > $D/mountpoint"

# --------------------------------------------------------- 2. start servers
# unshare -Urm: we are uid 0 in a private user+mount namespace, which lets the
# server's helper mount the tmpfs SCM tier; the network namespace is the
# host's, so the engine binds $DATA_IF directly.
on_all "cd $D; setsid nohup unshare -Urm --propagation private \
  $PREFIX/bin/daos_server start -o $D/cfg/daos_server.yml \
  > $D/log/server.out 2>&1 < /dev/null & echo \$! > $D/run/server.pid"
log "servers started; waiting for control plane"
# (Not `dmg storage scan`: an NVMe scan initializes SPDK in the control plane,
# which needs hugepages.)  Each server logs "format required" once it is up.
for h in "${HOSTS[@]}"; do
  ok=0
  for i in $(seq 1 60); do
    on "$h" "grep -q 'format required' $D/log/server.out" && { ok=1; break; }
    on "$h" "pgrep -u \$USER -x daos_server >/dev/null" || break
    sleep 1
  done
  [[ $ok == 1 ]] || { on "$h" "tail -5 $D/log/server.out" || true; die "$h: daos_server did not come up"; }
done

# ----------------------------------------------------------------- 3. format
log "formatting storage"
on "$H0" "$DMG storage format --force" || die "storage format failed"
for i in $(seq 1 90); do
  joined=$(on "$H0" "$DMG system query -j 2>/dev/null" | python3 -c \
    'import json,sys; d=json.load(sys.stdin)["response"]["members"] or []; print(sum(m["state"]=="joined" for m in d))' 2>/dev/null || echo 0)
  [[ $joined -eq ${#HOSTS[@]} ]] && break
  sleep 2
done
[[ $joined -eq ${#HOSTS[@]} ]] || { on "$H0" "$DMG system query -v" || true; die "only $joined/${#HOSTS[@]} ranks joined"; }
log "all ${#HOSTS[@]} ranks joined"

# --------------------------------------------------------- 4. agents + pool
on_all "setsid nohup $PREFIX/bin/daos_agent -o $D/cfg/daos_agent.yml \
  > $D/log/agent.out 2>&1 < /dev/null & echo \$! > $D/run/agent.pid"
# Explicit per-engine sizes: --size=N% needs an SCM scan, which shells out to
# ipmctl (PMem tooling) and fails for a ram tier.
log "creating pool $POOL (${POOL_SCM_GB}GiB meta + ${POOL_NVME_GB}GiB data per engine), container $CONT (oclass $OCLASS, rd_fac:0)"
on "$H0" "$DMG pool create $POOL --scm-size=${POOL_SCM_GB}GiB --nvme-size=${POOL_NVME_GB}GiB \
  --properties=rd_fac:0,space_rb:0" || die "pool create failed"
on "$H0" "$DMG pool query $POOL" | sed 's/^/    /'
for i in $(seq 1 15); do  # agent may need a moment to come up
  on "$H0" "daos cont create $POOL $CONT --type=POSIX --oclass=$OCLASS --properties=rd_fac:0" && break
  sleep 2
done
on "$H0" "daos cont get-prop $POOL $CONT" | grep -Ei 'redundancy factor|object class|layout' | sed 's/^/    /' || true

# ----------------------------------------------------------------- 5. dfuse
# dfuse defaults: data + metadata caching enabled (dentry/attr timeouts 1s,
# kernel page cache on), multi-threaded; mounts via the host setuid fusermount3.
on_all "$PREFIX/bin/dfuse --mountpoint=$MNT --pool=$POOL --cont=$CONT $DFUSE_OPTS \
  > $D/log/dfuse.out 2>&1" || die "dfuse failed on a host"
for h in "${HOSTS[@]}"; do
  on "$h" "grep -q ' $MNT fuse.daos ' /proc/mounts && f=$MNT/.ready.\$(hostname -s) \
    && echo ok > \$f && cat \$f >/dev/null && rm -f \$f" || die "$h: $MNT not writable"
done
log "deploy took $(( $(date +%s) - T0 ))s"
echo READY
