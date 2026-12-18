# Shared environment for benchmarks/comprehensive. Source this file.
# Everything lives on NFS ($HOME); node-local data only under /mnt/<dev>/$USER.
# Never write to /tmp on Ares: the root partition is small.
BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
source "$BENCH_DIR/util/nodes.sh"
SP=/mnt/common/llogan/spack/opt/spack/linux-skylake_avx512
MPI_HOME=$(ls -d $SP/openmpi-5.0.8-aaqsri5t5df5mcygbtc3le7l7lumndvj)
PRTED=$(ls -d $SP/prrte-4.0.0-*/bin/prted | head -1)
CMAKE=$(ls -d $SP/cmake-3.31.9-*/bin/cmake | head -1)
# 40 GbE data fabric (172.25.0.0/16); eno1 is 1 GbE management.
DATA_IF=enp47s0np0
MGMT_IF=eno1
data_ip() { ssh -o BatchMode=yes "$1" "ip -4 -o addr show $DATA_IF" | awk '{print $4}' | cut -d/ -f1; }
# Per-node dataset budget for IO500 (GB). Tier percentages are of this.
DATASET_GB=${DATASET_GB:-40}
# Node-local root for a system on a device: /mnt/<dev>/$USER/<system>
node_dir() { echo "/mnt/$1/$USER/$2"; }
mpirun_hosts() {  # nodes(space list) ppn cmd...
  local hosts="$1" ppn=$2; shift 2
  local n; n=$(wc -w <<< "$hosts")
  # PRRTE's session dirs default to /tmp on every node: keep them node-local
  # on NVMe (Ares root partitions fill up; /tmp is off limits).
  local pt=${PRTE_TMPDIR_BASE:-/mnt/nvme/$USER/prte} h
  for h in $hosts; do ssh -n -o BatchMode=yes "$h" "mkdir -p $pt"; done
  "$MPI_HOME/bin/mpiexec" --prtemca prte_launch_agent "$PRTED" \
    --prtemca prte_tmpdir_base "$pt" --prtemca prte_silence_shared_fs 1 \
    -n $((n * ppn)) --map-by "ppr:${ppn}:node" \
    --host "$(for h in $hosts; do printf '%s:%s,' "$h" "$ppn"; done | sed 's/,$//')" \
    --mca btl tcp,self --mca btl_tcp_if_include $DATA_IF --mca oob_tcp_if_include $MGMT_IF \
    --prtemca prte_if_include $MGMT_IF \
    -x PATH -x LD_LIBRARY_PATH "$@"
}
