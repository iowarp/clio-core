#!/bin/bash
# Copy of grid_task_idx.sh (v2: + index-off cells of drifted phases). Orig: copy of grid_task.sh for the index-on re-measure (TAG like a4gpix). One rank of a grid job: claims (composition, phase) tasks of the 24 x 11 grid from a shared list and
# measures each with 3 repeats on a fresh runtime, second tier on flare. Light phases are claimed first;
# a heavy task that finds no free slot is left for a later pass instead of blocking the rank.
# Resumable: finished tasks are skipped. Env from the job: TAG, SSC_DRAM_GB, SSC_DISK_GB, SSC_SCALE,
# END (epoch s when the job ends).
source $HOME/clio-core-ssc/context-transfer-engine/benchmark/ssc/aurora/env.sh
# Re-measure after the indexer fix (2026-12-14): only the 12 index-on compositions, plus the default
# stack as a same-day drift check against the old index-off cells.
# v2 (2026-12-16): all 24 compositions. Phases that spill to Lustre drifted since the old grid
# (default stack 1.5-5x faster today), so they get every composition re-measured; the other phases only
# need the index-on cells plus the default (as in grid_task_idx.sh). Writes into the same parts_<TAG>ix dir.
C=(dram-nocache-noidx-none dram-nocache-noidx-lz4 dram-nocache-noidx-zstd dram-nocache-idx-none
   dram-nocache-idx-lz4 dram-nocache-idx-zstd dram-cache-noidx-none dram-cache-noidx-lz4
   dram-cache-noidx-zstd dram-cache-idx-none dram-cache-idx-lz4 dram-cache-idx-zstd
   disk-nocache-noidx-none disk-nocache-noidx-lz4 disk-nocache-noidx-zstd disk-nocache-idx-none
   disk-nocache-idx-lz4 disk-nocache-idx-zstd disk-cache-noidx-none disk-cache-noidx-lz4
   disk-cache-noidx-zstd disk-cache-idx-none disk-cache-idx-lz4 disk-cache-idx-zstd)
DRIFT=" cy_season mt_project sk_realign ep_fastq sra_fastq kg_vcf "
LIGHT=(mt_fit sg_decon kg_indiv sk_gvcf ep_map cy_season mt_project sk_realign)
HEAVY=(ep_fastq sra_fastq kg_vcf)
# Heavy phases write up to 23 GB per window to Lustre. The IOWarp project quota (1 TB, shared) bounds
# what may be in flight: at most HEAVY_SLOTS heavy tasks run at once across all nodes (atomic mkdir
# slots on flare), and a heavy task starts only while the project uses less than QUOTA_GB.
HEAVY_SLOTS=${HEAVY_SLOTS:-3}; QUOTA_GB=${QUOTA_GB:-920}
P=$RES/grid/parts_$TAG; CL=$RES/grid/claims_${TAG}_$JOB; SLOTS=$RES/grid/slots_${TAG}_$JOB
mkdir -p $P $CL $SLOTS
used_gb() { lfs quota -p 20691 /lus/flare 2>/dev/null | awk 'NR==3{v=$2; sub(/\*/,"",v); print int(v/1048576)}'; }
try_slot() {   # one attempt, no waiting
  local u; u=$(used_gb); [ -n "$u" ] && [ "$u" -lt $QUOTA_GB ] || return 1
  for ((k = 0; k < HEAVY_SLOTS; k++)); do mkdir $SLOTS/s$k 2>/dev/null && { SLOT=$SLOTS/s$k; return 0; }; done
  return 1
}
export SSC_DISK_DIR=${TIER_ROOT:-$SSC_BASE/tier}/${TAG}_${JOB}_$RANKID; mkdir -p $SSC_DISK_DIR
cd $HERE
measure() {    # $1 composition, $2 phase; the task is already claimed
  local c=$1 ph=$2 f=$P/${1}__$2.jsonl t0 n
  t0=$(date +%s)
  rm -f "$f.tmp"    # a task killed at a previous job's walltime leaves partial rows
  SSC_DEADLINE=$END SSC_SETUP_S=0 timeout $(( END - $(date +%s) - 60 )) \
    taskset -c 0-31 $PY run_grid.py $f.tmp --phases $ph --repeat 3 --only $c >> $SSC_BASE/logs/grid_${TAG}_$c.log 2>&1
  n=$(grep -c . $f.tmp 2>/dev/null)
  if [ "${n:-0}" -ge 3 ]; then mv $f.tmp $f; else rm -f $f.tmp; rmdir $CL/${c}__$ph 2>/dev/null; fi
  echo "$(hostname) $(date +%T) $c $ph rows=${n:-0} $(( $(date +%s) - t0 ))s project_used_gb=$(used_gb)"
}
while [ $(( END - $(date +%s) )) -ge 900 ]; do
  pending=0; did=0
  for ph in "${HEAVY[@]}" "${LIGHT[@]}"; do
    heavy=0; [[ " ${HEAVY[*]} " == *" $ph "* ]] && heavy=1
    for c in "${C[@]}"; do
      [ $(( END - $(date +%s) )) -lt 900 ] && break 3
      [[ $c == *-noidx-* && $c != dram-nocache-noidx-none && $DRIFT != *" $ph "* ]] && continue
      [ -s $P/${c}__$ph.jsonl ] && continue
      [ -d $CL/${c}__$ph ] && continue
      pending=1
      SLOT=""
      if [ $heavy = 1 ]; then try_slot || continue; fi
      if mkdir $CL/${c}__$ph 2>/dev/null; then
        measure $c $ph; did=1
      fi
      [ -n "$SLOT" ] && rmdir $SLOT
    done
  done
  [ $pending = 0 ] && { echo "$(hostname) nothing left to claim"; break; }
  [ $did = 0 ] && sleep $(( 20 + RANDOM % 20 ))   # only heavy tasks left and no slot free
done
rm -rf "${SSC_DISK_DIR:?}" "${SSC_TMP:?}"
