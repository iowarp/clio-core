#!/bin/bash
# Same-period re-measure of the light phases that drift on Lustre (2026-12-19; new file, grid_task_v2.sh unchanged).
# All 24 compositions of one phase are measured together on a few nodes: one repeat per run, repeat 1 of every
# composition (shuffled order) before repeat 2, then repeat 3, so each composition sees the same Lustre period.
# Phases go one after the other. Runs are claimed from $LIST (written by grid_st.pbs) with atomic mkdir.
# A run starts only while the shared project uses less than QUOTA_GB (each run holds at most ~38 GB on flare).
# Resumable: finished runs are skipped. Env: TAG, SSC_DRAM_GB, SSC_DISK_GB, SSC_SCALE, END, LIST.
source $HOME/clio-core-ssc/context-transfer-engine/benchmark/ssc/aurora/env.sh
QUOTA_GB=${QUOTA_GB:-880}
P=$RES/grid/parts_${TAG}st; CL=$RES/grid/claims_${TAG}st_$JOB
mkdir -p $P $CL
used_gb() { lfs quota -p 20691 /lus/flare 2>/dev/null | awk 'NR==3{v=$2; sub(/\*/,"",v); print int(v/1048576)}'; }
export SSC_DISK_DIR=${TIER_ROOT:-$SSC_BASE/tier}/${TAG}st_${JOB}_$RANKID; mkdir -p $SSC_DISK_DIR
cd $HERE
while read -r c ph r; do
  [ $(( END - $(date +%s) )) -lt 1500 ] && break
  f=$P/${c}__${ph}__r$r.jsonl
  [ -s $f ] && continue
  mkdir $CL/${c}__${ph}__r$r 2>/dev/null || continue
  while :; do u=$(used_gb); [ -n "$u" ] && [ "$u" -lt $QUOTA_GB ] && break; sleep 30
    [ $(( END - $(date +%s) )) -lt 1500 ] && { rmdir $CL/${c}__${ph}__r$r; break 2; }; done
  t0=$(date +%s); rm -f $f.tmp
  SSC_DEADLINE=$END SSC_SETUP_S=0 timeout $(( END - $(date +%s) - 60 )) \
    taskset -c 0-31 $PY run_grid.py $f.tmp --phases $ph --repeat 1 --only $c >> $SSC_BASE/logs/gridst_${TAG}_$c.log 2>&1
  n=$(grep -c . $f.tmp 2>/dev/null)
  if [ "${n:-0}" -ge 1 ]; then mv $f.tmp $f; else rm -f $f.tmp; rmdir $CL/${c}__${ph}__r$r 2>/dev/null; fi
  echo "$(hostname) $(date +%T) $c $ph r$r rows=${n:-0} $(( $(date +%s) - t0 ))s project_used_gb=$(used_gb)"
done < $LIST
rm -rf "${SSC_DISK_DIR:?}" "${SSC_TMP:?}"
