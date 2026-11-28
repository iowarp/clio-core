#!/bin/bash
# The 0.5 GB DRAM + parallel FS setup (second tier on Lustre /work/hdd), remeasured in full on an
# exclusive Delta CPU node (2x AMD EPYC 7763) so the whole grid comes from one node type. The 11
# WfCommons phases at campaign size, 24 compositions, 3 repeats. Resumable: rerun to continue.
# When complete, the earlier partial GPU-node rows are kept as grid_05gp_gpunode_*.jsonl and the
# node's grid (grid_05gp.jsonl) is replaced by this one.
#SBATCH -A bekn-delta-cpu
#SBATCH -p cpu
#SBATCH -J ssc_grid05gp
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 16:00:00
#SBATCH -o /u/rpawar/clio-core-ssc/ssc_work/logs/grid05gp-%j.out
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh
G=$RES/grid; OUT=$G/grid_05gp_cpu.jsonl
[ -f $G/grid_05gp_cpu.done ] && { echo "already done"; exit 0; }
PH=mt_project,mt_fit,ep_fastq,ep_map,kg_vcf,kg_indiv,cy_season,sk_realign,sk_gvcf,sg_decon,sra_fastq
TIER=/work/hdd/bekn/rpawar/ssc_tier/cpu_$JOB; mkdir -p $TIER
export SSC_DEADLINE=$(( $(date +%s) + 15*3600 + 30*60 ))
cd $HERE
env SSC_DISK_DIR=$TIER SSC_SETUP_S=900 SSC_DRAM_GB=0.5 SSC_DISK_GB=2 taskset -c 0-31 \
  ctr python3 run_grid.py $OUT --phases $PH --repeat 3
rm -f "${TIER:?}"/cte_disk_tier.dat*; rmdir "$TIER" 2>/dev/null
setups=$(python3 -c "import json;print(len({json.dumps(json.loads(l)['composition'],sort_keys=True) for l in open('$OUT')}))")
echo "$(date +%T) grid 05gp (CPU node): $setups/24 setups"
if [ "$setups" = 24 ]; then
  for f in grid_05gp.jsonl grid_05gp_wf.jsonl grid_05gp_wf2.jsonl; do
    [ -f $G/$f ] && mv $G/$f $G/${f/grid_05gp/grid_05gp_gpunode}
  done
  cp $OUT $G/grid_05gp.jsonl
  touch $G/grid_05gp_wf.done $G/grid_05gp_wf2.done $G/grid_05gp_cpu.done; echo DONE
else sbatch $HERE/delta/cpu_grid05gp.sbatch; fi      # not finished: continue in a new job
