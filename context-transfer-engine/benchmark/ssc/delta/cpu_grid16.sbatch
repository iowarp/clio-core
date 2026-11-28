#!/bin/bash
# The 16 GB large-scale grid on an exclusive Delta CPU node (2x AMD EPYC 7763, 745 GB local NVMe /tmp):
# grids need no GPU, and the GPU queue is the bottleneck. All 11 WfCommons phases at the largest
# WfInstances sizes (SSC_SCALE=large), 24 compositions, 3 repeats. Resumable: rerun to continue.
#SBATCH -A bekn-delta-cpu
#SBATCH -p cpu
#SBATCH -J ssc_grid16
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 16:00:00
#SBATCH -o /u/rpawar/clio-core-ssc/ssc_work/logs/grid16-%j.out
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh
G=$RES/grid; OUT=$G/grid_16g_wf.jsonl
[ -f $G/grid_16g_wf.done ] && { echo "already done"; exit 0; }
PH=mt_project,mt_fit,ep_fastq,ep_map,kg_vcf,kg_indiv,cy_season,sk_realign,sk_gvcf,sg_decon,sra_fastq
export SSC_DEADLINE=$(( $(date +%s) + 15*3600 + 30*60 ))
cd $HERE
env SSC_SCALE=large SSC_SETUP_S=1500 SSC_DRAM_GB=16 SSC_DISK_GB=48 taskset -c 0-31 \
  ctr python3 run_grid.py $OUT --phases $PH --repeat 3
setups=$(python3 -c "import json;print(len({json.dumps(json.loads(l)['composition'],sort_keys=True) for l in open('$OUT')}))")
echo "$(date +%T) grid 16g: $setups/24 setups"
if [ "$setups" = 24 ]; then cat $OUT >> $G/grid_16g.jsonl; touch $G/grid_16g_wf.done; echo DONE
else sbatch $HERE/delta/cpu_grid16.sbatch; fi      # not finished: continue in a new job
