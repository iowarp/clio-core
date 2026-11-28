#!/bin/bash
# Large scale, DRAM in front of the parallel file system: 4 GB DRAM + a 48 GB second tier on Lustre
# (/work/hdd), the 11 WfCommons phases at the largest WfInstances sizes (SSC_SCALE=large), 24
# compositions x 3 repeats. Split over a job array on exclusive CPU nodes (2x AMD EPYC 7763), two
# compositions per task; at most 8 tasks at once to bound the load on Lustre and the project quota.
# Each task writes grid/partsL4gp/<composition>.jsonl; merge_grid16p.sh L4gp assembles grid_L4gp.jsonl.
#SBATCH -A bekn-delta-cpu
#SBATCH -p cpu
#SBATCH -J ssc_gridL4p
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 05:00:00
#SBATCH --array=0-11%8
#SBATCH -o /u/rpawar/clio-core-ssc/ssc_work/logs/gridL4p-%A_%a.out
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh
G=$RES/grid; P=$G/partsL4gp; mkdir -p $P
PH=mt_project,mt_fit,ep_fastq,ep_map,kg_vcf,kg_indiv,cy_season,sk_realign,sk_gvcf,sg_decon,sra_fastq
C=(dram-nocache-noidx-none dram-nocache-noidx-lz4 dram-nocache-noidx-zstd dram-nocache-idx-none
   dram-nocache-idx-lz4 dram-nocache-idx-zstd dram-cache-noidx-none dram-cache-noidx-lz4
   dram-cache-noidx-zstd dram-cache-idx-none dram-cache-idx-lz4 dram-cache-idx-zstd
   disk-nocache-noidx-none disk-nocache-noidx-lz4 disk-nocache-noidx-zstd disk-nocache-idx-none
   disk-nocache-idx-lz4 disk-nocache-idx-zstd disk-cache-noidx-none disk-cache-noidx-lz4
   disk-cache-noidx-zstd disk-cache-idx-none disk-cache-idx-lz4 disk-cache-idx-zstd)
TIER=/work/hdd/bekn/rpawar/ssc_tier/L4gp_${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID; mkdir -p $TIER
trap 'rm -rf "${TIER:?}"' EXIT
export SSC_DEADLINE=$(( $(date +%s) + 4*3600 + 45*60 ))
cd $HERE
for c in ${C[$((2 * SLURM_ARRAY_TASK_ID))]} ${C[$((2 * SLURM_ARRAY_TASK_ID + 1))]}; do
  [ -s $P/$c.jsonl ] && { echo "$c already measured"; continue; }
  env SSC_SCALE=large SSC_DISK_DIR=$TIER SSC_SETUP_S=600 SSC_DRAM_GB=4 SSC_DISK_GB=48 taskset -c 0-31 \
    ctr python3 run_grid.py $P/$c.jsonl.tmp --phases $PH --repeat 3 --only $c
  n=$(grep -c . $P/$c.jsonl.tmp 2>/dev/null)
  if [ "${n:-0}" -ge 33 ]; then mv $P/$c.jsonl.tmp $P/$c.jsonl; else rm -f $P/$c.jsonl.tmp; fi
  echo "$(date +%T) $c rows=${n:-0}"
done
