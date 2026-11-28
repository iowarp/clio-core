#!/bin/bash
# Live end-to-end runs at large scale: the 16 GB DRAM + 48 GB NVMe setup (SSC_SCALE=large) on a Delta
# CPU node, the node type its grid was measured on. Each arm drives the storage runtime through the
# campaign's schedule 301; qwen3:4b (thinking off) is served by Ollama on the CPU, so decision times are
# CPU times (async mode hides them behind I/O). REP selects the repeat (r1, r2, ...).
#   REP=1 sbatch cpu_live16.sbatch
#SBATCH -A bekn-delta-cpu
#SBATCH -p cpu
#SBATCH -J ssc_live16
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 05:00:00
#SBATCH -o /u/rpawar/clio-core-ssc/ssc_work/logs/live16-%j.out
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh
LOGDIR=$RES/live16_$JOB; mkdir -p $LOGDIR
G=$RES/grid; L=$RES/live/16g_wf; mkdir -p $L
REP=${REP:-1}
WFPH=mt_project,mt_fit,ep_fastq,ep_map,kg_vcf,kg_indiv,cy_season,sk_realign,sk_gvcf,sg_decon,sra_fastq
cd $HERE
export SSC_NUM_THREAD=60
CUDA_VISIBLE_DEVICES= start_ollama c0 11600 64-123 || exit 1
start_bridge qwen3:4b 11600 $SSC_TMP/q0 124-127
read best worst < <(env SSC_SCALE=large ctr python3 choose_fixed.py $G/grid_16g.jsonl $WFPH 2>/dev/null)
echo "hand-tuned fixed stack for 16g: $best"
ARMS=("s1-ssc12-async s1:qwen3:4b --ssc v12d --rules --async-decide" "fixed-default fixed:dram-nocache-noidx-none"
      "fixed-best fixed:$best" "s1-ssc12 s1:qwen3:4b --ssc v12d --rules" "rules heuristic2" "oracle oracle")
for a in "${ARMS[@]}"; do
  set -- $a; arm=$1; shift
  out=$L/${arm}_s301_r$REP.jsonl
  [ -s $out ] && continue
  SSC_SCALE=large SSC_QUEUE_ROOT=$SSC_TMP/q0 SSC_DRAM_GB=16 SSC_DISK_GB=48 taskset -c 0-31 \
    ctr python3 e2e.py "$@" $out.tmp --schedule fseed:301 --experience wf --grid $G/grid_16g.jsonl > ${out%.jsonl}.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && mv "$out.tmp" "$out" || { rm -f "${out:?}.tmp"; tail -5 ${out%.jsonl}.log; }
  echo "$(date +%T) live16 $arm r$REP rc=$rc"
done
