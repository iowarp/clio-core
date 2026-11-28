#!/bin/bash
# Offline decision units on a Delta CPU node: qwen3:4b (thinking off) served by Ollama on the CPU.
# Accuracy and slowdown only: decision times are CPU times, not comparable with the GPU runs (the
# paper's decision times come from the GPU runs). Same unit names, outputs and done flags as
# wf_step.sbatch, so a GPU step skips what this job finished, and vice versa.
#   UNITS="f_16g_v13:16g:v13d@qwen3:4b f_16g_nomodel:16g:const,rules,rulesh,wknn10,guards" sbatch cpu_units.sbatch
# Two lanes, each with its own Ollama server on 60 cores.
#SBATCH -A bekn-delta-cpu
#SBATCH -p cpu
#SBATCH -J ssc_units
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 06:00:00
#SBATCH -o /u/rpawar/clio-core-ssc/ssc_work/logs/units-%j.out
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh
LOGDIR=$RES/units_$JOB; mkdir -p $LOGDIR
G=$RES/grid; O=$RES/offline; D=$RES/wf_done
declare -A DRAM=([1g]=1 [05g]=0.5 [05gp]=0.5 [16g]=16 [16gp]=16 [L4gp]=4) DISK=([1g]=2 [05g]=1.5 [05gp]=2 [16g]=48 [16gp]=48 [L4gp]=48)
cd $HERE
for N in 16gp L4gp; do [[ " $UNITS" == *":$N:"* ]] && bash $HERE/delta/merge_grid16p.sh $N; done   # assemble array grids
CPUS=([0]=0-59 [1]=64-123); PY=([0]=60-63 [1]=124-127)
lane() {
  local g=$1
  export SSC_NUM_THREAD=60               # llama.cpp: one thread per pinned core (128 threads on 60 cores crawls)
  CUDA_VISIBLE_DEVICES= start_ollama c$g $((11600 + g)) ${CPUS[$g]} || return
  start_bridge qwen3:4b $((11600 + g)) $SSC_TMP/q$g ${PY[$g]}
  for u in $UNITS; do
    IFS=: read name n vars <<< "$u"
    [ -f $D/$name.done ] && continue
    [ -f $G/grid_${n}_wf.done ] || { echo "$name: grid $n not done"; continue; }
    mkdir $D/$name.claim 2>/dev/null || continue
    touch $D/$name.claim/cpu_$JOB         # non-empty: a GPU step's stale-claim cleanup leaves it alone
    large=""; [[ $n == 16g* || $n == L* ]] && large=SSC_SCALE=large
    env $large SSC_QUEUE_ROOT=$SSC_TMP/q$g SSC_DRAM_GB=${DRAM[$n]} SSC_DISK_GB=${DISK[$n]} taskset -c ${PY[$g]} \
      ctr python3 ablate_ssc.py $O/${n}_wf_$name.jsonl.tmp --seeds 101-110 --grid $G/grid_$n.jsonl \
      --app wf --variants $vars --experience wf >> $LOGDIR/off_$g.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then mv $O/${n}_wf_$name.jsonl.tmp $O/${n}_wf_$name.jsonl; touch $D/$name.done
    else rm -f "${O:?}/${n}_wf_$name.jsonl.tmp"; fi
    rm -rf "${D:?}/$name.claim"
    echo "$(date +%T) lane $g unit $name rc=$rc"
  done
}
lane 0 & lane 1 & wait
