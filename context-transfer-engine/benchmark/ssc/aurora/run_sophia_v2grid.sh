#!/bin/bash
# Copy of run_sophia.sh that scores on the merged grid_<tag>_v2.jsonl (trial runs before the final grids).
# Offline replay with a model hosted on the ALCF inference service (Sophia), from a login node.
# One process + one s1_bridge per (setup, context); needs `alcf-tokens login inference` once.
#   aurora/run_sophia.sh <model> "<contexts>" "<setups>" [suffix] [seeds]
#   e.g. aurora/run_sophia.sh openai/gpt-oss-20b+low "v13 v13x none" "a4gp a8gp a16gp a2gp"
# Extra env (SSC_K, SSC_SIM_MAX) passes through; give a suffix so outputs don't collide.
cd $HOME/clio-core-ssc/context-transfer-engine/benchmark/ssc
M="sophia:$1"; CTX=$2; SETUPS=$3; SUF=${4:-}; SEEDS=${5:-101-110}
B=/lus/flare/projects/IOWarp/raznaee/accio; O=$B/results/offline_sophia; PY=$HOME/miniconda3/bin/python3
W=${SOPHIA_WORK:-/tmp/sophia_$USER}; mkdir -p $O $W/logs
export GS_CAMPAIGN=$B/campaign
declare -A DRAM=([a16gp]=16 [a4gp]=4 [a8gp]=8 [a2gp]=2 [d4gp]=4 [d16gp]=16 [s4gp]=4)
grid() { echo $B/results/grid/grid_$1_v2.jsonl; }   # copy (2026-12-19): current merged grids
run() { local tag=$1 ctx=$2 var="$2@$M" id=${1}_${2}${SUF}_$(echo "$M" | tr ':./+' '____')
  local q=$W/q_$id qd; qd=$q/live_queue_s1_$(echo "$M" | tr ':.' '__'); mkdir -p "$qd"
  local out=$O/${tag}_wf_$(echo "$var" | tr ':.@+/' '_____')$SUF.jsonl
  [ -s $out ] && { echo "skip $out"; return; }
  SSC_TOKEN_LOG=$O/tokens_${tag}_${ctx}${SUF}_$(echo "$M" | tr ':./+' '____').jsonl \
    $PY s1_bridge.py "$qd" "$M" > $W/logs/bridge_$id.log 2>&1 & local br=$!
  rm -f $out.tmp
  SSC_QUEUE_ROOT=$q SSC_SCALE=large SSC_DRAM_GB=${DRAM[$tag]} SSC_DISK_GB=48 $PY ablate_ssc.py $out.tmp \
    --seeds $SEEDS --grid $(grid $tag) --app wf --experience wf --variants "$var" > $W/logs/ablate_$id.log 2>&1 \
    && [ -s $out.tmp ] && mv $out.tmp $out
  echo "$(date +%T) $tag $ctx$SUF $M rc=$?"; kill $br
}
for tag in $SETUPS; do for ctx in $CTX; do run $tag $ctx & sleep 2; done; done; wait; echo "ALL DONE $1 $SUF"
