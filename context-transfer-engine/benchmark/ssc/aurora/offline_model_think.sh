#!/bin/bash
# Copy of offline_model.sh for thinking runs: 16384-token thinking budget, 20480 context.
# One rank of an offline model job: two lanes (one per socket), each with its own Ollama server on the
# CPU and its own S1 bridge, claim units from UNITS and replay them with ablate_ssc.py on a complete grid.
# UNITS: a file with one "tag variant seeds" per line (aurora/units_*.txt), claimed in order.
# Resumable: a unit with a finished output is skipped; a failed unit releases its claim.
source $HOME/clio-core-ssc/context-transfer-engine/benchmark/ssc/aurora/env.sh
B=$SSC_BASE; O=$RES/offline; CL=$RES/offline/claims_$JOB; LOG=$B/logs/off_$JOB; mkdir -p $O $CL $LOG
declare -A DRAM=([a16gp]=16 [a4gp]=4 [a8gp]=8 [a2gp]=2)
mapfile -t U < <(grep -v '^\s*#' "$UNITS" | grep .)
cd $HERE

lane() {   # lane <id> <cpu list> <threads>
  local id=$1 cpus=$2 nt=$3 port=$((11500 + (${JOB//[^0-9]/} + 2 * RANKID + $1) % 400))
  local q=$SSC_TMP/q$id; mkdir -p $q
  CUDA_VISIBLE_DEVICES= OLLAMA_HOST=127.0.0.1:$port OLLAMA_MODELS=$B/models OLLAMA_KEEP_ALIVE=-1 \
    OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=20480 \
    taskset -c $cpus $B/ollama/bin/ollama serve > $LOG/ollama_$(hostname)_$id.log 2>&1 &
  local srv=$!
  for _ in $(seq 120); do curl -s --noproxy '*' http://127.0.0.1:$port/api/version >/dev/null && break; sleep 1; done
  declare -A br=()
  for u in "${U[@]}"; do
    read -r tag var seeds <<< "$u"
    local m=${var#*@} out=$O/${tag}_wf_$(echo "$var" | tr ':.@+' '____')${OSUF:-}$( [[ $seeds != *-* ]] && echo _s$seeds).jsonl
    [ -s $out ] && continue
    mkdir $CL/$(basename $out .jsonl) 2>/dev/null || continue
    if [ -z "${br[$m]:-}" ]; then          # load the model, then serve its queue
      local mq=$q/live_queue_s1_$(echo "$m" | tr ':.' '__'); mkdir -p $mq
      curl -s --noproxy '*' http://127.0.0.1:$port/api/generate -d "{\"model\":\"${m%%+*}\",\"keep_alive\":-1,\"options\":{\"num_ctx\":20480,\"num_thread\":$nt}}" >/dev/null
      SSC_TOKEN_LOG=$LOG/tokens_$(hostname)_${id}_${m//[:.+]/_}.jsonl SSC_NUM_THREAD=$nt SSC_NUM_CTX=20480 SSC_THINK_TOKENS=16384 OLLAMA_URL=http://127.0.0.1:$port no_proxy='*' taskset -c $cpus \
        $PY s1_bridge.py $mq "$m" > $LOG/bridge_$(hostname)_${id}_${m//[:.+]/_}.log 2>&1 &
      br[$m]=$!
    fi
    local t0=$(date +%s); rm -f $out.tmp
    SSC_QUEUE_ROOT=$q SSC_SCALE=large SSC_DRAM_GB=${DRAM[$tag]} SSC_DISK_GB=48 \
      timeout $(( END - $(date +%s) - 120 )) taskset -c $cpus \
      $PY ablate_ssc.py $out.tmp --seeds $seeds --grid $RES/grid/grid_$tag.jsonl --app wf --experience wf \
      --variants "$var" >> $LOG/ablate_$(hostname)_$id.log 2>&1
    local rc=$?
    if [ $rc = 0 ] && [ -s $out.tmp ]; then mv $out.tmp $out; else rmdir $CL/$(basename $out .jsonl); fi
    echo "$(hostname) lane$id $(date +%T) $tag $var rc=$rc $(( $(date +%s) - t0 ))s"
    [ $(( END - $(date +%s) )) -lt 600 ] && break
  done
  kill ${br[@]} $srv 2>/dev/null
}
# 26 threads on 52 cores: 52 threads pinned to 52 cores spin against the server threads (90 s per answer
# instead of 0.1 s, aurora/ollama_probe.pbs)
lane 0 0-51 26 & lane 1 52-103 26 & wait
rm -rf "${SSC_TMP:?}"
