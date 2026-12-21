#!/bin/bash
# One rank of a live job: rank i runs arm i of ARMS (lines "name policy [e2e args]") through schedule
# SCHED on the live runtime, DRAM in front of a 48 GB tier on flare. Model arms start Ollama on the
# second socket (26 threads; see offline_model.sh). Env: TAG, SSC_DRAM_GB, SCHED, ARMS, REP, END.
source $HOME/clio-core-ssc/context-transfer-engine/benchmark/ssc/aurora/env.sh
mapfile -t A < <(grep -v '^\s*#' "$ARMS" | grep .)
[ "$RANKID" -lt "${#A[@]}" ] || exit 0
read -r name policy args <<< "${A[$RANKID]}"
L=$RES/live/${TAG}_s${SCHED}; LOG=$SSC_BASE/logs/live_$JOB; mkdir -p $L $LOG
out=$L/${name}_r${REP:-1}.jsonl
[ -s $out ] && { echo "$name done already"; exit 0; }
export SSC_DISK_DIR=$SSC_BASE/tier/live_${JOB}_$RANKID; mkdir -p $SSC_DISK_DIR
if [ "$policy" = "fixed-best" ]; then
  read best worst < <(cd $HERE && SSC_SCALE=large $PY choose_fixed.py $RES/grid/grid_$TAG.jsonl \
    mt_project,mt_fit,ep_fastq,ep_map,kg_vcf,kg_indiv,cy_season,sk_realign,sk_gvcf,sg_decon,sra_fastq)
  policy=fixed:$best
fi
QR=$SSC_QUEUE_ROOT
if [[ $policy == s1:sophia:* ]]; then
  # hosted model on the ALCF inference service. The compute nodes cannot reach it (the proxy does not
  # answer them), so the request queue lives on flare and aurora/sophia_relay.sh, on a login node,
  # runs the bridge for it.
  QR=$SSC_BASE/squeue/${JOB}_${TAG}_${name}_r${REP:-1}; m=${policy#s1:}; mkdir -p "$QR/live_queue_s1_$(echo "$m" | tr ':.' '__')"
  echo "$m" > $QR/model
elif [[ $policy == s1:* ]]; then
  m=${policy#s1:}; port=$((11500 + (${JOB//[^0-9]/} + RANKID) % 400)); q=$SSC_QUEUE_ROOT
  CUDA_VISIBLE_DEVICES= OLLAMA_HOST=127.0.0.1:$port OLLAMA_MODELS=$SSC_BASE/models OLLAMA_KEEP_ALIVE=-1 \
    OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=16384 taskset -c 52-103 \
    $SSC_BASE/ollama/bin/ollama serve > $LOG/ollama_$name.log 2>&1 &
  for _ in $(seq 120); do curl -s --noproxy '*' http://127.0.0.1:$port/api/version >/dev/null && break; sleep 1; done
  mq=$q/live_queue_s1_$(echo "$m" | tr ':.' '__'); mkdir -p $mq
  curl -s --noproxy '*' http://127.0.0.1:$port/api/generate -d "{\"model\":\"${m%+think}\",\"keep_alive\":-1,\"options\":{\"num_ctx\":16384,\"num_thread\":26}}" >/dev/null
  (cd $HERE && SSC_TOKEN_LOG=$LOG/tokens_$name.jsonl SSC_NUM_THREAD=26 OLLAMA_URL=http://127.0.0.1:$port no_proxy='*' taskset -c 52-103 \
    $PY s1_bridge.py $mq "$m" > $LOG/bridge_$name.log 2>&1 &)
fi
cd $HERE; t0=$(date +%s)
SSC_QUEUE_ROOT=$QR SSC_SCALE=large SSC_DISK_GB=48 timeout $(( END - $(date +%s) - 120 )) taskset -c 0-31 \
  $PY e2e.py $policy $out.tmp --schedule fseed:$SCHED --experience wf --grid $RES/grid/grid_$TAG.jsonl $args \
  > $LOG/$name.log 2>&1
rc=$?
if [ $rc = 0 ]; then mv $out.tmp $out; else mv $out.tmp $out.partial 2>/dev/null; fi
echo "$(hostname) $name rc=$rc $(( $(date +%s) - t0 ))s windows=$(cat $out $out.partial 2>/dev/null | wc -l)"
pkill -f "ollama serve" 2>/dev/null; pkill -f s1_bridge.py 2>/dev/null
rm -rf "${SSC_DISK_DIR:?}" "${SSC_TMP:?}"
