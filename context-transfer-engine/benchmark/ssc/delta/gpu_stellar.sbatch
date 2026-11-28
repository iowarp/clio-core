#!/bin/bash
# STELLAR-style tuner (compet_stellar.py) on one shared GPU: qwen3:14b with thinking, the four setups
# concurrently against one Ollama server. Resumable; resubmits itself until every setup is done.
#SBATCH -A bekn-delta-gpu
#SBATCH -p gpuA40x4-interactive
#SBATCH -J ssc_stellar
#SBATCH -N 1 -n 1 -c 16 --gpus=1 --mem=60G
#SBATCH -t 01:00:00
#SBATCH -o /u/rpawar/clio-core-ssc/ssc_work/logs/stellar-%j.out
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh
LOGDIR=$RES/stellar_$JOB; mkdir -p $LOGDIR
O=$RES/offline; cd $HERE
OLLAMA_NUM_PARALLEL=4 OLLAMA_HOST=127.0.0.1:11700 OLLAMA_MODELS=$SSC_BASE/models OLLAMA_KEEP_ALIVE=-1 \
  OLLAMA_CONTEXT_LENGTH=16384 $SSC_BASE/ollama/bin/ollama serve > $LOGDIR/ollama.log 2>&1 &
for _ in $(seq 120); do curl -s http://127.0.0.1:11700/api/version >/dev/null && break; sleep 1; done
SETUPS="16g:16:48:nvme 16gp:16:48:pfs L4gp:4:48:pfs 1g:1:2:nvme"
for s in $SETUPS; do IFS=: read n d k t <<< "$s"
  out=$O/${n}_wf_f_${n}_stellar.jsonl; [ -s $out ] && continue
  large=""; [[ $n == 16g* || $n == L* ]] && large=SSC_SCALE=large
  env $large OLLAMA_URL=http://127.0.0.1:11700 timeout 3300 ctr python3 compet_stellar.py $n $d $k $t $out.tmp \
    --model qwen3:14b > $LOGDIR/$n.log 2>&1 && mv $out.tmp $out &
done; wait
left=0; for s in $SETUPS; do n=${s%%:*}; [ -s $O/${n}_wf_f_${n}_stellar.jsonl ] || left=1; done
[ $left = 1 ] && sbatch $HERE/delta/gpu_stellar.sbatch
echo "$(date +%T) step done, left=$left"
