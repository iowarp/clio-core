#!/bin/bash
# Live runs at large scale (16 GB setup) with the model on a separate node: node 2 serves qwen3:4b
# (Ollama, CPU, thinking off) over HTTP; node 1 runs the storage runtime, the workload and Accio's
# controller, so the model's CPU and memory traffic do not share the workload's node.
#   REP=1 sbatch cpu_live16_remote.sbatch
#SBATCH -A bekn-delta-cpu
#SBATCH -p cpu
#SBATCH -J ssc_live16r
#SBATCH -N 2 --exclusive --mem=0
#SBATCH -t 02:00:00
#SBATCH -o /u/rpawar/clio-core-ssc/ssc_work/logs/live16r-%j.out
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh
LOGDIR=$RES/live16r_$JOB; mkdir -p $LOGDIR
G=$RES/grid; L=$RES/live/16g_wf; mkdir -p $L
REP=${REP:-1}
read n1 n2 < <(scontrol show hostnames $SLURM_JOB_NODELIST | tr '\n' ' ')
echo "workload node $n1, model node $n2"
srun -N1 -n1 -w $n2 --overlap bash -c "OLLAMA_HOST=0.0.0.0:11600 OLLAMA_MODELS=$SSC_BASE/models OLLAMA_KEEP_ALIVE=-1 \
  OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=16384 CUDA_VISIBLE_DEVICES= $SSC_BASE/ollama/bin/ollama serve" > $LOGDIR/ollama.log 2>&1 &
URL=http://$n2:11600
for _ in $(seq 180); do curl -s $URL/api/version >/dev/null && break; sleep 1; done
curl -s $URL/api/version || { echo "model node did not start"; exit 1; }
export SSC_NUM_THREAD=120
q=$SSC_TMP/q0/live_queue_s1_qwen3_4b; mkdir -p $q
curl -s $URL/api/generate -d "{\"model\":\"qwen3:4b\",\"keep_alive\":-1,\"options\":{\"num_ctx\":16384,\"num_thread\":120}}" >/dev/null
SSC_NUM_THREAD=120 OLLAMA_URL=$URL taskset -c 124-127 apptainer exec -B /work,/u,/tmp "$SIF" \
  python3 "$HERE/s1_bridge.py" "$q" qwen3:4b > $LOGDIR/bridge.log 2>&1 &
cd $HERE
ARMS=("s1-ssc12-async s1:qwen3:4b --ssc v12d --rules --async-decide" "s1-ssc12 s1:qwen3:4b --ssc v12d --rules" "rules heuristic2")
for a in "${ARMS[@]}"; do
  set -- $a; arm=$1; shift
  out=$L/${arm}_s301_r$REP.jsonl
  [ -s $out ] && continue
  SSC_SCALE=large SSC_QUEUE_ROOT=$SSC_TMP/q0 SSC_DRAM_GB=16 SSC_DISK_GB=48 taskset -c 0-31 \
    ctr python3 e2e.py "$@" $out.tmp --schedule fseed:301 --experience wf --grid $G/grid_16g.jsonl > ${out%.jsonl}.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && mv "$out.tmp" "$out" || { rm -f "${out:?}.tmp"; tail -5 ${out%.jsonl}.log; }
  echo "$(date +%T) live16-remote $arm r$REP rc=$rc"
done
