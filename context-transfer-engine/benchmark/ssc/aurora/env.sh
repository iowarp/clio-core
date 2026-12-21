# Sourced inside a PBS job on Aurora. Paths, ports and node-local state for the SSC harness.
: "${REPO:=$HOME/clio-core-ssc}"
: "${SSC_BASE:=/lus/flare/projects/IOWarp/raznaee/accio}"
export REPO SSC_BASE
export HERE=$REPO/context-transfer-engine/benchmark/ssc
export CLIO_BIN=$REPO/build/bin
export PY=$HOME/miniconda3/bin/python3
export LD_LIBRARY_PATH=$CLIO_BIN:$HOME/miniconda3/envs/iowarp/lib:${LD_LIBRARY_PATH:-}
JOB=${PBS_JOBID%%.*}; JOB=${JOB:-$$}
export RANKID=${PALS_RANKID:-0}
export SSC_TMP=/tmp/ssc_${JOB}_$RANKID
export SSC_ROOT=$SSC_TMP/root SSC_QUEUE_ROOT=$SSC_TMP/q
export JEV_QUEUE=$SSC_QUEUE_ROOT/live_queue
export SSC_PORT=$((9100 + (${JOB//[^0-9]/} + RANKID) % 700))
export SSC_VIZ=false
export RES=$SSC_BASE/results
mkdir -p $SSC_ROOT $SSC_QUEUE_ROOT $RES $SSC_BASE/logs
export GS_CAMPAIGN=$SSC_BASE/campaign
