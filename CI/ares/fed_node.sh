#!/bin/bash
# Start, kill or stop one federation runtime (issue #270): a single-node clio
# runtime on <host> with no hostfile, so no two of them form a cluster. Used by
# run_distributed.sh to bring the federation suite up and down, and by the
# federation test itself (CLIO_FED_NODE_CMD) to kill and restart federations
# in the middle of the run.
#
#   fed_node.sh start <host>   start the runtime, wait for it, compose fed_test
#   fed_node.sh kill  <host>   SIGKILL it (a crash: no goodbye to anyone)
#   fed_node.sh stop  <host>   graceful stop
#
# Needs (exported by run_distributed.sh): FED_SCRATCH (node-local dir),
# FED_LOGS, FED_COMPOSE, CLIO_PORT, CLIO_BIND_ADDR, and clio_run on PATH.
# Works from a Slurm step on another node (srun --overlap nests).
set -u
cmd=${1:?start|kill|stop} host=${2:?host}
ON=(srun --overlap -N1 -n1 -w "$host")
# Per-host HOME: the runtime's storage root (~/.clio) stays node-local.
ENV="export HOME=$FED_SCRATCH/home; mkdir -p \$HOME;"

case $cmd in
  start)
    # setsid + nohup: the runtime's srun step must outlive the caller (the
    # test runs this through system()).
    setsid nohup "${ON[@]}" bash -c "$ENV exec clio_run runtime start --fresh" \
      >>"$FED_LOGS/federation-runtime-$host.log" 2>&1 </dev/null &
    for _ in $(seq 1 60); do
      if "${ON[@]}" bash -c "$ENV clio_run status" >/dev/null 2>&1; then
        exec "${ON[@]}" bash -c "$ENV clio_run compose start $FED_COMPOSE" \
          >>"$FED_LOGS/federation-compose-$host.log" 2>&1
      fi
      sleep 2
    done
    echo "fed_node: runtime on $host not ready after 120 s" >&2
    exit 1
    ;;
  kill)
    exec "${ON[@]}" pkill -9 -u "$USER" -f "[c]lio_run runtime start"
    ;;
  stop)
    exec timeout 60 "${ON[@]}" bash -c "$ENV clio_run runtime stop --grace-period 2000" \
      >/dev/null 2>&1
    ;;
  *)
    echo "usage: fed_node.sh start|kill|stop <host>" >&2
    exit 2
    ;;
esac
