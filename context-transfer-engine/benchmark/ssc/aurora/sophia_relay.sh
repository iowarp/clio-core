#!/bin/bash
# Run on a login node while a live job with s1:sophia:* arms is queued or running. Aurora compute
# nodes cannot reach the ALCF inference service, so live_plan.sh/live_arm.sh put each arm's request
# queue under $SSC_BASE/squeue/<job>_<arm>/; this loop starts one s1_bridge.py per queue (token log
# next to it) and stops the bridges of jobs that have ended.
#   nohup aurora/sophia_relay.sh > relay.log 2>&1 &
SQ=/lus/flare/projects/IOWarp/raznaee/accio/squeue; HERE=$(cd $(dirname $0)/.. && pwd)
PY=${PY:-$HOME/miniconda3/bin/python3}; mkdir -p $SQ
while true; do
  for d in $SQ/*/; do
    d=${d%/}; [ -f $d/model ] || continue; job=${d##*/}; job=${job%%_*}
    if ! qstat $job >/dev/null 2>&1 || qstat -x $job 2>/dev/null | tail -1 | grep -qE ' [FE] '; then
      [ -f $d/pid ] && kill $(cat $d/pid) 2>/dev/null; rm -f $d/pid; continue
    fi
    if [ -f $d/pid ] && kill -0 $(cat $d/pid) 2>/dev/null; then continue; fi
    m=$(cat $d/model); mq=$d/live_queue_s1_$(echo "$m" | tr ':.' '__')
    (cd $HERE && SSC_TOKEN_LOG=$d/tokens.jsonl exec $PY s1_bridge.py "$mq" "$m" >> $d/bridge.log 2>&1) &
    echo $! > $d/pid; echo "$(date +%T) bridge $! for $d"
  done
  sleep 10
done
