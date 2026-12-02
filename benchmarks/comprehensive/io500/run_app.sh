#!/bin/bash
# One application workload on one storage system configuration.
#   run_app.sh <workload> <system> <config> <outdir> <host1> [host2 ...]
# <workload>:
#   linux      git clone of the pinned Linux v6.12 mirror into the mount from
#              the first host, `git status` (timed; must list no modified
#              file), rm -rf (timed). Same workload as the clio_fs_suite's
#              app_linux_clone and the 2026-11-27 DAOS/OrangeFS references.
#   wfc:<json> one WfBench workflow (benchmarks/io500/wfcommons): inputs
#              staged by WF_STAGE_PPN ranks per node, then run under Parsl
#              with WF_WPN workers per node (srun-launched pools); makespan
#              from first submit to last task done.
# <system>/<config> as in run_io500.sh. Deploys, gates with preflight.sh,
# runs, tears down, and checks that the teardown left the hosts clean.
# Knobs: LINUX_MIRROR, WF_VENV, WF_WPN (16), WF_STAGE_PPN (8), WF_TIMEOUT.
set -uo pipefail
# Run from a private copy (bash reads scripts incrementally).
if [ -z "${RUN_APP_HERE:-}" ]; then
  export RUN_APP_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  mkdir -p "$4"; cp "${BASH_SOURCE[0]}" "$4/.run_app.sh"
  exec bash "$4/.run_app.sh" "$@"
fi
HERE=$RUN_APP_HERE; source "$HERE/../util/env.sh"
WL="$1"; SYS="$2"; CFG="$3"; OUT="$4"; shift 4; HOSTS="$*"
NN=$(wc -w <<< "$HOSTS"); H0=${HOSTS%% *}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
log() { echo "[$(date +%F' '%T)] $*" | tee -a "$OUT/run.log"; }
case "$SYS" in
  clio)   MNT=${CLIO_LOCAL_ROOT:-/mnt/nvme/$USER/clio_bench}/mnt ;;
  daos)   MNT=/mnt/$CFG/$USER/mnt_daos; export BDEV_GB=${BDEV_GB:-54} ;;
  *)      MNT=/mnt/$CFG/$USER/mnt_$SYS ;;
esac
teardown() { RUN_DIR="$OUT/deploy" "$HERE/../$SYS/teardown.sh" $( [ "$SYS" = clio ] && echo "$CFG" ) $HOSTS >> "$OUT/teardown.log" 2>&1; }
on0() { ssh -n -o BatchMode=yes "$H0" "$@"; }
log "workload=$WL system=$SYS config=$CFG nodes=$NN hosts=[$HOSTS] build=$(git -C "$REPO_ROOT" rev-parse --short HEAD)"

teardown
waited=0
until "$HERE/preflight.sh" "$SYS" "$CFG" $HOSTS > "$OUT/preflight.log" 2>&1; do
  if grep -qv 'other users busy' "$OUT/preflight.log" || (( waited >= ${PREFLIGHT_WAIT_MIN:-240} )); then
    log "PREFLIGHT FAILED (waited ${waited} min)"; tee -a "$OUT/run.log" < "$OUT/preflight.log"; exit 4
  fi
  sleep 60; waited=$(( waited + 1 ))
done
log "$(tail -1 "$OUT/preflight.log")"
t0=$(date +%s)
RUN_DIR="$OUT/deploy" "$HERE/../$SYS/deploy.sh" "$CFG" "$MNT" $HOSTS > "$OUT/deploy.log" 2>&1
rc=$?
grep -q READY "$OUT/deploy.log" && [ $rc = 0 ] || { log "DEPLOY FAILED rc=$rc"; tail -20 "$OUT/deploy.log" | tee -a "$OUT/run.log"; teardown; exit 3; }
log "deployed in $(( $(date +%s) - t0 )) s"

# secs <command...>: run on the first host, print wall seconds (3 decimals).
secs() { local a b; a=$(date +%s.%N); on0 "$@" >> "$OUT/app.log" 2>&1; local r=$?; b=$(date +%s.%N)
         awk -v a="$a" -v b="$b" 'BEGIN{printf "%.1f", b - a}'; return $r; }

case "$WL" in
  linux)
    MIRROR=${LINUX_MIRROR:-/mnt/common/llogan/mirrors/linux-v6.12.git}
    D=$MNT/linux
    tc=$(secs "timeout 5400 git -c advice.detachedHead=false clone -q --no-local file://$MIRROR $D"); crc=$?
    nf=$(on0 "git -C $D ls-files | wc -l")
    dirty=$(on0 "timeout 3600 git -C $D status --porcelain | wc -l")
    if [ "${dirty:-x}" != 0 ]; then
      log "DIRTY: $(on0 "git -C $D status --porcelain | head -5 | tr '\n' ' '")"
      on0 "cd $D && for p in \$(git status --porcelain | head -5 | awk '{print \$2}'); do stat -c '%n %s %Y' \"\$p\"; git cat-file -s :\"\$p\"; done" >> "$OUT/run.log" 2>&1
    fi
    ts=$(secs "timeout 3600 git -C $D status --porcelain > /dev/null")
    tr=$(secs "timeout 5400 rm -rf $D"); rrc=$?
    log "LINUX clone_s=$tc status_s=$ts rm_s=$tr files=$nf dirty=$dirty clone_rc=$crc rm_rc=$rrc" ;;
  wfc:*)
    WF_JSON=${WL#wfc:}; WF_NAME=$(basename "$WF_JSON" .json)
    WF_VENV=${WF_VENV:-/mnt/common/llogan/venv-wfc-ares}; WF_PY=$WF_VENV/bin/python
    WF_DIR=$MNT/wf; WF_OUT=$OUT/wf_$WF_NAME; mkdir -p "$WF_OUT"; on0 "mkdir -p $WF_DIR"
    SPPN=${WF_STAGE_PPN:-8}
    a=$(date +%s.%N)
    mpirun_hosts "$HOSTS" "$SPPN" "$WF_PY" "$REPO_ROOT/benchmarks/io500/wfcommons/wfc_stage.py" \
      "$WF_JSON" "$WF_DIR" $(( NN * SPPN )) > "$WF_OUT/stage.log" 2>&1
    src=$?; b=$(date +%s.%N)
    log "WFSTAGE wf=$WF_NAME rc=$src ranks=$(grep -c '^STAGE' "$WF_OUT/stage.log") secs=$(awk -v a="$a" -v b="$b" 'BEGIN{printf "%.1f", b - a}')"
    if [ "$src" = 0 ]; then
      JID=$(squeue -h -u "$USER" -t R -o "%i %N" | while read -r j n; do
              scontrol show hostnames "$n" | grep -qx "$H0" && { echo "$j"; break; }; done)
      HL=$(tr ' ' ',' <<< "$HOSTS")
      on0 "cd $WF_OUT && PATH=$WF_VENV/bin:\$PATH timeout ${WF_TIMEOUT:-3600} $WF_PY $REPO_ROOT/benchmarks/io500/wfcommons/wfc_run.py \
        --json $WF_JSON --workdir $WF_DIR --out $WF_OUT --nodes $NN --wpn ${WF_WPN:-16} --python $WF_PY \
        --launcher srun --srun-args '--jobid=$JID -w $HL'" > "$WF_OUT/run.log" 2>&1
      wrc=$?
      grep -E '^=== ' "$WF_OUT/run.log" | head -12 >> "$OUT/run.log"
      res=$(grep '^WFRESULT ' "$WF_OUT/run.log" | cut -d' ' -f2-)
      if [ -n "$res" ]; then
        log "WFCELL wf=$WF_NAME rc=$wrc $(python3 -c 'import json,sys; s=json.loads(sys.argv[1]); print(" ".join(f"{k}={s[k]}" for k in ("makespan_s","ok","failed","dep_failed","other_failed","agg_GBps","inputs_bad","outputs_bad","null_task_median_s")))' "$res")"
      else
        log "WFCELL wf=$WF_NAME rc=$wrc NO_RESULT"
      fi
    fi
    tr=$(secs "timeout 3600 rm -rf $WF_DIR"); log "WFCLEAN wf=$WF_NAME rm_s=$tr" ;;
  *) log "unknown workload $WL" ;;
esac
teardown
if ! "$HERE/preflight.sh" "$SYS" "$CFG" $HOSTS > "$OUT/postflight.log" 2>&1; then
  log "POSTFLIGHT: hosts not clean after teardown"; tee -a "$OUT/run.log" < "$OUT/postflight.log"
fi
log "done"
