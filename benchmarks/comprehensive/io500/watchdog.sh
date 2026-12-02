#!/bin/bash
# Hang watchdog for a run_all.sh campaign (run it on the first host, next to
# the campaign, detached with nohup).
#   watchdog.sh <results-root> [first-host]
# Every 20 s it looks at the cell the campaign is running and kills it as a
# HANG when:
#   io500   no new [RESULT] line for IO500_STALL_S (600) s, or (clio only)
#           an fsync failure / "failed (rc 12)" in io500.out or the runtime
#           logs: the #1447 full-cache retry loop never ends;
#   linux   the cell runs longer than LINUX_CAP_S (2400);
#   wfc:*   the cell runs longer than WFC_CAP_S (900).
# Killing means: TERM the cell's MPI launcher / git / rm / parsl processes on
# the first host, so the cell script falls through to its own teardown; the
# cell's run.log gets a "HANG <symptom>" line that collect.py reports.
# Exits when the campaign log says "campaign done" after it started.
R="$1"; H0=${2:-$(hostname -s)}
n0=$(grep -c "campaign done" "$R/campaign.log" 2>/dev/null)
STALL=${IO500_STALL_S:-600}; LCAP=${LINUX_CAP_S:-2400}; WCAP=${WFC_CAP_S:-900}
wlog() { echo "[$(date +%F' '%T)] $*" >> "$R/watchdog.log"; }
kill_cell() {  # <cell dir> <symptom>
  echo "[$(date +%F' '%T)] HANG $2" >> "$1/run.log"; wlog "HANG $1: $2"
  pkill -TERM -u "$USER" -x prterun; pkill -TERM -u "$USER" -x mpiexec
  pkill -TERM -u "$USER" -x git; pkill -TERM -u "$USER" -f "wfc_run.py"
  pkill -TERM -u "$USER" -x io500
  sleep 30
  pkill -KILL -u "$USER" -x io500; pkill -KILL -u "$USER" -x prterun
}
wlog "watchdog start (stall ${STALL}s, linux cap ${LCAP}s, wfc cap ${WCAP}s)"
cur=""; last_n=-1; last_t=$(date +%s)
while [ "$(grep -c "campaign done" "$R/campaign.log")" -le "$n0" ]; do
  line=$(grep " start " "$R/campaign.log" | tail -1)
  case=$(awk '{print $4}' <<< "$line"); tag=$(awk '{print $5}' <<< "$line")
  nn=$(awk '{print $7}' <<< "$line")
  sys=${case%%:*}; cfg=${case##*:}; dir="$R/${sys}_${cfg}_${nn}n/$tag"
  t0=$(date -d "$(cut -c2-20 <<< "$line")" +%s)
  if [ "$dir" != "$cur" ]; then cur=$dir; last_n=-1; last_t=$(date +%s); hung=0; fi
  now=$(date +%s)
  if [ "$hung" = 0 ] && ! grep -q "end $case $tag" <<< "$(tail -1 "$R/campaign.log")"; then
    case "$tag" in
      io500)
        n=$(grep -c '^\[RESULT' "$dir/io500.out" 2>/dev/null)
        [ "$n" != "$last_n" ] && { last_n=$n; last_t=$now; }
        if grep -q "io500 start" "$dir/run.log" 2>/dev/null && ! grep -q "io500 rc=" "$dir/run.log"; then
          if [ "$sys" = clio ] && { grep -q "fsync.*failed" "$dir/io500.out" 2>/dev/null ||
               grep -aq "failed (rc 12)" "$dir"/deploy/logs/*.runtime.log 2>/dev/null; }; then
            kill_cell "$dir" "fsync failed / rc 12 (#1447 full-cache retry) after $n phases"; hung=1
          elif (( now - last_t > STALL )); then
            kill_cell "$dir" "no IO500 progress for ${STALL}s after $n phases"; hung=1
          fi
        fi ;;
      linux) (( now - t0 > LCAP )) && { kill_cell "$dir" "Linux clone cell over ${LCAP}s"; hung=1; } ;;
      wfc_*) (( now - t0 > WCAP )) && { kill_cell "$dir" "workflow cell over ${WCAP}s"; hung=1; } ;;
    esac
  fi
  sleep 20
done
wlog "watchdog exit"
