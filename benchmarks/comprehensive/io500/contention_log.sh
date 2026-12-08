#!/bin/bash
# Log other users' CPU use on the campaign hosts every 60 s, so each IO500
# phase can be checked for contention afterwards.
#   contention_log.sh <results-root>    (appends to <root>/contention.log)
R=$1
while [ ! -e "$R/.stop_contention" ]; do
  for h in $(cat "$R/hosts.txt"); do
    ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$h" \
      "ps -eo user=,pcpu= | awk -v me=\$USER '\$1!=me && \$1!=\"root\" && \$1!~/^xcatcad/ {c[\$1]+=\$2} END {for (u in c) if (c[u] >= 50) printf \"%s=%d%% \", u, c[u]}'" \
      | sed "s/^./$(date +%F' '%T) $h &/;/^$/d"
    echo
  done | grep . >> "$R/contention.log"
  sleep 60
done
