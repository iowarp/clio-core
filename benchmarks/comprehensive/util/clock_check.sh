#!/bin/bash
# Print each host's clock offset (ms) relative to this machine. IOR and
# mdtest time phases across ranks with each node's wall clock, so a skewed
# node inflates every phase it takes part in: exclude hosts beyond ~50 ms.
#   clock_check.sh <host1> [host2 ...]
for h in "$@"; do
  t0=$(date +%s%N); r=$(ssh -n -o BatchMode=yes "$h" 'date +%s%N'); t1=$(date +%s%N)
  echo "$h $(( (r - (t0 + t1) / 2) / 1000000 ))"
done
