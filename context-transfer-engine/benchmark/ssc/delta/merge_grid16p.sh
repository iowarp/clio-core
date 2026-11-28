#!/bin/bash
# Assemble a large-scale array grid from its parts once all 24 compositions are measured.
#   merge_grid16p.sh [node]      node: 16gp (default) or L4gp; parts in grid/parts<node>/
source /u/rpawar/clio-core-ssc/context-transfer-engine/benchmark/ssc/delta/env.sh >/dev/null 2>&1
N=${1:-16gp}; G=$RES/grid; P=$G/parts$N
n=$(ls $P/*.jsonl 2>/dev/null | wc -l); echo "$N: $n/24 compositions"
[ -f $G/grid_${N}_wf.done ] && { echo "already merged"; exit 0; }
[ "$n" = 24 ] || exit 1
cat $P/*.jsonl > $G/grid_$N.jsonl; cp $G/grid_$N.jsonl $G/grid_${N}_wf.jsonl; touch $G/grid_${N}_wf.done
echo "merged: $(grep -c . $G/grid_$N.jsonl) rows"
