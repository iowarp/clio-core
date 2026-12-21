#!/bin/bash
# Score the model-free controllers on a complete Aurora grid (no Ollama needed):
#   bash aurora/offline_nomodel.sh a16gp 16     (setup tag, DRAM GB)
# Grid = concatenation of results/grid/parts_<tag>/*.jsonl; output results/offline/<tag>_wf_nomodel.jsonl
set -euo pipefail
TAG=$1; DRAM=$2
source $HOME/clio-core-ssc/context-transfer-engine/benchmark/ssc/aurora/env.sh
P=$RES/grid/parts_$TAG; G=$RES/grid/grid_$TAG.jsonl; O=$RES/offline; mkdir -p $O
n=$(ls $P/*.jsonl | wc -l); [ "$n" -eq 264 ] || { echo "grid $TAG incomplete: $n/264"; exit 1; }
cat $P/*.jsonl > $G
cd $HERE
SSC_SCALE=large SSC_DRAM_GB=$DRAM SSC_DISK_GB=48 $PY ablate_ssc.py $O/${TAG}_wf_nomodel.jsonl \
  --seeds 101-110 --grid $G --app wf --experience wf --variants const,rules,rulesh,guards
$PY ablate_ssc.py --summary $O/${TAG}_wf_nomodel.jsonl
