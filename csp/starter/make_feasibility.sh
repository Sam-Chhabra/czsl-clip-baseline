#!/usr/bin/env bash
# Open-world prerequisite: GloVe-based feasibility scores for every attribute-object pair
# (Mancini et al., CVPR 2021). Writes data/feasibility_<dataset>.pt, read by evaluate.py --open_world.
#
#   bash starter/make_feasibility.sh ut-zappos
#
# Uses the vectorised implementation (same numbers as the original loops, which take hours
# on C-GQA). On UT-Zappos and MIT-States it also runs the original and checks they match.

DATASET=${1:?usage: make_feasibility.sh <ut-zappos|mit-states|cgqa>}
source "$(dirname "$0")/common.sh"

if [ ! -f data/glove.6B.300d.txt ]; then
    echo "GloVe vectors missing. Run: bash starter/02_download.sh $DATASET"; exit 1
fi

CHECK=""
[ "$DATASET" != "cgqa" ] && CHECK="--check"
run_and_log "feasibility_${DATASET}" python -u datasets/feasibility.py --dataset "$DATASET" $CHECK
