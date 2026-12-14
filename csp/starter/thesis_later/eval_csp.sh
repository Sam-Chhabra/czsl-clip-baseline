#!/usr/bin/env bash
# (For later, not part of the internship.) Evaluate trained CSP soft prompts.
#
#   bash starter/thesis_later/eval_csp.sh ut-zappos closed          # seed 0, final epoch
#   bash starter/thesis_later/eval_csp.sh ut-zappos open 0 20       # seed, epoch
#
# Open world uses the paper's fixed thresholds (README of the CSP repo).

DATASET=${1:?usage: eval_csp.sh <dataset> <closed|open> [seed] [epoch]}
SETTING=${2:?usage: eval_csp.sh <dataset> <closed|open> [seed] [epoch]}
SEED=${3:-0}
EPOCH=${4:-${EPOCHS:-20}}
MODEL=${MODEL:-ViT-L/14}

source "$(dirname "$0")/../common.sh"

EMB="data/model/${DATASET}/csp_seed${SEED}/soft_embeddings_epoch_${EPOCH}.pt"
[ -f "$EMB" ] || { echo "Missing $EMB. Train first: bash starter/thesis_later/run_csp.sh $DATASET $SEED"; exit 1; }

if [ "$SETTING" = "open" ]; then
    case "$DATASET" in
        mit-states) TH=0.4069159426 ;;
        ut-zappos)  TH=0.5299109123 ;;
        cgqa)       TH=0.49937106273612186 ;;
    esac
    [ -f "data/feasibility_${DATASET}.pt" ] || {
        echo "Missing data/feasibility_${DATASET}.pt. Run: bash starter/make_feasibility.sh ${DATASET}"; exit 1; }
    EXTRA="--open_world --threshold $TH"; BATCH=64
else
    EXTRA=""; BATCH=16
fi

# --clip_model must match the model used in training (the repo's default is ViT-B/32)
run_and_log "eval_csp_${DATASET}_${SETTING}_seed${SEED}_ep${EPOCH}" \
    python -u evaluate.py \
        --dataset "$DATASET" \
        --clip_model "$MODEL" \
        --experiment_name csp \
        --soft_embeddings "$EMB" \
        --context_length 16 \
        --text_encoder_batch_size 36 \
        --eval_batch_size "$BATCH" \
        $EXTRA
