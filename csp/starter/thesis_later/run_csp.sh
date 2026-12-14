#!/usr/bin/env bash
# (For later, not part of the internship.) Train CSP soft prompts with the paper's
# hyperparameters (CSP paper, Table 11). CLIP stays frozen; only one vector per
# attribute and per object is learned.
#
#   bash starter/thesis_later/run_csp.sh ut-zappos          # seed 0
#   bash starter/thesis_later/run_csp.sh ut-zappos 1        # another seed
#
# Effective batch = 64 x 2 accumulation steps = 128, as in the paper.
# If the GPU runs out of memory: BATCH=32 ACCUM=4 bash starter/thesis_later/run_csp.sh ut-zappos

DATASET=${1:?usage: run_csp.sh <ut-zappos|mit-states|cgqa> [seed]}
SEED=${2:-0}
MODEL=${MODEL:-ViT-L/14}
BATCH=${BATCH:-64}
ACCUM=${ACCUM:-2}

case "$DATASET" in
    mit-states) LR=5e-05; DROPOUT=0.3; WD=1e-05 ;;
    ut-zappos)  LR=5e-04; DROPOUT=0.2; WD=1e-05 ;;
    cgqa)       LR=5e-05; DROPOUT=0.3; WD=5e-05 ;;
    *) echo "unknown dataset $DATASET"; exit 1 ;;
esac

source "$(dirname "$0")/../common.sh"

SAVE="data/model/${DATASET}/csp_seed${SEED}"
if [ -e "$SAVE" ]; then
    # train.py silently exits if the folder exists; say so instead
    echo "$SAVE already exists. Delete it or use another seed."; exit 1
fi

run_and_log "train_csp_${DATASET}_seed${SEED}" \
    python -u train.py \
        --dataset "$DATASET" \
        --clip_model "$MODEL" \
        --experiment_name csp \
        --seed "$SEED" \
        --epochs ${EPOCHS:-20} \
        --lr $LR \
        --attr_dropout $DROPOUT \
        --weight_decay $WD \
        --train_batch_size "$BATCH" \
        --gradient_accumulation_steps "$ACCUM" \
        --context_length 8 \
        --save_path "$SAVE" \
        --save_every_n 1

echo "Soft prompts saved in $SAVE. Evaluate with: bash starter/thesis_later/eval_csp.sh $DATASET closed $SEED"
