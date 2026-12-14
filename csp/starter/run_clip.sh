#!/usr/bin/env bash
# Zero-shot CLIP baseline (no training). This is the internship baseline.
#
#   bash starter/run_clip.sh ut-zappos closed
#   bash starter/run_clip.sh mit-states open
#   bash starter/run_clip.sh ut-zappos closed ViT-B/32     # smaller backbone
#
# Paper numbers to match are for ViT-L/14 (the default here).
# Open world needs data/feasibility_<dataset>.pt first: bash starter/make_feasibility.sh <dataset>

DATASET=${1:?usage: run_clip.sh <ut-zappos|mit-states|cgqa> <closed|open> [clip model]}
SETTING=${2:?usage: run_clip.sh <dataset> <closed|open> [clip model]}
MODEL=${3:-ViT-L/14}

source "$(dirname "$0")/common.sh"

# Official CLIP weights live in ~/.cache/clip; if only the Hugging Face copy could be
# downloaded (starter/fetch_clip.py), use that file. Same weights, same result file name.
TAG=${MODEL//\//-}
if [ ! -f "$MODEL" ] && [ ! -f "$HOME/.cache/clip/$TAG.pt" ] && [ -f "$HOME/.cache/clip_fallback/$TAG.pt" ]; then
    echo "Using the Hugging Face copy of the $MODEL weights"
    MODEL="$HOME/.cache/clip_fallback/$TAG.pt"
fi

# Prompt length: "a photo of <attribute> <object>". The CSP README uses 16 tokens; if a
# dataset has longer names, 16 would crash, so use the shortest length that fits. With
# CLIP's causal text encoder the features are identical for any length that fits.
CTX=$(python - "$DATASET" <<'EOF'
import os, sys
from clip.simple_tokenizer import SimpleTokenizer
root = os.path.join("data", sys.argv[1], "compositional-split-natural")
attrs, objs = set(), set()
for split in ("train", "val", "test"):
    for line in open(os.path.join(root, f"{split}_pairs.txt")):
        parts = line.split()
        if len(parts) == 2:
            attrs.add(parts[0]); objs.add(parts[1])
tok = SimpleTokenizer()
n = lambda w: len(tok.encode(w.replace(".", " ").lower()))
need = 2 + len(tok.encode("a photo of")) + max(map(n, attrs)) + max(map(n, objs))
print(16 if need <= 16 else 32 if need <= 32 else 77)
EOF
)
CTX=${CTX:-16}

# open world: the evaluation scores every image against every attribute-object pair
# (28k on MIT-States, 278k on C-GQA), so a smaller batch keeps memory in check
# THRESHOLD=<value> (open world only): use that feasibility threshold instead of searching
# 50 values on the validation split; the result file gets a _th<value> suffix
TH_TAG=""
if [ "$SETTING" = "open" ]; then
    EXTRA="--open_world"; BATCH=64
    if [ -n "${THRESHOLD:-}" ]; then
        EXTRA="--open_world --threshold $THRESHOLD"; TH_TAG="_th$(printf '%.4f' "$THRESHOLD")"
    fi
    [ -f "data/feasibility_${DATASET}.pt" ] || {
        echo "Missing data/feasibility_${DATASET}.pt. Run: bash starter/make_feasibility.sh ${DATASET}"; exit 1; }
else
    EXTRA=""; BATCH=16
fi

run_and_log "clip_${DATASET}_${SETTING}${TH_TAG}_${TAG}" \
    python -u evaluate.py \
        --dataset "$DATASET" \
        --clip_model "$MODEL" \
        --experiment_name clip \
        --context_length "$CTX" \
        --text_encoder_batch_size 36 \
        --eval_batch_size "$BATCH" \
        $EXTRA
