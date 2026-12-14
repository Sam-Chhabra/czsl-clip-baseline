#!/usr/bin/env bash
# Download the datasets and the GloVe vectors (used by the open-world feasibility scores).
# Runs on a machine with internet (on the DISI cluster: the setup job).
#
#   bash starter/02_download.sh                 # all three datasets + GloVe
#   bash starter/02_download.sh ut-zappos       # just one
#
# Needs about 20 GB. Already downloaded datasets are skipped.

DATASETS=${*:-"ut-zappos mit-states cgqa"}
source "$(dirname "$0")/common.sh"   # activates the csp environment

failed=""
for ds in $DATASETS; do
    if [ -f "data/$ds/metadata_compositional-split-natural.t7" ]; then
        echo ">>> $ds already downloaded, skipping"
    else
        sh download_data.sh "$ds" || { echo "!!! Download of $ds failed"; failed="$failed $ds"; }
    fi
done

# GloVe word vectors (Stanford; Hugging Face copy as fallback)
if [ ! -f data/glove.6B.300d.txt ]; then
    echo ">>> GloVe (about 820 MB)"
    for url in https://nlp.stanford.edu/data/glove.6B.zip \
               https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip; do
        rm -f data/glove.6B.zip
        if wget -q --tries=3 --timeout=60 "$url" -O data/glove.6B.zip 2>/dev/null \
           || curl -fsSL --retry 3 "$url" -o data/glove.6B.zip; then
            unzip -o data/glove.6B.zip glove.6B.300d.txt -d data/ && break
        fi
        echo "!!! GloVe download from $url failed"
    done
    rm -f data/glove.6B.zip
    [ -f data/glove.6B.300d.txt ] || failed="$failed glove"
fi

echo
echo ">>> Data status:"
for ds in ut-zappos mit-states cgqa; do
    if [ -f "data/$ds/metadata_compositional-split-natural.t7" ]; then
        echo "    $ds: ok ($(ls "data/$ds/images" 2>/dev/null | wc -l | tr -d ' ') entries in images/)"
    else
        echo "    $ds: missing"
    fi
done
[ -f data/glove.6B.300d.txt ] && echo "    GloVe: ok" || echo "    GloVe: missing"
du -sh data 2>/dev/null

if [ -n "$failed" ]; then
    echo "!!! Failed:$failed"
    exit 1
fi
