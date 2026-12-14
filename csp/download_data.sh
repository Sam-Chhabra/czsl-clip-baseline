# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# [patch] Same downloads as the original, but:
#   - you can fetch one dataset at a time:  sh download_data.sh ut-zappos
#     (no argument = all three, like the original)
#   - no dependency on the Perl `rename` tool, which many clusters lack
#   - `mkdir -p`, and every step stops loudly if a download fails
#   - each archive is deleted once extracted
#
# Run it from the repo root.

set -e
CURRENT_DIR=$(pwd)
# fetch <url> <file>: resumable download with retries (wget, then curl), and as a last resort
# starter/fetch_url.py, for servers that don't send their intermediate TLS certificate
# (vision.cs.utexas.edu from the DISI nodes); it still verifies the chain to a trusted root.
fetch() {
    if command -v wget >/dev/null 2>&1 && wget -c --tries=5 --timeout=60 --waitretry=15 "$1" -O "$2"; then
        return 0
    fi
    if command -v curl >/dev/null 2>&1 && curl -fL -C - --retry 5 --retry-delay 15 "$1" -o "$2"; then
        return 0
    fi
    echo ">>> wget/curl failed; retrying with starter/fetch_url.py"
    python "$CURRENT_DIR/starter/fetch_url.py" "$1" "$2"
}
DATASETS=${*:-"ut-zappos mit-states cgqa"}

mkdir -p data
cd data

# train/val/test splits for MIT-States and UT-Zappos (Purushwalkam et al.)
get_splits() {
    fetch https://senthilpurushwalkam.com/publications/compositional/compositional_split_natural.tar.gz \
        compositional_split_natural.tar.gz
    tar -zxf compositional_split_natural.tar.gz
    rm -f compositional_split_natural.tar.gz
}

for ds in $DATASETS; do
    case "$ds" in
    ut-zappos)
        echo ">>> UT-Zappos"
        fetch http://vision.cs.utexas.edu/projects/finegrained/utzap50k/ut-zap50k-images.zip utzap.zip
        unzip -q -o utzap.zip -d ut-zap50k/
        rm -rf ut-zap50k/_images
        mv ut-zap50k/ut-zap50k-images ut-zap50k/_images/
        rm -f utzap.zip
        get_splits
        cd "$CURRENT_DIR"
        python datasets/reorganize_utzap.py
        rm -rf data/ut-zappos
        mv data/ut-zap50k data/ut-zappos
        rm -rf data/ut-zappos/_images   # originals, now copied into images/<attr>_<obj>/
        cd data
        ;;
    mit-states)
        echo ">>> MIT-States"
        fetch http://wednesday.csail.mit.edu/joseph_result/state_and_transformation/release_dataset.zip mitstates.zip
        unzip -q -o mitstates.zip 'release_dataset/images/*' -d mit-states/
        rm -rf mit-states/images
        mv mit-states/release_dataset/images mit-states/images/
        rm -r mit-states/release_dataset
        rm -f mitstates.zip
        # folder names like "ancient building" -> "ancient_building"
        for d in mit-states/images/*\ *; do
            if [ -e "$d" ]; then mv "$d" "$(echo "$d" | tr ' ' '_')"; fi
        done
        get_splits
        ;;
    cgqa)
        echo ">>> C-GQA"
        fetch https://huggingface.co/datasets/nihalnayak/cgqa/resolve/main/cgqa.zip cgqa.zip
        unzip -q -o cgqa.zip
        rm -f cgqa.zip
        ;;
    *)
        echo "unknown dataset: $ds (use ut-zappos, mit-states or cgqa)"; exit 1 ;;
    esac
done

cd "$CURRENT_DIR"
echo "done: $DATASETS"
