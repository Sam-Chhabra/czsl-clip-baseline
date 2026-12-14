#!/usr/bin/env bash
# The whole internship in one command: zero-shot CLIP ViT-L/14 on every dataset,
# closed and open world, then the results table and the report.
# Finished runs are skipped, so you can rerun it after a crash.
#
#   bash starter/run_all.sh                          # everything
#   bash starter/run_all.sh ut-zappos                # one dataset
#   SETTINGS=closed bash starter/run_all.sh cgqa     # only closed world
#
# Extra (on by default, cheap): also runs the smaller ViT-B/32 in closed world,
# for a "bigger vs smaller model" comparison. Turn off with SMALL_MODEL="".
#
# Must run on a machine WITH a GPU (on the DISI cluster: inside a Slurm job;
# on an Apple-silicon Mac: CSP_DEVICE=mps, see run_on_mac.sh).

DATASETS=${*:-"ut-zappos mit-states cgqa"}
SETTINGS=${SETTINGS:-"closed open"}
MODEL=${MODEL:-ViT-L/14}
SMALL_MODEL=${SMALL_MODEL-ViT-B/32}

source "$(dirname "$0")/common.sh"

# --- safety: refuse to run on CPU by mistake (it would take days) ---
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
        echo "!!! This machine has a GPU but PyTorch can't use it."
        echo "    Usually the NVIDIA driver is older than the PyTorch build. Fix:"
        echo "    conda activate csp && pip install --force-reinstall torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118"
        exit 1
    fi
elif [ "${CSP_DEVICE:-}" = "mps" ]; then
    if ! python -c "import torch, sys; sys.exit(0 if torch.backends.mps.is_available() else 1)"; then
        echo "!!! CSP_DEVICE=mps but PyTorch can't use the Apple GPU (needs macOS 12.3+ on Apple silicon)."
        exit 1
    fi
elif [ -z "${ALLOW_CPU:-}" ]; then
    echo "!!! No GPU here. You are probably on the login node."
    echo "    On the DISI cluster: bash starter/disi/submit_all.sh   (sends it to a GPU node)"
    exit 1
fi

# --- record the machine, for the report ---
envfile="results/environment_$(echo "$DATASETS" | tr ' ' '+')_${SLURM_JOB_ID:-local}.txt"
{
    echo "date: $(date '+%Y-%m-%d %H:%M')"
    echo "host: $(hostname)"
    if [ -n "${SLURM_JOB_ID:-}" ]; then echo "platform: DISI cluster (Slurm job $SLURM_JOB_ID)"
    elif [ "$(uname -s)" = "Darwin" ]; then
        echo "platform: $(system_profiler SPHardwareDataType 2>/dev/null | awk -F': ' '/Model Name/ {print $2; exit}')"
    else echo "platform: $(hostname)"; fi
    if [ "${CSP_DEVICE:-}" = "mps" ]; then
        echo "gpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null) GPU through MPS, $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB unified memory"
    else
        echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
    fi
    python -c "import torch, sys; print('python:', sys.version.split()[0]); print('torch:', torch.__version__)"
} > "$envfile"

tag_of() {  # same name evaluate.py uses for the result file
    if [ -f "$1" ]; then b=$(basename "$1"); echo "${b%.*}"; else echo "${1//\//-}"; fi
}

failed=""
run_one() {  # run_one <dataset> <closed|open> <model>
    local ds=$1 setting=$2 model=$3
    local th=""
    [ "$setting" = "open" ] && [ -n "${THRESHOLD:-}" ] && th="_th$(printf '%.4f' "$THRESHOLD")"
    local out="results/clip_$(tag_of "$model")_${ds}_${setting}${th}.json"
    if [ -f "$out" ]; then
        echo ">>> already done: $ds $setting $model"; return
    fi
    echo; echo "================ $ds | $setting world | $model | $(date '+%H:%M') ================"
    bash starter/run_clip.sh "$ds" "$setting" "$model" || failed="$failed $ds/$setting/$model"
}

for ds in $DATASETS; do
    if [ ! -f "data/$ds/metadata_compositional-split-natural.t7" ]; then
        echo ">>> $ds is not downloaded yet; trying now"
        bash starter/02_download.sh "$ds"
    fi
    if [ ! -f "data/$ds/metadata_compositional-split-natural.t7" ]; then
        echo "!!! $ds is not downloaded (see above). Fix: bash starter/02_download.sh $ds"
        failed="$failed $ds/missing-data"; continue
    fi
    for setting in $SETTINGS; do
        if [ "$setting" = "open" ] && [ ! -f "data/feasibility_${ds}.pt" ]; then
            echo; echo "================ $ds | feasibility scores (for open world) ================"
            bash starter/make_feasibility.sh "$ds" || { failed="$failed $ds/feasibility"; continue; }
        fi
        run_one "$ds" "$setting" "$MODEL"
    done
    if [ -n "$SMALL_MODEL" ] && [[ " $SETTINGS " == *" closed "* ]]; then
        run_one "$ds" closed "$SMALL_MODEL"
    fi
done

echo; echo "================ results ================"
python starter/summarize.py
python starter/make_report.py

if [ -n "$failed" ]; then
    echo; echo "!!! These failed:$failed"
    echo "    Each has a full log in logs/."
    exit 1
fi
echo; echo "All done. Report: results/report.md"
