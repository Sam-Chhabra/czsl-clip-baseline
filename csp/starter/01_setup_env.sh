#!/usr/bin/env bash
# One-time setup: Python 3.10 environment "csp" with PyTorch, CLIP and the repo's
# dependencies, plus the CLIP weights downloaded in advance (GPU nodes may be offline).
#
#   bash starter/01_setup_env.sh
#
# Replaces the repo's 2022 instructions (Python 3.7 + CUDA 11.3), which no longer
# install cleanly. Uses Python 3.10 + PyTorch 2.5.1. Safe to rerun.

set -e
cd "$(dirname "$0")/.."

if python -c "import torch, torchvision, clip, scipy, ftfy; assert torch.__version__.startswith('2.5.1')" 2>/dev/null; then
    echo ">>> The active Python already has PyTorch 2.5.1 and CLIP: using it"
    python starter/fetch_clip.py
    exit $?
fi

# 1. conda: our own Miniforge in your home (no admin needed). Not the machine's conda: the DISI
#    nodes have an old system conda without its shell setup, and Anaconda's channels ask to accept terms.
OS=$(uname -s)
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    . "$HOME/miniforge3/etc/profile.d/conda.sh"
else
    echo ">>> Installing Miniforge into ~/miniforge3"
    [ "$OS" = "Darwin" ] && PLAT="MacOSX-$(uname -m)" || PLAT="Linux-$(uname -m)"
    URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$PLAT.sh"
    curl -fsSL --retry 3 "$URL" -o /tmp/miniforge_$$.sh || wget -q --tries=3 "$URL" -O /tmp/miniforge_$$.sh
    bash /tmp/miniforge_$$.sh -b -u -p "$HOME/miniforge3"
    rm -f /tmp/miniforge_$$.sh
    . "$HOME/miniforge3/etc/profile.d/conda.sh"
fi

# 2. the environment "csp": a conda env with Python 3.10 or, if the conda-forge channel can't be
#    reached, a virtualenv made from Miniforge's own Python. common.sh activates either kind.
ENV_DIR="$HOME/miniforge3/envs/csp"
if [ ! -x "$ENV_DIR/bin/python" ]; then
    echo ">>> Creating env csp (Python 3.10)"
    if ! conda create -y -n csp python=3.10; then
        echo ">>> conda-forge not reachable: making a virtualenv from Miniforge's Python instead"
        rm -rf "$ENV_DIR"
        "$HOME/miniforge3/bin/python" -m venv "$ENV_DIR"
    fi
fi
if [ -d "$ENV_DIR/conda-meta" ]; then conda activate csp; else . "$ENV_DIR/bin/activate"; fi
echo ">>> Using $(command -v python) ($(python --version 2>&1))"

# 3. PyTorch build that matches the NVIDIA driver (nvidia-smi shows the highest CUDA it supports)
if python -c "import torch, torchvision; assert torch.__version__.startswith('2.5.1')" 2>/dev/null; then
    echo ">>> PyTorch 2.5.1 already installed"
else
    if [ "$OS" = "Darwin" ]; then
        echo ">>> Installing PyTorch 2.5.1 (macOS build, Apple GPU through MPS)"
        ${CSP_PIP:-pip} install "torch==2.5.1" "torchvision==0.20.1"
    else
    CUDA_DRV=$(nvidia-smi 2>/dev/null | grep -o "CUDA Version: [0-9]*\.[0-9]*" | grep -o "[0-9]*\.[0-9]*" || true)
    case "$CUDA_DRV" in
        11.*)                 WHEEL=cu118 ;;
        12.0|12.1|12.2|12.3)  WHEEL=cu121 ;;
        "")                   WHEEL=cu121; echo ">>> No GPU on this machine; assuming CUDA 12 drivers on the GPU nodes (cu121 build)" ;;
        *)                    WHEEL=cu124 ;;
    esac
    echo ">>> Installing PyTorch 2.5.1 ($WHEEL)"
    ${CSP_PIP:-pip} install "torch==2.5.1" "torchvision==0.20.1" --index-url "https://download.pytorch.org/whl/$WHEEL" \
        || ${CSP_PIP:-pip} install "torch==2.5.1" "torchvision==0.20.1"
    fi
fi

# 4. the rest
${CSP_PIP:-pip} install ftfy regex tqdm scipy pandas "numpy<2" safetensors packaging
${CSP_PIP:-pip} install https://github.com/openai/CLIP/archive/refs/heads/main.zip

# 5. download CLIP weights now (official URL, with a Hugging Face copy as fallback)
python starter/fetch_clip.py

# 6. check
python - <<'EOF'
import torch, clip
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
print("GPU visible:", torch.cuda.is_available() or mps, "|",
      torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "Apple GPU (MPS)" if mps else "(no GPU here; the GPU jobs check again)")
EOF
echo ">>> Environment ready"
