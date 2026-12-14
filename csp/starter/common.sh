# Shared helpers for the starter scripts. Sourced, not run directly.

# repo root = the folder above starter/, wherever the calling script lives
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1
mkdir -p logs results

# 1. Python environment: use the active one if it already has torch + clip,
#    otherwise activate the "csp" env made by 01_setup_env.sh.
if ! python -c "import torch, clip" >/dev/null 2>&1; then
    ENV_DIR="$HOME/miniforge3/envs/csp"
    if [ -d "$ENV_DIR/conda-meta" ] && [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
        . "$HOME/miniforge3/etc/profile.d/conda.sh"
        conda activate csp
    elif [ -f "$ENV_DIR/bin/activate" ]; then
        . "$ENV_DIR/bin/activate"     # the virtualenv kind (see 01_setup_env.sh)
    else
        echo "Could not find the 'csp' environment. Run: bash starter/01_setup_env.sh"; exit 1
    fi
fi

# 2. GPU: Slurm sets CUDA_VISIBLE_DEVICES for the GPU it gave the job. Outside Slurm,
#    on a shared machine, take the GPU with the most free memory.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
        | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
    export CUDA_VISIBLE_DEVICES
fi
if [ -n "${CSP_DEVICE:-}" ]; then
    echo "Device: $CSP_DEVICE"
else
    echo "GPU: ${CUDA_VISIBLE_DEVICES:-none (running on CPU)}"
fi

# 3. Run a command, keep its full output in logs/, and add one line to
#    logs/RUNLOG.md with the date, the exact command and the headline numbers.
run_and_log() {
    name="$1"; shift
    stamp=$(date +%Y-%m-%d_%H-%M)
    logfile="logs/${stamp}_${name}.log"
    echo ">>> $*" | tee "$logfile"
    "$@" 2>&1 | tee -a "$logfile"
    status=${PIPESTATUS[0]}
    # last "AUC" line printed is the test set
    numbers=$(grep "AUC" "$logfile" | tail -1 | tr '|' '\n' \
        | grep -E "^ *(best_seen|best_unseen|best_hm|AUC|attr_acc|obj_acc) " | tr -s ' ' | paste -sd ',' -)
    if [ "$status" -ne 0 ]; then numbers="FAILED (exit $status)"; elif [ -z "$numbers" ]; then numbers="ok"; fi
    [ -f logs/RUNLOG.md ] || printf "# Run log\n\n| when | run | test numbers (fractions: 0.11 = 11%%) | full log |\n|---|---|---|---|\n" > logs/RUNLOG.md
    printf '| %s | `%s` | %s | %s |\n' "$stamp" "$*" "$numbers" "$logfile" >> logs/RUNLOG.md
    echo "Logged to $logfile and logs/RUNLOG.md"
    return $status
}
