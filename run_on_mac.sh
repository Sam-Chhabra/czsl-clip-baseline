#!/bin/bash
# Fallback when the DISI cluster refuses jobs: the internship baseline on this Mac's own GPU
# (Apple silicon, through PyTorch's MPS backend).
#
#   bash run_on_mac.sh
#
# Zero-shot CLIP ViT-L/14 (plus ViT-B/32, closed world) on UT-Zappos, MIT-States and C-GQA in the
# closed world, then UT-Zappos and MIT-States in the open world. C-GQA open world scores every
# image against 278k pairs and needs far more memory than a laptop has: that one stays for the cluster.
# About 3 hours after ~5 GB of downloads; needs ~15 GB free. Keep the lid open and the charger in.
# Safe to rerun: finished parts are skipped. Everything is logged to csp/logs/mac_run.log.

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/csp" || exit 1
mkdir -p logs results
exec > >(tee -a "$HERE/csp/logs/mac_run.log") 2>&1

step() {
    echo; echo "=== $(date '+%H:%M') $*"
    echo "$(date '+%Y-%m-%d %H:%M') $*" > logs/mac_status.txt
}

if [ -z "${MAC_TEST:-}" ] && { [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; }; then
    echo "This script is for Apple-silicon Macs. For the cluster: bash run_on_cluster.sh"; exit 1
fi
FREE_GB=$(df -g "$HERE" 2>/dev/null | awk 'NR==2 {print $4}')
if [ "${FREE_GB:-100}" -lt 15 ]; then
    echo "Only ${FREE_GB} GB free on this disk and this needs about 15 GB. Free some space and rerun."; exit 1
fi

caffeinate -ims -w $$ &   # the Mac stays awake while this runs (lid open, charger in)

step "1/4 Python environment (the first time takes about 5 minutes)"
bash starter/01_setup_env.sh || { step "FAILED at the environment setup, see csp/logs/mac_run.log"; exit 1; }

step "2/4 Datasets and GloVe (about 5 GB)"
bash starter/02_download.sh ut-zappos mit-states cgqa || echo "!!! Some downloads failed; running what is there."

export CSP_DEVICE=${CSP_DEVICE:-mps} PYTORCH_ENABLE_MPS_FALLBACK=1
step "3/4 Closed world: UT-Zappos, MIT-States, C-GQA"
SETTINGS=closed bash starter/run_all.sh ut-zappos mit-states cgqa
step "4/4 Open world: UT-Zappos, MIT-States"
SETTINGS=open bash starter/run_all.sh ut-zappos mit-states

step "DONE. Table: csp/results/summary.md   Report: csp/results/report.md"
