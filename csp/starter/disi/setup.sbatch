#!/bin/bash
# Slurm job: Python environment, CLIP weights, datasets, GloVe, feasibility scores.
# Submitted by starter/disi/submit_all.sh (which sets partition, time and memory).
# A dataset that fails to download is reported and skipped; the job fails only if the
# environment can't be built, so the other datasets still run.

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
echo "setup job ${SLURM_JOB_ID:-} on $(hostname), started $(date)"
bash starter/00_check_machine.sh

bash starter/01_setup_env.sh || { echo "!!! environment setup failed"; exit 1; }

for ds in ut-zappos mit-states cgqa; do
    bash starter/02_download.sh "$ds" || echo "!!! $ds: download problem (see above)"
done

for ds in ut-zappos mit-states cgqa; do
    if [ -f "data/$ds/metadata_compositional-split-natural.t7" ] && [ ! -f "data/feasibility_$ds.pt" ]; then
        bash starter/make_feasibility.sh "$ds" || echo "!!! $ds: feasibility failed (open world for it will fail)"
    fi
done

echo "setup finished $(date)"
ls -la data/ 2>/dev/null
