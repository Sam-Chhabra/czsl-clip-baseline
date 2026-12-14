#!/bin/bash
# Slurm job: the zero-shot CLIP runs for $DATASETS in $SETTINGS (closed, open or both).
# Submitted by starter/disi/submit_all.sh.
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
echo "run job ${SLURM_JOB_ID:-} ($DATASETS, $SETTINGS) on $(hostname), started $(date)"
nvidia-smi -L 2>/dev/null
[ "${SETTINGS:-both}" = "both" ] && SETTINGS="closed open"
export SETTINGS
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
bash starter/run_all.sh $DATASETS
status=$?
echo "finished $(date) with status $status"
exit $status
