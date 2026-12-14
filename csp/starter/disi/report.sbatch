#!/bin/bash
# Slurm job: results table and report, after all runs have ended (successfully or not).
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
echo "report job ${SLURM_JOB_ID:-} on $(hostname), $(date)"
bash starter/03_report.sh
echo "REPORT READY"
