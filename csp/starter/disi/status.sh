#!/usr/bin/env bash
# Short progress report of the czsl jobs (used by run_on_cluster.sh on the Mac).
# Last line is "ALL DONE" when no czsl job is queued or running, otherwise "ACTIVE <n>".
cd "$(dirname "$0")/../.." || exit 1
ME=${USER:-$(whoami)}

echo "=== $(date '+%Y-%m-%d %H:%M') on $(hostname)"
echo "--- queue"
squeue -u "$ME" -o "%.10i %.18j %.12P %.9T %.10M %.11l %R" 2>/dev/null

if [ -f logs/JOBIDS.txt ]; then
    ids=$(awk '{print $2}' logs/JOBIDS.txt | paste -sd, -)
    echo "--- job states"
    sacct -X -n -j "$ids" -o JobID%10,JobName%18,Partition%12,State%14,Elapsed,ExitCode 2>/dev/null \
        || cat logs/JOBIDS.txt
fi

echo "--- finished result files"
ls results/clip_*.json 2>/dev/null | sed 's#results/##' || echo "(none yet)"

echo "--- last lines of each job log"
for f in logs/slurm_czsl_*.out; do
    [ -f "$f" ] || continue
    echo "## $f"
    tail -c 3000 "$f" | tr '\r' '\n' | grep -av '^\s*$' | tail -n 4
done

active=$(squeue -h -u "$ME" -o "%j" 2>/dev/null | grep '^czsl_' | grep -vc '^czsl_probe')
if [ "$active" -eq 0 ]; then echo "ALL DONE"; else echo "ACTIVE $active"; fi
