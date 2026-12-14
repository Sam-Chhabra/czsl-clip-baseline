#!/bin/bash
# One command for the whole internship: the DISI cluster if it accepts the jobs, otherwise this Mac.
#
#   bash run.sh
#
# Needs GlobalProtect connected for the cluster part (you type your UniTN password once).
HERE="$(cd "$(dirname "$0")" && pwd)"

bash "$HERE/run_on_cluster.sh"
if grep -qE "^Submitted\.|already queued or running" "$HERE/logs/submit.txt" 2>/dev/null; then
    exit 0   # the cluster has the jobs
fi

echo
echo "============================================================================"
echo " The cluster didn't take the jobs (see the messages above)."
echo " Meanwhile the baseline runs on this Mac: about 3 hours, lid open, charger in."
echo "============================================================================"
exec bash "$HERE/run_on_mac.sh"
