#!/bin/bash
# Runs the whole internship on the DISI cluster (baldo.disi.unitn.it) from this Mac.
#
#   bash run_on_cluster.sh           upload the code, submit the jobs, watch
#   bash run_on_cluster.sh --watch   only reconnect and keep copying results back
#   bash run_on_cluster.sh --threshold-check
#        one extra job: C-GQA open world at the threshold listed in the CSP README (0.4994)
#
# Needs the GlobalProtect VPN connected. You type your UniTN password once; the connection
# is then reused (SSH ControlMaster) for up to 24 hours, so the watch loop needs no password.
# The jobs run on the cluster whether or not this window stays open.

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
HOST=baldo.disi.unitn.it
REMOTE=tirocinio-czsl
mkdir -p "$HERE/logs" "$HERE/cluster"

USERFILE="$HERE/logs/unitn_username.txt"
if [ -s "$USERFILE" ]; then
    U=$(cat "$USERFILE")
else
    read -r -p "UniTN username (the part before @unitn.it, e.g. name.surname): " U
    U=${U%%@*}
    echo "$U" > "$USERFILE"
fi

mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/czsl-%C" -o ControlPersist=24h
      -o ServerAliveInterval=60 -o ServerAliveCountMax=5 -o StrictHostKeyChecking=accept-new
      -o PreferredAuthentications=keyboard-interactive,password)
rssh()       { ssh "${OPTS[@]}" "$U@$HOST" "$@"; }
rssh_batch() { ssh "${OPTS[@]}" -o BatchMode=yes -o ConnectTimeout=30 "$U@$HOST" "$@"; }

echo "Connecting to $HOST as $U. Type your UniTN password when asked (nothing shows while you type)."
if ! rssh true; then
    echo
    echo "Could not log in. Check that GlobalProtect is connected and the username is right."
    echo "(To change the username: rm \"$USERFILE\" and run this again.)"
    exit 1
fi
echo "Connected."

if [ "${1:-}" != "--watch" ]; then
    echo "Uploading the code to ~/$REMOTE on the cluster..."
    COPYFILE_DISABLE=1 tar -czf - -C "$HERE" --exclude='.DS_Store' --exclude='__pycache__' \
        --exclude='csp/data/*' --exclude='csp/results/*' --exclude='csp/logs/*' csp \
        | rssh "mkdir -p $REMOTE && tar -xzf - -C $REMOTE" || { echo "Upload failed."; exit 1; }
    echo "Submitting the jobs..."
    MODE=""; [ "${1:-}" = "--threshold-check" ] && MODE="--threshold-check"
    rssh "bash -lc 'cd $REMOTE/csp && bash starter/disi/submit_all.sh $MODE'" 2>&1 | tee "$HERE/logs/submit.txt"
    if ! grep -qE "^Submitted\.|already queued or running" "$HERE/logs/submit.txt"; then
        echo
        echo "The jobs were NOT submitted (see the messages above)."
        exit 1
    fi
fi

caffeinate -i -w $$ >/dev/null 2>&1 &   # keep the Mac from sleeping while this window watches
echo
echo "Watching the jobs (every 5 minutes). Results are copied to $HERE/cluster"
echo "Leave this window open, Mac plugged in. Ctrl-C stops watching; the jobs keep running."
fails=0
while true; do
    if rssh_batch "bash -lc 'cd $REMOTE/csp && bash starter/disi/status.sh'" > "$HERE/logs/status.tmp" 2>&1; then
        mv "$HERE/logs/status.tmp" "$HERE/logs/status.txt"
        fails=0
        rssh_batch "cd $REMOTE/csp && tar -czf - results logs 2>/dev/null" | tar -xzf - -C "$HERE/cluster" 2>/dev/null
        state=$(grep -aE '^(ALL DONE|ACTIVE [0-9]+)$' "$HERE/logs/status.txt" | tail -n 1)
        echo "$(date '+%H:%M')  ${state:-?}  ($(ls "$HERE"/cluster/results/clip_*.json 2>/dev/null | wc -l | tr -d ' ') result files)"
        if [ "$state" = "ALL DONE" ]; then
            echo
            echo "All jobs have ended. Results: $HERE/cluster/results (report.md, summary.md)"
            break
        fi
    else
        fails=$((fails + 1))
        echo "$(date '+%H:%M')  connection problem ($fails/6)"
        if [ $fails -ge 6 ]; then
            echo "Lost the connection (VPN off or Mac slept?). The jobs keep running on the cluster."
            echo "Reconnect the VPN, then run:  bash \"$HERE/run_on_cluster.sh\" --watch"
            exit 1
        fi
    fi
    sleep 300
done
