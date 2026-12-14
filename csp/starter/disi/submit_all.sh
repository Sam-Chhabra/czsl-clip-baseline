#!/usr/bin/env bash
# Submit the whole internship to the DISI Slurm cluster as a chain of jobs:
#
#   czsl_setup (no GPU): Python env, CLIP weights, datasets, GloVe, feasibility scores
#      -> czsl_gputest     2-minute check that PyTorch + CLIP run on a GPU
#      -> czsl_ut-zappos   closed + open (+ ViT-B/32 closed)
#      -> czsl_mit-states  closed + open (+ ViT-B/32 closed)
#      -> czsl_cgqa-closed closed (+ ViT-B/32 closed)
#      -> czsl_cgqa-open   open (needs a lot of RAM)
#   czsl_report (no GPU): results table + report, once the four runs have ended
#
# Run it on baldo from the csp folder:   bash starter/disi/submit_all.sh
# Safe to rerun: does nothing while czsl jobs are queued or running; finished runs are skipped.
# Where each job runs (partition, time limit, memory, QoS) is worked out by slurm_plan.py
# from your account's rules, with short held test jobs that are cancelled immediately.

set -u
cd "$(dirname "$0")/../.." || exit 1
ME=${USER:-$(whoami)}
mkdir -p logs results
D=starter/disi

if ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch not found: run this on baldo.disi.unitn.it"; exit 1
fi
MODE=${1:-}   # --threshold-check: only C-GQA open world at the CSP README threshold
ACTIVE=$(squeue -h -u "$ME" -o "%i %j %T %r" 2>/dev/null | grep -E ' czsl_(setup|gputest|ut-zappos|mit-states|cgqa|report)')
if [ -n "$ACTIVE" ]; then
    if echo "$ACTIVE" | grep -q "DependencyNeverSatisfied" && ! echo "$ACTIVE" | grep -q " RUNNING "; then
        # a job the chain depends on failed, so the rest can never start: clear it and resubmit
        echo "The previous chain is stuck behind a failed job; cancelling it and resubmitting:"
        echo "$ACTIVE"
        echo "$ACTIVE" | awk '{print $1}' | xargs scancel
        sleep 3
    else
        # the chain is alive: rerun only the dataset runs that failed because their data was
        # missing (their job now downloads it first); everything else keeps going
        RETRY=""
        while read -r jname jid; do
            case "$jname" in czsl_ut-zappos|czsl_mit-states|czsl_cgqa-closed|czsl_cgqa-open) ;; *) continue ;; esac
            st=$(sacct -n -X -P -j "$jid" -o State 2>/dev/null | head -1)
            if [ "${st%% *}" = FAILED ] && grep -qE "missing-data|is not downloaded" "logs/slurm_${jname}_${jid}.out" 2>/dev/null; then
                RETRY="$RETRY ${jname#czsl_}"
            fi
        done < <(cat logs/JOBIDS.txt 2>/dev/null)
        if [ -z "$RETRY" ]; then
            echo "czsl jobs are already queued or running, not submitting again:"
            squeue -u "$ME"; exit 0
        fi
        echo "Rerunning what failed for missing data (the other jobs keep going):$RETRY"
    fi
fi

: > logs/submit_attempts.txt
echo "Working out where your jobs can run..."
python3 $D/slurm_plan.py > logs/plan.txt
echo

# plan line: <job> <complete sbatch resource options>
opts() {  # opts <job>: sbatch resource options for that job, from the plan
    awk -v j="$1" '$1 == j { $1 = ""; sub(/^ /, ""); print }' logs/plan.txt
}
missing=""
for j in setup gputest ut-zappos mit-states cgqa-closed cgqa-open report; do
    [ -n "$(opts $j)" ] || missing="$missing $j"
done
if [ -n "$(echo "$missing" | grep -E 'setup|ut-zappos')" ]; then
    echo "!!! No usable partition for:$missing. Details:"
    echo "--- your associations"; sacctmgr -nP show assoc user="$ME" format=cluster,account,partition,qos,defaultqos 2>&1 | head -10
    ACC=$(sacctmgr -nP show user "$ME" format=defaultaccount 2>/dev/null | head -1)
    echo "--- account tree for $ACC (account|parent)"
    sacctmgr -nP show assoc account="$ACC" format=account,parentname 2>&1 | sort -u | head -5
    sacctmgr -nP show assoc tree format=account,parentname 2>/dev/null | grep -iE "tesi|mancini|edu|disi" | sort -u | head -15
    echo "--- partitions (name, accounts allowed, QoS, max time)"
    scontrol -a -o show partition 2>/dev/null | grep -oE "PartitionName=\S+|AllowAccounts=\S+|AllowQos=\S+| QoS=\S+|MaxTime=\S+" | paste -d' ' - - - - - | head -20
    echo "--- cluster settings"
    scontrol show config 2>/dev/null | grep -iE "^ClusterName|JobSubmitPlugins|AccountingStorageEnforce|^SLURM_VERSION" 
    echo "--- your account limits"
    sacctmgr -nP show assoc user="$ME" format=cluster,account,partition,qos,grptres,maxjobs,maxsubmit,maxwall 2>&1 | head -5
    echo "--- groups: $(id 2>&1)"
    echo "--- sbatch: $(sbatch --version 2>&1)"
    echo "--- queue, all users (newest submissions; account, QoS, partition, state)"
    squeue -a -h -o "%V %a %q %P %T" 2>&1 | sort -r | head -8
    echo "--- recent jobs visible in accounting (account, QoS, partition, state)"
    sacct -a -X -n -S now-3days -o account%28,qos%12,partition%14,state%12 2>&1 | sort | uniq -c | sort -rn | head -10
    echo "--- why the test jobs were refused ($(sort -u logs/submit_attempts.txt | wc -l) attempts; distinct errors below)"
    sed 's/.* -> //' logs/submit_attempts.txt | sort | uniq -c | sort -rn | head -10
    echo "--- a few of the attempts"; head -8 logs/submit_attempts.txt
    exit 1
fi
[ -n "$missing" ] && echo "!!! Skipping (no partition fits):$missing"

if [ "$MODE" = "--threshold-check" ]; then
    # C-GQA open world with the threshold the CSP README lists (0.4994), not the one searched on
    # validation (0.5553 in our run); writes results/clip_ViT-L-14_cgqa_open_th0.4994.json
    TH=0.49937106273612186
    o=$(opts cgqa-open); [ -n "$o" ] || { echo "!!! no partition found for the C-GQA open-world job"; exit 1; }
    jid=$(sbatch --parsable -J czsl_cgqa-open-th $o \
          --export=ALL,DATASETS=cgqa,SETTINGS=open,THRESHOLD=$TH,SMALL_MODEL= \
          -o logs/slurm_%x_%j.out $D/run.sbatch) || { echo "!!! submission failed"; exit 1; }
    jid=${jid%%;*}
    echo "cgqa-open at threshold $TH -> $o, job $jid"
    echo "czsl_cgqa-open-th $jid" >> logs/JOBIDS.txt
    if [ -n "$(opts report)" ]; then
        J_REPORT=$(sbatch --parsable -J czsl_report -d afterany:"$jid" $(opts report) \
                   -o logs/slurm_%x_%j.out $D/report.sbatch) && J_REPORT=${J_REPORT%%;*} \
            && echo "report      -> job $J_REPORT" && echo "czsl_report $J_REPORT" >> logs/JOBIDS.txt
    fi
    echo
    squeue -u "$ME" -o "%.10i %.18j %.10P %.9T %.11l %R" 2>/dev/null
    echo
    echo "Submitted. Check with: squeue -u $ME"
    exit 0
fi

if [ -n "${RETRY:-}" ]; then
    # setup is done, so the reruns start without a dependency; the report waits for them too
    RUN_IDS=""
    for spec in "ut-zappos|ut-zappos|both" "mit-states|mit-states|both" "cgqa-closed|cgqa|closed" "cgqa-open|cgqa|open"; do
        IFS='|' read -r name ds settings <<< "$spec"
        if [[ " $RETRY " == *" $name "* ]]; then
            o=$(opts "$name"); [ -n "$o" ] || continue
            jid=$(sbatch --parsable -J "czsl_$name" $o --export=ALL,DATASETS="$ds",SETTINGS="$settings" \
                  -o logs/slurm_%x_%j.out $D/run.sbatch) || { echo "!!! $name submission failed"; continue; }
            jid=${jid%%;*}
            echo "$name -> $o, job $jid (rerun)"
            sed -i "/^czsl_$name /d" logs/JOBIDS.txt && echo "czsl_$name $jid" >> logs/JOBIDS.txt
            RUN_IDS="$RUN_IDS:$jid"
        else
            jid=$(awk -v n="czsl_$name" '$1 == n {print $2}' logs/JOBIDS.txt)
            [ -n "$jid" ] && echo "$ACTIVE" | grep -q "^$jid " && RUN_IDS="$RUN_IDS:$jid"
        fi
    done
    old=$(awk '$1 == "czsl_report" {print $2}' logs/JOBIDS.txt)
    [ -n "$old" ] && scancel "$old" 2>/dev/null
    sed -i "/^czsl_report /d" logs/JOBIDS.txt
    if [ -n "$RUN_IDS" ] && [ -n "$(opts report)" ]; then
        J_REPORT=$(sbatch --parsable -J czsl_report -d afterany"$RUN_IDS" $(opts report) \
                   -o logs/slurm_%x_%j.out $D/report.sbatch) && J_REPORT=${J_REPORT%%;*} \
            && echo "report      -> $(opts report), job $J_REPORT" && echo "czsl_report $J_REPORT" >> logs/JOBIDS.txt
    fi
    echo
    squeue -u "$ME" -o "%.10i %.18j %.10P %.9T %.11l %R" 2>/dev/null
    echo
    echo "Submitted. Check with: squeue -u $ME"
    exit 0
fi

J_SETUP=$(sbatch --parsable -J czsl_setup $(opts setup) -o logs/slurm_%x_%j.out $D/setup.sbatch) \
    || { echo "!!! setup submission failed"; exit 1; }
J_SETUP=${J_SETUP%%;*}
echo "setup       -> $(opts setup), job $J_SETUP"
echo "czsl_setup $J_SETUP" > logs/JOBIDS.txt

if [ -n "$(opts gputest)" ]; then
    J_TEST=$(sbatch --parsable -J czsl_gputest -d afterok:"$J_SETUP" $(opts gputest) \
             -o logs/slurm_%x_%j.out $D/gpu_test.sbatch) && J_TEST=${J_TEST%%;*} \
        && echo "gputest     -> $(opts gputest), job $J_TEST" && echo "czsl_gputest $J_TEST" >> logs/JOBIDS.txt
fi

RUN_IDS=""
for spec in "ut-zappos|ut-zappos|both" "mit-states|mit-states|both" "cgqa-closed|cgqa|closed" "cgqa-open|cgqa|open"; do
    IFS='|' read -r name ds settings <<< "$spec"
    o=$(opts "$name"); [ -n "$o" ] || continue
    jid=$(sbatch --parsable -J "czsl_$name" -d afterok:"$J_SETUP" $o \
          --export=ALL,DATASETS="$ds",SETTINGS="$settings" -o logs/slurm_%x_%j.out $D/run.sbatch) \
        || { echo "!!! $name submission failed"; continue; }
    jid=${jid%%;*}
    echo "$name -> $o, job $jid"
    echo "czsl_$name $jid" >> logs/JOBIDS.txt
    RUN_IDS="$RUN_IDS:$jid"
done

if [ -n "$RUN_IDS" ] && [ -n "$(opts report)" ]; then
    J_REPORT=$(sbatch --parsable -J czsl_report -d afterany"$RUN_IDS" $(opts report) \
               -o logs/slurm_%x_%j.out $D/report.sbatch) && J_REPORT=${J_REPORT%%;*} \
        && echo "report      -> $(opts report), job $J_REPORT" && echo "czsl_report $J_REPORT" >> logs/JOBIDS.txt
fi
echo
squeue -u "$ME" -o "%.10i %.18j %.10P %.9T %.11l %R" 2>/dev/null
echo
echo "Submitted. Check with: squeue -u $ME"
