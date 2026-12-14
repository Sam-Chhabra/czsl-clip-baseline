#!/usr/bin/env bash
# Prints what the machine has (GPUs, scheduler, disk, internet). Changes nothing.
#
#   bash starter/00_check_machine.sh

line() { printf '\n== %s ==\n' "$1"; }

line "Machine"
echo "host: $(hostname)   user: $(whoami)   home: $HOME"

line "GPUs"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
    nvidia-smi | grep -o "CUDA Version: [0-9.]*"
else
    echo "no GPU visible here"
fi

line "Job scheduler"
if command -v sinfo >/dev/null 2>&1; then
    echo "Slurm. Partitions (name, availability, time limit, nodes, memory per node in MB):"
    sinfo -h -o "%P %a %l %D %m" 2>/dev/null | sort -u | head -20
    command -v sacctmgr >/dev/null 2>&1 && sacctmgr -nP show assoc user="$USER" format=account,partition,qos 2>/dev/null | head
elif command -v qstat >/dev/null 2>&1; then
    echo "PBS"; qstat -Q 2>/dev/null | head -25
else
    echo "no scheduler"
fi

line "Python / conda"
command -v conda >/dev/null 2>&1 && conda --version || echo "no conda on PATH"
[ -d "$HOME/miniforge3" ] && echo "miniforge in ~/miniforge3"
command -v python3 >/dev/null 2>&1 && python3 --version

line "Disk space"
df -h "$HOME" 2>/dev/null | tail -1 | awk '{print "home: "$4" free of "$2}'
command -v quota >/dev/null 2>&1 && quota -s 2>/dev/null | tail -3
echo "Needed: about 20 GB (datasets, CLIP, GloVe) plus about 6 GB for the Python environment"

line "Memory"
free -g 2>/dev/null | head -2

line "Internet from this machine"
for u in https://github.com https://pypi.org https://download.pytorch.org https://openaipublic.azureedge.net https://huggingface.co http://wednesday.csail.mit.edu http://vision.cs.utexas.edu https://senthilpurushwalkam.com https://nlp.stanford.edu; do
    if curl -s -o /dev/null --max-time 10 "$u"; then echo "ok      $u"; else echo "BLOCKED $u"; fi
done
