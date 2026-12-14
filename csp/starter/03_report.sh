#!/usr/bin/env bash
# After the runs: the results table and the report, from whatever has finished.
#
#   bash starter/03_report.sh
source "$(dirname "$0")/common.sh"
python starter/summarize.py
echo
python starter/make_report.py
