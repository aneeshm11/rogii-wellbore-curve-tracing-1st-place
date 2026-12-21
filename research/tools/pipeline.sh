#!/usr/bin/env bash
# CPU: from validation + test dumps of one model to scored candidates and submission files.
#   bash tools/pipeline.sh <val_pred_dir> <test_pred_dir> <name>
# 1. candidate table + grouped CV of the second stage on the validation dumps (official metric, out-of-fold)
# 2. second stage fitted on all validation candidates, applied to the test candidates
# 3. two submission files: raw first-stage scores, and second-stage scores at the CV-selected threshold
set -uo pipefail
V=$(readlink -f "$1"); T=$(readlink -f "$2"); N=$3
W=/workspace/rogii/work; S=/workspace/rogii/subs/$N; mkdir -p "$S"
export LOG=$W/logs/pipeline_$N.log; : > "$LOG"
cd $W
bash cpu.sh 8 tools/score_dump.py "$V" '{"tau":[0.4,0.5,0.6,0.7]}'
bash cpu.sh 8 tools/stage2.py table "$V"
bash cpu.sh 8 tools/stage2.py cv "$V" 5
bash cpu.sh 8 tools/stage2.py fit "$V" "$S/stage2.txt"
bash cpu.sh 8 tools/stage2.py apply "$T" "$S/stage2.txt"
TAU=$(/workspace/env/bin/python -I -c "import json; print(json.load(open('$V/s2_cv.json'))['best_tau'])")
RAW=$(grep "^\[tau=" "$LOG" | sort -t' ' -k3 -r | head -1 | sed 's/^\[tau=\([0-9.]*\)\].*/\1/')
bash cpu.sh 8 tools/make_sub.py "$T" "$S/raw/submission.csv.zip" "{\"col\":\"prob\",\"tau\":$RAW}"
bash cpu.sh 8 tools/make_sub.py "$T" "$S/s2/submission.csv.zip" "{\"col\":\"s2\",\"tau\":$TAU}"
unset LOG
grep -v -i warn $W/logs/pipeline_$N.log | grep -E "^\[|gain of|fitted|scored|submission|ok|ERR" | cut -c1-240
