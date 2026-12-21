#!/usr/bin/env bash
# d12h (d12_cst + 13k steps on the s24 hard-well pseudo-labels): single pipeline, then the s24 fusion with d12h in place of d12 (held-out only)
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs
say() { echo "$(date -u +%H:%M:%S) $*"; }
for t in fvall ftest; do until [ -e $R/d12h/pred_$t/DONE ]; do sleep 60; done; done
say "d12h dumps: $(ls $R/d12h/pred_fvall | grep -c npz) / $(ls $R/d12h/pred_ftest | grep -c npz)"
PN=s26s_d12h MEMBERS="d12h" bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s26s_d12h.log 2>&1
say "single pipeline s26s_d12h: $(grep -h 'held-out CV' $W/logs/pipe_s26s_d12h.log | tail -1 | cut -c1-200)"
say "  (d12 single s15s_d12: $(grep -h '^BEST' $W/logs/pg_s15s_d12_cv.log 2>/dev/null | tail -1 | cut -c1-160))"
NAME=s34_d12h MF=/workspace/scratch/pkg/mf_s34_d12h.txt TAU=0.35 ONLYVAL=1 bash /workspace/scratch/pkg/fuse_final.sh > $W/logs/fz_s34_d12h.log 2>&1
say "fusion with d12h (held-out): $(grep -h -E '^\[' $W/logs/fs_s34_d12h.log | cut -c1-200 | tr '\n' ' ')"
say "PROD EVAL D12H DONE"
