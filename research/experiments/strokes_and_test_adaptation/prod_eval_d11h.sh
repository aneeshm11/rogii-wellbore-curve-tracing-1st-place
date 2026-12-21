#!/usr/bin/env bash
# d11h (d11 + 8k steps on the s24 hard-well labels, no boost): single pipeline + s24 fusion with d11h for d11 (held-out), per mode
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/d11h/pred_fvall/DONE ]; do sleep 30; done
PN=s27s_d11h MEMBERS="d11h" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_s27s_d11h.log 2>&1
say "single s27s_d11h: $(grep -h 'held-out CV' $W/logs/pipe_s27s_d11h.log | tail -1 | cut -c1-170)"
say "   (d11 single s15s_d11: $(grep -h '^BEST' $W/logs/pg_s15s_d11_cv.log | tail -1 | cut -c1-150))"
NAME=s37_d11h MF=$K/mf_s37_d11h.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s37_d11h.log 2>&1
say "fusion s37_d11h (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s37_d11h.log | cut -c1-200)"
say "reference s24 fused:          $(grep -h -E '^\[fused\]' $W/logs/fs_s24_fuse5g.log | cut -c1-200)"
say "PROD EVAL D11H DONE"
until [ -e $R/d11h/pred_ftest/DONE ]; do sleep 30; done
PN=s27s_d11h MEMBERS="d11h" bash $K/pipe_genN.sh > $W/logs/pipe_s27s_d11h_full.log 2>&1
say "D11H TEST SIDE DONE"
