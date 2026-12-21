#!/usr/bin/env bash
# Per-mode fusion build: wells of MODES (default bw,pal) take the alternative fusion NAME (e.g. s35_d12s), all others s24.
#   NAME=<fusion> WTS=<comma weights> OUT=<subs dir name> [MODES=bw,pal] bash permode_build.sh
# 1) alternative fusion's held-out fused table  2) b12 score of the per-mode version with s33's strokes (vs s33)
# 3) full alternative fusion on test (fused + fill)  4) per-mode test file with s33's strokes + all checks.
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; K=/workspace/scratch/pkg; Z=/workspace/scratch/fs/$NAME
MODES=${MODES:-bw,pal}
say() { echo "$(date -u +%H:%M:%S) $*"; }
SPEC='{"tag":"PM_'$NAME'","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.7,"wgam":1.0,"dec":{"max_jump":512.0,"max_gap":8}}'
# 1)
FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$G/pm_${NAME}_fusewrite.log bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d "{\"fused\":[$WTS]}"
[ -e $Z/mval/d/fused.parquet ] || { say "no held-out fused table for $NAME - stop"; exit 1; }
# 2)
G1_ALT_MODES=$MODES G1_ALT_PRED=$Z/mval/d G1_ALT_TABLE=$Z/mval/d/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$G/pm_${NAME}_b12.log bash cpu.sh 8 $G/variants_g1.py "[$SPEC]"
say "per-mode b12 with strokes: $(grep -v -i warn $G/pm_${NAME}_b12.log | grep 'rew' | tail -1 | cut -c1-200)"
/workspace/env/bin/python -I $G/cmp_dd.py PM_$NAME 2>&1 | grep -v -i warn | grep b12
# 3)
NAME=$NAME MF=$K/mf_$NAME.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_${NAME}_full.log 2>&1
[ -e $Z/mtest/d/fusedf.parquet ] || { say "no test fused table for $NAME - stop"; exit 1; }
say "test-side fusion $NAME done"
# 4)
BT_ALT_MODES=$MODES BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$G/pm_${NAME}_build.log bash cpu.sh 8 $G/build_test.py "$SPEC" /workspace/rogii/subs/$OUT
say "test file: $(grep -v -i warn $G/pm_${NAME}_build.log | grep -E 'md5|differs|Traceback|identical' | tail -2 | cut -c1-250)"
say "PERMODE BUILD DONE"
