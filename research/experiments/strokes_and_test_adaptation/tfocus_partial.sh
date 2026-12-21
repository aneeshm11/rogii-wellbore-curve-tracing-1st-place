#!/usr/bin/env bash
# Intermediate all-in file: full test-side fusion of the member file written by tfocus_build.sh after its third addition
# (s40_d11h_d10t_d12t: d10t bundle-treated + d11h + d12t, old g31 / e22) + s33-spec strokes -> subs/s41_tf3_strokes.
#   NAME=<fusion name, default s40_d11h_d10t_d12t> bash tfocus_partial.sh
set -uo pipefail
W=/workspace/rogii/work; cd $W; K=/workspace/scratch/pkg; G=/workspace/scratch/g1
NAME=${NAME:-s40_d11h_d10t_d12t}; OUTN=${OUTN:-s41_tf3_strokes}; FN=${NAME}_full
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $K/mf_$NAME.txt ] && grep -q "fusion $NAME (held-out)" $G/tfocus_build.out 2>/dev/null; do sleep 60; done
say "held-out of $NAME: $(grep -h "fusion $NAME (held-out)" $G/tfocus_build.out | tail -1 | cut -c1-200)"
cp $K/mf_$NAME.txt $K/mf_$FN.txt
NAME=$FN MF=$K/mf_$FN.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$FN.log 2>&1
Z=/workspace/scratch/fs/$FN
[ -e $Z/mtest/d/fusedf.parquet ] || { say "no test fused table - stop"; exit 1; }
SPEC='{"tag":"TF3","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.7,"wgam":1.0,"dec":{"max_jump":512.0,"max_gap":8}}'
BT_PRED=$Z/mtest/d BT_TABLE=$Z/mtest/d/fusedf.parquet BT_COL=f BT_REF=/workspace/rogii/subs/$FN/submission.csv.zip SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$G/tf3_build.log bash cpu.sh 8 $G/build_test.py "$SPEC" /workspace/rogii/subs/$OUTN
say "test file: $(grep -v -i warn $G/tf3_build.log | grep -E 'md5|differs|Traceback|identical' | tail -2 | cut -c1-260)"
say "TF PARTIAL DONE"
