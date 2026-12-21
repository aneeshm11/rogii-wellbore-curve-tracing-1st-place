#!/usr/bin/env bash
# 12-19: test file for any fusion described by a member file.
#   NAME=<non-1-bit fusion> [BW=<1-bit fusion>; default = production s24] bash build_test_mf.sh
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; K=/workspace/scratch/pkg; X=/workspace/scratch/gpu2
say() { echo "$(date -u +%H:%M:%S) $*"; }
SPEC='{"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
for mf in $K/mf_$NAME.txt ${BW:+$K/mf_$BW.txt}; do
  for t in $(grep -v '^#' $mf | grep '|' | awk -F'|' '{print $5"/"$6}'); do until [ -e $t ]; do sleep 20; done; done
done
Z=/workspace/scratch/fs/${NAME}_t
( NAME=${NAME}_t MF=$K/mf_$NAME.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_${NAME}_t.log 2>&1 ) &
if [ -n "${BW:-}" ]; then ( NAME=${BW}_t MF=$K/mf_$BW.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_${BW}_t.log 2>&1 ) & fi
wait
[ -e $Z/mtest/d/fusedf.parquet ] || { say "no test fused table for $NAME - stop"; exit 1; }
OUT=/workspace/rogii/subs/${NAME}_pm_j256${BW:+_$BW}
if [ -n "${BW:-}" ]; then
  ZB=/workspace/scratch/fs/${BW}_t/mtest/d; [ -e $ZB/fusedf.parquet ] || { say "no test fused table for $BW - stop"; exit 1; }
  export BT_PRED=$ZB BT_TABLE=$ZB/fusedf.parquet BT_COL=f BT_REF=/workspace/rogii/subs/${BW}_t/submission.csv.zip
fi
BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$X/build_${NAME}.log bash cpu.sh 8 $G/build_test.py "$SPEC" $OUT
say "test file $OUT: $(grep -v -i warn $X/build_${NAME}.log | grep -E 'md5|differs|Traceback|identical|errors' | tail -3 | cut -c1-260)"
ls -la $OUT/submission.csv.zip 2>/dev/null | cut -c1-120
say "BUILD $NAME DONE"
