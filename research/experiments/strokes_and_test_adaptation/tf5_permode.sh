#!/usr/bin/env bash
# After tfocus_build.sh's full 5-member test-focused fusion (fs/s40_tfocus): two per-mode files (1-bit wells from s24, other modes
# from the test-focused fusion) with s33's strokes, joins <= 512 px (K3.45) and <= 256 px (K3.5) -> subs/s43_tf5_pm_j512 / _j256.
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; Z=/workspace/scratch/fs/s40_tfocus
say() { echo "$(date -u +%H:%M:%S) $*"; }
until grep -q "full fusion s40_tfocus" $G/tfocus_build.out 2>/dev/null && [ -e $Z/mtest/d/fusedf.parquet ]; do sleep 60; done
say "full fusion: $(grep -h 'full fusion s40_tfocus' $G/tfocus_build.out | tail -1 | cut -c1-200)"
B='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"wgam":1.0'
for v in j512 j256; do
  if [ $v = j512 ]; then S="{\"tag\":\"TF5pm_j512\",$B,\"K\":3.45,\"dec\":{\"max_jump\":512.0,\"max_gap\":8}}"; else S="{\"tag\":\"TF5pm_j256\",$B,\"K\":3.5,\"dec\":{\"max_jump\":256.0,\"max_gap\":8}}"; fi
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/tf5pm_${v}_build.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/s43_tf5_pm_$v
  say "$v: $(grep -v -i warn $G/tf5pm_${v}_build.log | grep -E 'md5|differs|Traceback|identical' | tail -2 | cut -c1-240 | tr '\n' ' ')"
done
# full-mode (every mode from the test-focused fusion; 1-bit included) at K3.35 for size
S="{\"tag\":\"TF5full_j512\",$B,\"K\":3.35,\"dec\":{\"max_jump\":512.0,\"max_gap\":8}}"
BT_PRED=$Z/mtest/d BT_TABLE=$Z/mtest/d/fusedf.parquet BT_COL=f BT_REF=/workspace/rogii/subs/s40_tfocus/submission.csv.zip SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$G/tf5full_build.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/s43_tf5_full_j512
say "full-mode: $(grep -v -i warn $G/tf5full_build.log | grep -E 'md5|differs|Traceback|identical' | tail -2 | cut -c1-240 | tr '\n' ' ')"
say "TF5 PERMODE DONE"
