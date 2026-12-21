#!/usr/bin/env bash
# 12-19 control for the independent-member test: add lineage SIBLINGS (x chain) to the six-member fusion at the same weights.
set -uo pipefail
W=/workspace/rogii/work; cd $W; K=/workspace/scratch/pkg; G=/workspace/scratch/g1; X=/workspace/scratch/gpu2
say() { echo "$(date -u +%H:%M:%S) $*"; }
S35='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}'
fz() { NAME=$1 MF=$K/mf_$1.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$1.log 2>&1; say "fusion $1 (held-out, plain decode): $(grep -h -E '^\[fused\]' $W/logs/fs_$1.log | cut -c1-170)"; }
fz s62_c1 & fz s62_c3 & wait
say "reference six-member fusion:        $(grep -h -E '^\[fused\]' $W/logs/fs_s52a_1.log | cut -c1-170)"
for n in s62_c1 s62_c3; do
  Z=/workspace/scratch/fs/$n/mval/d; wts=$(grep -v '^#' $K/mf_$n.txt | grep '|' | cut -d'|' -f8 | paste -sd, -)
  FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$X/fw_$n.log bash cpu.sh 8 tools/fuse_eval.py $Z "{\"fused\":[$wts]}"
  G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/var_$n.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"PM_$n\",$S35}]"
  say "STROKE FRAME $n: $(grep -v -i warn $X/var_$n.log | grep rew | tail -1 | cut -c1-150)"
done
say "CTL DONE"
