#!/usr/bin/env bash
# 12-19: held-out fusion of a base family with any number of independent members, scored in the production stroke frame.
#   bash mfuse.sh <name> <tf|s24> <weight of each independent member> <pipeline name> [<pipeline name> ...]
#   tf  = the six test-adapted members at weight 2 (non-1-bit modes come from this fusion, 1-bit from production s24) -> tag PM_<name>
#   s24 = the s24 family (2,1,1,1,1) (1-bit wells come from this fusion, the other modes from production)            -> tag BW_<name>
set -uo pipefail
W=/workspace/rogii/work; cd $W; K=/workspace/scratch/pkg; G=/workspace/scratch/g1; X=/workspace/scratch/gpu2
N=$1; BASE=$2; WT=$3; shift 3
say() { echo "$(date -u +%H:%M:%S) $*"; }
S35='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}'
SRC=$K/mf_s52a_1.txt; [ $BASE = s24 ] && SRC=$K/mf_s61_bw1.txt
grep -v "s60s_" $SRC > $K/mf_$N.txt
for pn in "$@"; do
  [ -e $W/runs/merged/$pn/val/cands_s2.parquet ] || { say "missing held-out table of $pn"; exit 1; }
  echo "$pn|$W/runs/merged/$pn/val|cands_s2.parquet|s2|$W/runs/merged/$pn/test|cands_s2.parquet|s2|$WT" >> $K/mf_$N.txt
done
NAME=$N MF=$K/mf_$N.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$N.log 2>&1
say "fusion $N (held-out, plain decode): $(grep -h -E '^\[fused\]' $W/logs/fs_$N.log | cut -c1-170)"
Z=/workspace/scratch/fs/$N/mval/d; wts=$(grep -v '^#' $K/mf_$N.txt | grep '|' | cut -d'|' -f8 | paste -sd, -)
FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$X/fw_$N.log bash cpu.sh 8 tools/fuse_eval.py $Z "{\"fused\":[$wts]}"
if [ $BASE = s24 ]; then MODES=bw; TAG=BW_$N; else MODES=rgb,rgba,pal,gray; TAG=PM_$N; fi
G1_ALT_MODES=$MODES G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/var_$N.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"$TAG\",$S35}]"
say "STROKE FRAME $N ($BASE + $* at $WT; weights $wts): $(grep -v -i warn $X/var_$N.log | grep rew | tail -1 | cut -c1-150)"
say "MFUSE $N DONE"
