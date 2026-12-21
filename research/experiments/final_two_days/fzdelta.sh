#!/usr/bin/env bash
# fusion of the six production members on b12 with corrected keep scores.   fzdelta.sh <column> ...
cd /workspace/rogii/work; X=/workspace/scratch/fx; K=/workspace/scratch/pkg; n=0
for c in "$@"; do
  F=$K/mf_dl_$c.txt; grep -v "^#" $K/mf_s52a_1.txt | awk -F'|' -v c=$c 'BEGIN{OFS="|"} {$3="cands_s2d.parquet"; $4=c; print}' > $F
  (NAME=dl_$c MF=$F TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_dl_$c.out 2>&1) & sleep 3; n=$((n+1)); [ $((n % 3)) -eq 0 ] && wait
done; wait
for c in "$@"; do echo "$c: $(grep -h '^\[fused' logs/fs_dl_$c.log | cut -c1-190 | tr '\n' '#')"; done; echo "$(date -u +%H:%M:%S) FZDELTA DONE"
