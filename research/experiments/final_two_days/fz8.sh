#!/usr/bin/env bash
# six members with version B's scores, plus x09 and x06 as further tracers (weights 0 / 1 / 2 against 2), held-out wells
cd /workspace/rogii/work; X=/workspace/scratch/fx; K=/workspace/scratch/pkg; M=/workspace/rogii/work/runs/merged
for w in 0 1 2; do F=$K/mf_e8_$w.txt; grep -v "^#" $K/mf_s52a_1.txt | awk -F'|' 'BEGIN{OFS="|"} {$3="cands_s2b2.parquet"; $4="s2"; print}' > $F; [ $w -gt 0 ] && for m in x09 x06; do echo "$m|$M/$m/val|cands_s2t2.parquet|s2|$M/$m/val|cands_s2t2.parquet|s2|$w" >> $F; done; (NAME=e8_$w MF=$F TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_e8_$w.out 2>&1) & sleep 3; done; wait
for w in 0 1 2; do echo "x09 + x06 with weight $w: $(grep -h '^\[fused' logs/fs_e8_$w.log | cut -c1-200)"; done; echo "$(date -u +%H:%M:%S) FZ8 DONE"
