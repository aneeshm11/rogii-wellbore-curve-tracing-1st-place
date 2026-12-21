#!/usr/bin/env bash
# keep/drop scores of i02 with the unseen wells of x09 in the training (weight 0.4), then fusions of the six members with i02 at several weights (held-out wells, same member tables as production)
cd /workspace/rogii/work; X=/workspace/scratch/fx; K=/workspace/scratch/pkg; R=runs/merged; M=/workspace/rogii/work/runs/merged
MIN_PROB=0 SUB_NDIGITS=1 S2_PARAMS='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}' S2_EXTRA=$R/x09/new S2_BADW=$X/misplaced.txt S2_XW=0.4 S2_OUT=cands_s2x.parquet LOG=$X/i02x_cv.log bash cpu.sh 10 tools/stage2.py cv $R/s60s_i02/val 5
grep AUC $X/i02x_cv.log | cut -c1-170; echo "$(date -u +%H:%M:%S) scores done"
for w in 0 2 4 8; do F=$K/mf_i7_$w.txt; grep -v "^#" $K/mf_s52a_1.txt > $F; [ $w -gt 0 ] && echo "i02x|$M/s60s_i02/val|cands_s2x.parquet|s2|$M/s60s_i02/test|cands_s2.parquet|s2|$w" >> $F; done
F=$K/mf_i7_4o.txt; grep -v "^#" $K/mf_s52a_1.txt > $F; echo "i02|$M/s60s_i02/val|cands_s2.parquet|s2|$M/s60s_i02/test|cands_s2.parquet|s2|4" >> $F
(NAME=i7_0 MF=$K/mf_i7_0.txt TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_i7_0.out 2>&1) & sleep 3; (NAME=i7_4 MF=$K/mf_i7_4.txt TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_i7_4.out 2>&1) & sleep 3; (NAME=i7_8 MF=$K/mf_i7_8.txt TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_i7_8.out 2>&1) & wait
(NAME=i7_2 MF=$K/mf_i7_2.txt TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_i7_2.out 2>&1) & sleep 3; (NAME=i7_4o MF=$K/mf_i7_4o.txt TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_i7_4o.out 2>&1) & wait
for w in 0 2 4 8 4o; do echo "weight $w: $(grep -h '^\[fused' logs/fs_i7_$w.log | tail -1 | cut -c1-170)"; done; echo "$(date -u +%H:%M:%S) I02X DONE"
