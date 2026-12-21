#!/usr/bin/env bash
# keep/drop model of x09 trained on its own unseen wells (5-fold) against the one fitted on b12 (i02 table): official score of the 1,499 wells, stroke-free and with strokes
cd /workspace/rogii/work; X=/workspace/scratch/fx; M=runs/merged/x09/new; F=/workspace/scratch/fs/x09_own
MIN_PROB=0 SUB_NDIGITS=1 S2_PARAMS='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}' S2_BADW=$X/misplaced.txt S2_OUT=cands_s2own.parquet LOG=$X/own9_cv.log bash cpu.sh 10 tools/stage2.py cv $M 5
grep AUC $X/own9_cv.log | cut -c1-170; mkdir -p $F
MIN_PROB=0 SUB_NDIGITS=1 FAM_SET=all LOG=$X/own9_r.log bash cpu.sh 9 tools/rescore_dump.py $M $M/cands_s2own.parquet s2 $F 0.02
LOG=$X/own9_k.log SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 bash cpu.sh 8 $X/km_from_dump.py $F $X/km_x09_own.parquet
for q in "o9_35 0.35" "o9_42 0.42" "o9_50 0.5"; do set -- $q; (S="[{\"tag\":\"$1\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":0,\"wgam\":1.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8,\"tau\":$2}}]"; SOL_PATH=$X/sol_x09.parquet G1_PRED=$F G1_TABLE=$X/km_x09_own.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/o9_$1.log bash cpu.sh 9 $X/fastscore.py "$S"; grep -v -i warn $X/o9_$1.log | tail -1 | cut -c1-70) & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) OWN9 DONE"
