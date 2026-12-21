#!/usr/bin/env bash
# early look: the wells x09_s301 has already dumped -> merge, table, keep scores, rescored dump, score table, census    bash x09_early.sh <tag>
set -uo pipefail
T=$1; W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; P=$R/x09_s301/pred_$T; M=$R/merged/x09/$T; F=/workspace/scratch/fs/x09_$T; OLD='{"wide":4.0,"sx":0,"sy":0}'; PY=/workspace/env/bin/python
say() { echo "$(date -u +%H:%M:%S) $*"; }
rm -rf $P $M $F; mkdir -p $P $M $F; for h in 0 1; do find $R/x09_s301/pred_fx$h -maxdepth 1 -name "*.npz" -mmin +1 | while read f; do ln -sf $f $P/; done; done; say "wells: $(ls $P | wc -l)"
LOG=$X/e_m_$T.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $P; tail -n 1 $X/e_m_$T.log | cut -c1-160
for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/e_t${i}_$T.log bash cpu.sh 9 tools/stage2.py tpart $M $i 3 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/e_t_$T.log bash cpu.sh 2 tools/stage2.py tmerge $M 3; tail -n 1 $X/e_t_$T.log | cut -c1-160
MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/e_a_$T.log bash cpu.sh 9 tools/stage2.py apply $M /workspace/rogii/subs/s60s_i02/stage2.txt; say "$(grep scored $X/e_a_$T.log | tail -n 1 | cut -c1-140)"
MIN_PROB=0 SUB_NDIGITS=1 FAM_SET=all LOG=$X/e_r_$T.log bash cpu.sh 9 tools/rescore_dump.py $M $M/cands_s2.parquet s2 $F 0.02
[ -e $X/sol_x09.parquet ] || $PY -I -c "
import pandas as pd
d = pd.concat([pd.read_csv(f'/workspace/rogii/data/train_curves_{p}.csv', dtype={'id': str}) for p in ('b09','b10','b11')]); d[['id','curves','zone']].to_parquet('$X/sol_x09.parquet'); print(len(d), 'annotated wells')"
LOG=$X/e_k_$T.log SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 bash cpu.sh 8 $X/km_from_dump.py $F $X/km_x09_$T.parquet; tail -n 1 $X/e_k_$T.log
for i in 0 1 2; do SOL_PATH=$X/sol_x09.parquet G1_PRED=$F G1_TABLE=$X/km_x09_$T.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/e_c${i}_$T.log bash cpu.sh 9 $X/census.py $X/census_$T.parquet $i/3 & sleep .5; done; wait; grep -h -v -i warn $X/e_c?_$T.log | tail -n 6 | cut -c1-220; say "EARLY $T DONE"
