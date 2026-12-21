#!/usr/bin/env bash
# single-copy predictions of x09 (tag fmask, dump of x09_s301) -> candidate table, keep scores (model fitted on b12), rescored dump, score table
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; T=${1:-fmask}; E=${2:-x09_s301}; P=$R/$E/pred_$T; N=${E%%_*}; M=$R/merged/$N/$T; F=/workspace/scratch/fs/${N}_$T; OLD='{"wide":4.0,"sx":0,"sy":0}'
until [ -e $P/DONE ]; do sleep 5; done; rm -rf $M $F; mkdir -p $M $F
LOG=$X/r_m_$N$T.log MIN_PROB=0.05 bash cpu.sh 8 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $P
for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/r_t${i}_$N$T.log bash cpu.sh 8 tools/stage2.py tpart $M $i 3 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/r_t_$N$T.log bash cpu.sh 2 tools/stage2.py tmerge $M 3
MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/r_a_$N$T.log bash cpu.sh 8 tools/stage2.py apply $M /workspace/rogii/subs/s60s_i02/stage2.txt; grep scored $X/r_a_$N$T.log | tail -n 1 | cut -c1-140
MIN_PROB=0 SUB_NDIGITS=1 FAM_SET=all LOG=$X/r_r_$N$T.log bash cpu.sh 8 tools/rescore_dump.py $M $M/cands_s2.parquet s2 $F 0.02
LOG=$X/r_k_$N$T.log SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 bash cpu.sh 8 $X/km_from_dump.py $F $X/km_${N}_$T.parquet; tail -n 1 $X/r_k_$N$T.log; echo "$(date -u +%H:%M:%S) REP PIPE $N $T DONE"
