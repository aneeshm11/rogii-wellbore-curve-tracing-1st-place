#!/usr/bin/env bash
# 12-20 10:06: x09 on b12 -> candidate table; keep/drop model fitted on x09's own b12 candidates (415 wells, no sibling mismatch), scored on b09-b11 against fits on ~980 other wells of the same model
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; M=$R/merged/x09/val; OLD='{"wide":4.0,"sx":0,"sy":0}'; PY=/workspace/env/bin/python
say() { echo "$(date -u +%H:%M:%S) $*"; }
mkdir -p $M
LOG=$X/x09v_m.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/x09_s301/pred_fvall; say merged
for i in 0 1; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x09v_t$i.log bash cpu.sh 9 tools/stage2.py tpart $M $i 2 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x09v_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 2; say "table ready"
for p in b09 b10 b11; do for v in b12_own other_parts_all all_plus_own; do LOG=$X/sc_${p}_$v.log MIN_PROB=0 SUB_NDIGITS=1 bash cpu.sh 8 $X/s2batch2.py $p $v & sleep 1; done; wait; done
say "X09VAL DONE"
