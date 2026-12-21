#!/usr/bin/env bash
# 12-16 prep (CPU): (1) s52a1 (round-1 five + d10x, the best public file 0.9128) at K4.2; (2) K5 stroke-budget probe on t + x (10 members).
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
pm() {  # <fusion dir name> <tag> <K> <out>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$4
  say "file $4: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
pm s52a_1_t ADD1_j256K42 4.2 s52a_1_pm_j256_K42
pm s52a_5_t ADD5_j256K50 5.0 s52a_5_pm_j256_K50
say "PREP 1216 DONE"
