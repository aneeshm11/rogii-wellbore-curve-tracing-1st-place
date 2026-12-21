#!/usr/bin/env bash
# Board probe for round 2 (12-13): the round-1 fusion with d10u (round 2, bundle-treated) in place of d10t; per-mode file at s43b's
# settings (1-bit from s24, K3.5 j256) -> subs/s50_d10u_pm_j256. Held-out: 0.9162 / 0.9025 vs round-1 0.9190 / 0.9064.
set -uo pipefail
W=/workspace/rogii/work; cd $W; K=/workspace/scratch/pkg; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
NAME=s50_d10u_t MF=$K/mf_s50_d10u.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s50_d10u_t.log 2>&1
say "test-side fusion done: $(ls /workspace/scratch/fs/s50_d10u_t/mtest/d/fusedf.parquet 2>&1 | cut -c1-120)"
Z=/workspace/scratch/fs/s50_d10u_t
S='{"tag":"D10Upm_j256","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$G/build_D10Upm_j256.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/s50_d10u_pm_j256
say "file s50_d10u_pm_j256: $(grep -v -i warn $G/build_D10Upm_j256.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
say "D10U PROBE DONE"
