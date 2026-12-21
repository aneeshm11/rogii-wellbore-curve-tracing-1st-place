#!/usr/bin/env bash
# 12-19: held-out evaluation of the single-copy run (7 flagged b12 wells replaced; replicas into all copies), two edge settings.
set -uo pipefail
W=/workspace/rogii/work; cd $W; X=/workspace/scratch/dup; Z=/workspace/scratch/fs/s52a_1/mval/d; F=/workspace/scratch/fs/s64_fmask/mtest/d
until grep -q "MASK PIPE fmask DONE" $X/mask_pipe_fmask.log 2>/dev/null; do sleep 20; done
S='"repfix":true,"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}'
for t in 0 30; do
  RF_MODE=all RF_TRIM=$t G1_FIX_PRED=$F G1_FIX_TABLE=$F/fusedf.parquet G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$X/MK_fmask_t$t.log bash cpu.sh 8 /workspace/scratch/g1/variants_g1.py "[{\"tag\":\"MK_fmask_t$t\",$S}]"
done
# single-copy candidates WITHOUT any replication (umin mode adds nothing for clean candidates): what the left copy alone gives
RF_MODE=umin G1_FIX_PRED=$F G1_FIX_TABLE=$F/fusedf.parquet G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$X/MK_fmask_norep.log bash cpu.sh 8 /workspace/scratch/g1/variants_g1.py "[{\"tag\":\"MK_fmask_norep\",$S}]"
/workspace/env/bin/python -I - > $X/mask_eval.txt 2>&1 <<'PY'
import pandas as pd
R = "/workspace/scratch/g1/res"
ids = ["f4227278", "f4c416cc", "f70f482a", "fabefbc5", "fe08bedf", "fdaad3d4", "fff8a87b"]
T = pd.DataFrame({t: pd.read_parquet(f"{R}/{t}.parquet").s[ids] for t in ("PM_K35", "RF_v4", "MK_fmask_norep", "MK_fmask_t0", "MK_fmask_t30")})
print(T.round(4).to_string()); print("sum over the 7 wells:", T.sum().round(3).to_dict()); print("gain in b12 points (x 100 / 415):", ((T.sum() - T.PM_K35.sum()) * 100 / 415).round(3).to_dict())
PY
echo "$(date -u +%H:%M:%S) MASK EVAL DONE" >> $X/mask_eval.txt
