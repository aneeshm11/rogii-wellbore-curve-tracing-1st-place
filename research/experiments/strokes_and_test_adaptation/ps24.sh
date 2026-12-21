#!/usr/bin/env bash
# Pseudo-label sets from the CURRENT best fusion (s24 = base of s32/s33): b12 out-of-fold fused scores + test fused scores (with fill)
set -uo pipefail
W=/workspace/rogii/work; cd $W; PS=$W/pseudo; V=/workspace/scratch/diag/shared/best_val; T=/workspace/scratch/fs/s24_fuse5g/mtest/d
say() { echo "$(date -u +%H:%M:%S) $*"; }
for v in plain carve; do
  KV='{"col":"f","table":"fused.parquet","hi":0.6,"lo":0.2}'; KT='{"col":"f","table":"fusedf.parquet","hi":0.6,"lo":0.2}'
  if [ $v = carve ]; then KV='{"col":"f","table":"fused.parquet","hi":0.6,"lo":0.2,"carve":true}'; KT='{"col":"f","table":"fusedf.parquet","hi":0.6,"lo":0.2,"carve":true}'; fi
  LOG=$W/logs/ps24_${v}_val.log bash cpu.sh 8 tools/make_pseudo.py $V $PS/s24p_${v}_val "$KV" &
  LOG=$W/logs/ps24_${v}_test.log bash cpu.sh 8 tools/make_pseudo.py $T $PS/s24p_${v}_test "$KT" &
  wait
  say "$v: val $(tail -1 $W/logs/ps24_${v}_val.log | cut -c1-120) | test $(tail -1 $W/logs/ps24_${v}_test.log | cut -c1-120)"
done
bash cpu.sh 2 tools/pseudo_merge.py $PS/s24_h06_l02 val=$PS/s24p_plain_val test=$PS/s24p_plain_test > $W/logs/ps24_merge_plain.log 2>&1
bash cpu.sh 2 tools/pseudo_merge.py $PS/s24_carve val=$PS/s24p_carve_val test=$PS/s24p_carve_test > $W/logs/ps24_merge_carve.log 2>&1
for s in s24_h06_l02 s24_carve; do say "pseudo set $s: $([ -e $PS/$s/wells.parquet ] && /workspace/env/bin/python -I -c "import pandas as pd; w = pd.read_parquet('$PS/$s/wells.parquet'); print(len(w), 'wells', w.src.value_counts().to_dict(), 'clean>=0.5', int((w.clean_frac >= 0.5).sum()), 'clean>=0.2', int((w.clean_frac >= 0.2).sum()))" || echo MISSING)"; done
say "PS24 DONE"
