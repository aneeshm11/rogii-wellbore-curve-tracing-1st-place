#!/usr/bin/env bash
# 12-19 20:50: gated single-copy override for ALL flagged test wells from the GPU run (tag fmask); then the test file.
set -uo pipefail
X=/workspace/scratch/dup; F=/workspace/scratch/fs; cd /workspace/rogii/work; PY=/workspace/env/bin/python
$PY -I - <<'PY'
import pandas as pd
Z = "/workspace/scratch/fs/s64_fmask/mtest/d"; X = "/workspace/scratch/dup"
t = pd.read_parquet(f"{Z}/fusedf.parquet"); te = set(open(f"{X}/wells_test_all.txt").read().split()); b = set(open(f"{X}/wells_b12_all.txt").read().split())
import os
for tag, ids in (("test", te), ("b12", b)):
    d = f"{X}/fm_{tag}"; os.makedirs(d, exist_ok=True); t[t.id.isin(ids)].to_parquet(f"{d}/fusedf.parquet")
    for w in sorted(ids):
        dst = f"{d}/{w}.npz"
        if not os.path.exists(dst): os.symlink(f"{Z}/{w}.npz", dst)
    print(tag, "wells in the fused table:", t[t.id.isin(ids)].id.nunique(), "of", len(ids))
PY
LOG=$X/gate24_test.log bash cpu.sh 6 $X/gate.py test $X/fm_test $X/gate24_test.parquet; grep -v -i warn $X/gate24_test.log | tail -24 | cut -c1-330
LOG=$X/gate24_b12.log bash cpu.sh 6 $X/gate.py b12 $X/fm_b12 $X/gate24_b12.parquet
$PY -I $X/gate_table.py $X/fm_test/fusedf.parquet $X/gate24_test.parquet $X/fixg24_test.parquet 0.5
$PY -I $X/gate_table.py $X/fm_b12/fusedf.parquet $X/gate24_b12.parquet $X/fixg24_b12.parquet 0.5
rm -f $X/repfix_stat.jsonl
FIXDIR=$F/s64_fmask/mtest/d FIXTABLE=$X/fixg24_test.parquet bash $X/build_fix.sh $X/wells_test_all.txt s52a_1_pm_j256_sc24g 30 left
cp $X/repfix_stat.jsonl $X/repfix_stat_sc24g.jsonl
echo "$(date -u +%H:%M:%S) FIX24 DONE"
