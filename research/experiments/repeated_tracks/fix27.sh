#!/usr/bin/env bash
# 12-20: single-copy override with the exact-copy rule: 25 scans as before + 989d9497 (missed by the whole-width rule) + 4e50b900 (its copies start at column 455, not 110):  dup/fix27/{npz links}, fix27_test.parquet, wells_test_27.txt
set -uo pipefail
D=/workspace/scratch/dup; F=/workspace/scratch/fs; cd /workspace/rogii/work; PY=/workspace/env/bin/python; export RF_REP2=0.7 RF_EXACT=$D/rep_exact_test.json
for t in fex2 fex3; do Z=$F/s64_$t/mtest/d; LOG=$D/gate_$t.log bash cpu.sh 4 $D/gate.py test $Z $D/gate_$t.parquet; grep -v -i warn $D/gate_$t.log | tail -1 | cut -c1-300; $PY -I $D/gate_table.py $Z/fusedf.parquet $D/gate_$t.parquet $D/fixg_${t}_test.parquet 0.5; done
$PY -I - <<'PY'
import pandas as pd, os, glob, shutil
D = "/workspace/scratch/dup"; F = "/workspace/scratch/fs"; shutil.rmtree(f"{D}/fix27", ignore_errors=True); os.makedirs(f"{D}/fix27"); new = {"989d9497": f"{F}/s64_fex2/mtest/d/989d9497.npz", "4e50b900": f"{F}/s64_fex3/mtest/d/4e50b900.npz"}
for p in glob.glob(f"{D}/fix26/*.npz"):
    if os.path.basename(p)[:-4] not in new: os.symlink(os.path.realpath(p), f"{D}/fix27/{os.path.basename(p)}")
for w, p in new.items(): os.symlink(p, f"{D}/fix27/{w}.npz")
a = pd.read_parquet(f"{D}/fix26_test.parquet"); a = pd.concat([a[~a.id.isin(new)]] + [pd.read_parquet(f"{D}/fixg_{t}_test.parquet") for t in ("fex2", "fex3")], ignore_index=True); a.to_parquet(f"{D}/fix27_test.parquet"); open(f"{D}/wells_test_27.txt", "w").write("\n".join(sorted(a.id.unique())) + "\n"); print("test wells", a.id.nunique(), "| files", len(glob.glob(f"{D}/fix27/*.npz")))
PY
