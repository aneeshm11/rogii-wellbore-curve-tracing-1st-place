#!/usr/bin/env bash
# 12-20: adds the two test scans (and f2091ad8 on held-out) of the weaker-repetition rule to the single-copy override:  dup/fix26/{npz links}, fix26_test.parquet (26 wells), fix8_b12.parquet
set -uo pipefail
D=/workspace/scratch/dup; F=/workspace/scratch/fs; cd /workspace/rogii/work; PY=/workspace/env/bin/python; export RF_REP2=0.7
until grep -q "MASK PIPE fext DONE" $D/mask_pipe_fext.log; do sleep 5; done
$PY -I - <<'PY'
import pandas as pd, os
D = "/workspace/scratch/dup"; Z = "/workspace/scratch/fs/s64_fext/mtest/d"; t = pd.read_parquet(f"{Z}/fusedf.parquet")
for tag, ids in (("test", ["1df7d603", "56cbab7f"]), ("b12", ["f2091ad8"])):
    d = f"{D}/fe_{tag}"; os.makedirs(d, exist_ok=True); t[t.id.isin(ids)].to_parquet(f"{d}/fusedf.parquet")
    for w in ids:
        if not os.path.lexists(f"{d}/{w}.npz"): os.symlink(f"{Z}/{w}.npz", f"{d}/{w}.npz")
PY
for t in test b12; do LOG=$D/gate_ext_$t.log bash cpu.sh 4 $D/gate.py $t $D/fe_$t $D/gate_ext_$t.parquet; grep -v -i warn $D/gate_ext_$t.log | tail -2 | cut -c1-330; $PY -I $D/gate_table.py $D/fe_$t/fusedf.parquet $D/gate_ext_$t.parquet $D/fixg_ext_$t.parquet 0.5; done
$PY -I - <<'PY'
import pandas as pd, os, glob
D = "/workspace/scratch/dup"; F = "/workspace/scratch/fs"; os.makedirs(f"{D}/fix26", exist_ok=True)
for z in ("s64_fmask", "s64_fext"):
    for p in glob.glob(f"{F}/{z}/mtest/d/*.npz"):
        q = f"{D}/fix26/{os.path.basename(p)}"
        if not os.path.lexists(q): os.symlink(p, q)
a = pd.concat([pd.read_parquet(f"{D}/fixg24_test.parquet"), pd.read_parquet(f"{D}/fixg_ext_test.parquet")], ignore_index=True); a.to_parquet(f"{D}/fix26_test.parquet"); b = pd.concat([pd.read_parquet(f"{D}/fixg24_b12.parquet"), pd.read_parquet(f"{D}/fixg_ext_b12.parquet")], ignore_index=True); b.to_parquet(f"{D}/fix8_b12.parquet")
open(f"{D}/wells_test_26.txt", "w").write("\n".join(sorted(a.id.unique())) + "\n"); open(f"{D}/wells_b12_8.txt", "w").write("\n".join(sorted(b.id.unique())) + "\n"); print("test wells", a.id.nunique(), "| held-out wells", b.id.nunique())
PY
echo "$(date -u +%H:%M:%S) FIX26 DONE"
