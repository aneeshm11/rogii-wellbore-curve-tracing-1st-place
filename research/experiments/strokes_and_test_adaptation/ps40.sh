#!/usr/bin/env bash
# Round-2 pseudo-labels (12-13): from the 5-member test-focused fusion s40_tfocus for rgb / rgba / pal / gray wells, from s24 for 1-bit
# wells (the round cost ~1.2 pt on 1-bit held-out wells); carve (hard wells), hi 0.6 / lo 0.2; test wells tagged 'ptest', b12 'pval'.
set -uo pipefail
W=/workspace/rogii/work; cd $W; PS=$W/pseudo; Z=/workspace/scratch/fs/s40_tfocus
say() { echo "$(date -u +%H:%M:%S) $*"; }
FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$W/logs/ps40_fusewrite.log bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d '{"fused":[2,1,1,1,1]}'
[ -e $Z/mval/d/fused.parquet ] || { say "no held-out fused table"; exit 1; }
K='{"col":"f","table":"fused.parquet","hi":0.6,"lo":0.2,"carve":true}'; KT='{"col":"f","table":"fusedf.parquet","hi":0.6,"lo":0.2,"carve":true}'
LOG=$W/logs/ps40_val.log bash cpu.sh 8 tools/make_pseudo.py $Z/mval/d $PS/s40p_val "$K" &
LOG=$W/logs/ps40_test.log bash cpu.sh 8 tools/make_pseudo.py $Z/mtest/d $PS/s40p_test "$KT" &
wait
bash cpu.sh 2 tools/pseudo_merge.py $PS/s40_carve_raw val=$PS/s40p_val test=$PS/s40p_test > $W/logs/ps40_merge.log 2>&1
/workspace/env/bin/python -I - <<'PY'
import os, shutil, numpy as np, pandas as pd
PS = "/workspace/rogii/work/pseudo"
a = pd.read_parquet(f"{PS}/s40_carve_raw/wells.parquet"); b = pd.read_parquet(f"{PS}/s24_carve/wells.parquet")
out = f"{PS}/s40_carve_pm"; shutil.rmtree(out, ignore_errors=True); os.makedirs(f"{out}/npz")
keep_a = a[a["mode"] != "bw"]; keep_b = b[(b["mode"] == "bw") & ~b.id.isin(keep_a.id)]
for src, t in ((f"{PS}/s40_carve_raw", keep_a), (f"{PS}/s24_carve", keep_b)):
    for i in t.id:
        os.symlink(f"{src}/npz/{i}.npz", f"{out}/npz/{i}.npz")
w = pd.concat([keep_a, keep_b], ignore_index=True)
w["part"] = np.where(w.src == "test", "ptest", "pval")
w.to_parquet(f"{out}/wells.parquet")
print("s40_carve_pm:", len(w), "wells |", w.groupby(["src", "mode"]).size().to_dict(), "| clean>=0.2", int((w.clean_frac >= 0.2).sum()))
PY
say "PS40 DONE"
