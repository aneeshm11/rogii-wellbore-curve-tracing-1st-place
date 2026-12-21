"""CPU: a view of several dumps as one folder (symlinks) with one candidate table, restricted to a list of wells.
  python tools/mkview.py <out_dir> <wells spec | - > <dump_dir> [<dump_dir> ...]      (spec as in mkrun: bench:0:2, val_all, ...)
Used to score a first-stage experiment on the bench (b12 + part of a fold's out-of-fold wells) with one cross-fitted
second stage over all of them."""
import os, sys, shutil
import pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
out, spec, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
keep = None
if spec != "-":
    import mkrun
    keep = set()
    for sp in spec.split("+"):
        keep |= {a for a, _, _ in mkrun.val_wells(sp)}
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(out); os.makedirs(out + "/emb"); os.makedirs(out + "/rowp")
tabs = []; n = 0
for d in dirs:
    t = pd.read_parquet(f"{d}/cands.parquet")
    ids = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz") and ".part" not in f)
    ids = [i for i in ids if keep is None or i in keep]
    for i in ids:
        os.symlink(f"{d}/{i}.npz", f"{out}/{i}.npz")
        for sub in ("emb", "rowp"):
            if os.path.exists(f"{d}/{sub}/{i}.npy"):
                os.symlink(f"{d}/{sub}/{i}.npy", f"{out}/{sub}/{i}.npy")
    tabs.append(t[t.id.isin(set(ids))]); n += len(ids)
pd.concat(tabs, ignore_index=True).to_parquet(f"{out}/cands.parquet")
print(f"{out}: {n} wells from {len(dirs)} dumps, {sum(len(t) for t in tabs)} candidates")
