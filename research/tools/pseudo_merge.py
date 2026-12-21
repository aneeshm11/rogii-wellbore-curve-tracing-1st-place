"""CPU: join pseudo-annotation folders (held-out wells from out-of-fold scores, test wells) into one training set.
  bash cpu.sh 2 tools/pseudo_merge.py <out_dir> <name=dir> [<name=dir> ...]"""
import os, sys, shutil
import pandas as pd
out = sys.argv[1]
shutil.rmtree(out, ignore_errors=True); os.makedirs(out + "/npz")
parts = []
for a in sys.argv[2:]:
    name, d = a.split("=", 1)
    w = pd.read_parquet(d + "/wells.parquet"); w["src"] = name
    for i in w.id:
        shutil.copyfile(f"{d}/npz/{i}.npz", f"{out}/npz/{i}.npz")
    parts.append(w)
w = pd.concat(parts, ignore_index=True)
assert w.id.is_unique
w.to_parquet(out + "/wells.parquet")
ok = w[w.clean_frac >= 0.5]
print(f"pseudo set {out}: {len(w)} wells | by source {w.src.value_counts().to_dict()} | clean_frac >= 0.5: {len(ok)} {ok['mode'].value_counts().to_dict()}")
