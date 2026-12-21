"""L7 / M5c: share of test wells by how many b12 (held-out, second-stage training) wells share their (mode, width) family."""
import pandas as pd
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); tags["id"] = tags.id.astype(str)
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str}); part = dict(zip(man.id, man.part))
tags["part"] = tags.id.map(part).fillna("test"); tags["m"] = tags["mode"].map({"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"})
b12 = tags[tags.part == "b12"].groupby(["m", "W"]).size(); tr = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])].groupby(["m", "W"]).size()
t = tags[tags.part == "test"].copy(); t["nb12"] = [b12.get((m, w), 0) for m, w in zip(t.m, t.W)]; t["ntr"] = [tr.get((m, w), 0) for m, w in zip(t.m, t.W)]
for lo, hi, lab in ((0, 0, "0 b12 wells"), (1, 2, "1-2"), (3, 9, "3-9"), (10, 10**6, ">=10")):
    s = t[(t.nb12 >= lo) & (t.nb12 <= hi)]; print(f"test wells in families with {lab:12s}: {len(s):4d} ({len(s)/len(t):.3f}); train-unfamiliar (<20 b01-11 wells): {(s.ntr < 20).mean():.3f}")
