"""annotated curves per window and annotated tracks by batch, for comparable scans (annotation only)"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd, json
from multiprocessing import get_context
from lib import data, imio
def one(a):
    w, p, W, m = a
    try: cv, z = imio.load_ann(w)
    except Exception: return None
    z = np.asarray(z, float); c = {}; L = {}
    for i, u in enumerate(cv):
        for q in u:
            q = np.asarray(q, float)
            if len(q) < 2: continue
            for y in range(int(q[:, 1].min() // 1600), int(q[:, 1].max() // 1600) + 1): c.setdefault(y, set()).add(i)
    n = [len(v) for v in c.values()]; return w, p, W, m, float(np.mean(n)) if n else 0., len({(round(a), round(b)) for a, _, b, _ in z}), float(np.sum([(b - a) for a, b in {(round(a), round(b)) for a, _, b, _ in z}]) / W), len(n)
if __name__ == "__main__":
    t = data.wells_table()
    with get_context("fork").Pool(9) as pool: r = [x for x in pool.map(one, [(x.id, x.part, int(x.W), x.mode) for x in t.itertuples()], chunksize=16) if x]
    d = pd.DataFrame(r, columns=["id", "part", "W", "mode", "nc", "ntr", "cov", "nw"]); d.to_parquet("/workspace/scratch/fx/partstat.parquet"); d["wb"] = pd.cut(d.W, [0, 700, 1000, 1200, 1500, 1660, 1750, 2100, 9999]); d["g"] = d.wb.astype(str) + d["mode"].astype(str); e = d.groupby("g").nc.transform("mean"); d["rel"] = d.nc / e.clip(lower=.2); d["relt"] = d.ntr / d.groupby("g").ntr.transform("mean"); d["relc"] = d["cov"] / d.groupby("g")["cov"].transform("mean")
    q = d.groupby("part").agg(wells=("id", "size"), curves=("nc", "mean"), rel=("rel", "mean"), se=("rel", lambda v: v.std() / len(v) ** .5), tracks=("ntr", "mean"), relt=("relt", "mean"), cov=("cov", "mean"), relc=("relc", "mean"), sec=("relc", lambda v: v.std() / len(v) ** .5)); print("per batch: annotated curves per window, relative to scans of the same width and type (1 = average)"); print(q.round(3).to_string()); s = d[(d.W == 1700) & (d["mode"] == "rgb")]; print("1,700 px colour scans only"); print(s.groupby("part").agg(n=("id", "size"), curves=("nc", "mean"), se=("nc", lambda v: v.std() / len(v) ** .5), cov=("cov", "mean")).round(3).T.to_string())
