"""repeated tracks found through the traced curves: pairs of kept curves of one window with the same shape at a constant sideways offset; offset constant over the well -> candidate for a scan that shows a track twice.   curverep.py"""
import sys, os, json; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import infer, data
B = "/workspace/scratch/repro_run/final_s95b/tmp"; T = data.test_table().set_index("id"); FL = set(open(f"{B}/dup/wells_test_all.txt").read().split())
def one(a):
    wid, g = a; d = f"{B}/fs/{'s24p' if T['mode'][wid] == 'bw' else 's52p'}/mtest/d"; m = {(int(x), int(y)): z for x, y, z in zip(g.ya, g.k, g.f)}; O = []; nw = 0
    for w in infer.load_dump(f"{d}/{wid}.npz"):
        ks = [k for k in range(len(w["prob"])) if m.get((int(w["ya"]), k), 0) >= .3]; nw += 1; C = {}
        for k in ks:
            lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); c = np.where(lo >= 0, lo + hi + .5, np.nan)
            if np.isfinite(c).sum() >= 250: C[k] = c
        ks = sorted(C, key=lambda k: np.nanmedian(C[k])); best = None
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                e = C[ks[j]] - C[ks[i]]; ok = np.isfinite(e)
                if ok.sum() < 250: continue
                o = np.median(e[ok]); sd = min(np.nanstd(C[ks[i]]), np.nanstd(C[ks[j]]))
                if o < 80 or sd < 6: continue
                r = np.mean(np.abs(e[ok] - o) <= 3.0)
                if r >= .7 and (best is None or r > best[1]): best = (o, r)
        if best: O.append(best[0])
    if not O: return wid, nw, 0, 0., 0.
    O = np.array(O); md = np.median(O); return wid, nw, len(O), float(md), float(np.mean(np.abs(O - md) <= 4))
if __name__ == "__main__":
    t = pd.concat([pd.read_parquet(f"{B}/fs/s52p/mtest/d/fusedf.parquet", columns=["id", "ya", "k", "f"]).pipe(lambda q: q[q.id.map(T["mode"]) != "bw"]), pd.read_parquet(f"{B}/fs/s24p/mtest/d/fusedf.parquet", columns=["id", "ya", "k", "f"]).pipe(lambda q: q[q.id.map(T["mode"]) == "bw"])])
    with get_context("fork").Pool(8) as pool: r = pool.map(one, list(t.groupby("id")), chunksize=2)
    d = pd.DataFrame(r, columns=["id", "nw", "hits", "offset", "constant"]).set_index("id"); d["share"] = d.hits / d.nw; d["flagged"] = d.index.isin(FL); d["W"] = T.W; d["mode"] = T["mode"]; d.to_parquet("/workspace/scratch/fx/curverep.parquet"); q = d[(d.share >= .15) & (d.constant >= .5)]; print("flagged scans found again:", int(q.flagged.sum()), "of", len(FL)); print(q[~q.flagged].sort_values("share", ascending=False).round(2).to_string())
