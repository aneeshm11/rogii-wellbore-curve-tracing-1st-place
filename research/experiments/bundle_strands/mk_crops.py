"""Crop list for the ribbon zoom test: held-out windows with >= 6 annotated curves, ribbons = >= 4 strands whose median
distance is <= 24 px, region = their extent +- 24 px, at most 330 px wide; up to 3 windows per well."""
import sys, json
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, mt, store

def one(wid):
    out = []
    try:
        ann = data.Ann(wid); zone = np.asarray(ann.zone, float); st = store.open_store(wid); Wd = st.W; st.close()
        wins = [int(ya) for ya, zc in mt.windows(zone)]; rng = np.random.default_rng(3); done = 0
        for wi in rng.permutation(len(wins)):
            ya = wins[wi]
            lohi, z, ids = ann.crop(ya, ya + 1600, 0, Wd, min_rows=4)
            K = len(lohi)
            if K < 6: continue
            lo = lohi[:, :, 0]; hi = lohi[:, :, 1]; pres = hi >= lo; c = (lo + hi) / 2; lab = np.arange(K)
            for i in range(K):
                for j in range(i + 1, K):
                    both = pres[i] & pres[j]
                    if both.sum() >= 100 and np.median(np.abs(c[i, both] - c[j, both])) <= 24:
                        a, b = lab[i], lab[j]; lab[lab == b] = a
            got = False
            for g in np.unique(lab):
                mem = np.flatnonzero(lab == g)
                if len(mem) < 4: continue
                L = float(np.where(pres[mem], lo[mem], 1e9).min()) - 24; R = float(np.where(pres[mem], hi[mem], -1e9).max()) + 24
                x0 = int(max(0, np.floor(L))); x1 = int(min(Wd, np.ceil(R)))
                if x1 - x0 > 330 or x1 - x0 < 40: continue
                out.append(dict(id=wid, ya=ya, x0=x0, x1=x1, strands=len(mem), gids=[int(ids[m]) for m in mem])); got = True
            if got: done += 1
            if done >= 3: break
    except Exception as e:
        out.append(dict(id=wid, ya=-1, x0=0, x1=0, strands=0, gids=[], err=repr(e)[:100]))
    return out

if __name__ == "__main__":
    w = data.wells_table(); ids = w[(w.part == "b12") & (w["mode"].isin(["rgb", "rgba", "pal"]))].id.tolist()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d = d[d.ya >= 0].reset_index(drop=True)
    d.to_parquet("/workspace/scratch/bundle/crops.parquet")
    print(len(d), "ribbon crops in", d.id.nunique(), "wells | strands per ribbon: median", d.strands.median(), "| width median", (d.x1 - d.x0).median())
