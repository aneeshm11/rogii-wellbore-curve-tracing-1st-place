"""Ribbon crops of ALL labelled wells for the strand specialist: windows with >= 4 annotated curves, ribbons = >= 3 strands
whose median distance over >= 100 common rows is <= 24 px; region = their extent +- 24 px, at most 352 px wide.
Up to NWIN random windows per well."""
import sys, os
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, mt, store
NWIN = int(os.environ.get("NWIN", 12)); ZOOM = 3

def one(wid):
    out = []
    try:
        ann = data.Ann(wid); zone = np.asarray(ann.zone, float); st = store.open_store(wid); Wd = st.W; st.close()
        wins = [int(ya) for ya, zc in mt.windows(zone)]; rng = np.random.default_rng(7); done = 0
        for wi in rng.permutation(len(wins)):
            ya = wins[wi]
            lohi, z, ids = ann.crop(ya, ya + 1600, 0, Wd, min_rows=4)
            K = len(lohi)
            if K < 4: continue
            lo = lohi[:, :, 0]; hi = lohi[:, :, 1]; pres = hi >= lo; c = (lo + hi) / 2; lab = np.arange(K)
            for i in range(K):
                for j in range(i + 1, K):
                    both = pres[i] & pres[j]
                    if both.sum() >= 100 and np.median(np.abs(c[i, both] - c[j, both])) <= 24:
                        a, b = lab[i], lab[j]; lab[lab == b] = a
            got = False
            for g in np.unique(lab):
                mem = np.flatnonzero(lab == g)
                if len(mem) < 3: continue
                L = float(np.where(pres[mem], lo[mem], 1e9).min()) - 24; R = float(np.where(pres[mem], hi[mem], -1e9).max()) + 24
                x0 = int(np.floor(L)); x1 = int(np.ceil(R))
                if x1 - x0 > 352 or x1 - x0 < 40: continue
                out.append(dict(id=wid, ya=ya, x0=x0, x1=x1, strands=len(mem), W=ZOOM * (x1 - x0))); got = True
            done += 1
            if done >= NWIN: break
    except Exception as e:
        out.append(dict(id=wid, ya=-1, x0=0, x1=0, strands=0, W=0))
    return out

if __name__ == "__main__":
    w = data.wells_table(); ids = w[w["mode"].isin(["rgb", "rgba", "pal", "gray", "bw"])].id.tolist()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    d = pd.DataFrame([r for rr in res for r in rr]); nerr = int((d.ya < 0).sum()); d = d[d.ya >= 0].reset_index(drop=True)
    d = d.merge(w[["id", "part", "mode"]], on="id", how="left")
    d.to_parquet("/workspace/scratch/bundle/ribbon_table_all.parquet")
    print(len(d), "ribbon crops in", d.id.nunique(), "wells | errors", nerr, "| by part: b12", int((d.part == "b12").sum()), "others", int((d.part != "b12").sum()), "| by mode", d["mode"].value_counts().to_dict(),
          "| strands median", d.strands.median(), "| zoomed width quantiles 50/90/max", np.quantile(d.W, [.5, .9, 1.0]).tolist())
