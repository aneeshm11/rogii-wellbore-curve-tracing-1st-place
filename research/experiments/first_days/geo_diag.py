"""Why is F < 1 on matched pairs? For every matched pair: split the unmatched predicted length and the unmatched
annotated length by cause.
  pred points with no annotated point within 4 px:  rows where the annotated curve is absent (gap / curve ended / other section)
                                                     vs rows where it exists (the prediction is somewhere else)
  annotated points with no predicted point within 4 px: on horizontal travel (>= 12 px between consecutive rows: spikes, wraps)
                                                     vs on ordinary rows where the prediction is absent / elsewhere"""
import os, sys, numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, data, imio
import stage2
PRED = sys.argv[1]; TAU = 0.5

def one(wid):
    curves, zone = imio.load_ann(wid); m = mt.M(); zone = np.asarray(zone, float)
    G_all = m._Parts(mt.to_arrays(curves)); rows = []
    wmap = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
    for ya, zc in mt.windows(zone):
        G = G_all.window(zc); w = wmap.get(int(ya))
        if not G or w is None: continue
        P = m._Parts(mt.to_arrays([p for s, p in infer.window_curves(w, tau=TAU, use_mult=False, **stage2.DEC)])).window(zc)
        if not P: continue
        F, prec, rec = mt.f_matrix(G, P); Ft = np.where(F >= 0.5, F, 0)
        r, c = linear_sum_assignment(-Ft)
        for i, j in zip(r, c):
            if Ft[i, j] < 0.5: continue
            p = P[i].pts; g = G[j].pts
            dp, _ = cKDTree(g).query(p, distance_upper_bound=4.0 + 1e-9); dg, _ = cKDTree(p).query(g, distance_upper_bound=4.0 + 1e-9)
            pun = ~np.isfinite(dp); gun = ~np.isfinite(dg)
            grow = np.zeros(1700, bool); gy = np.clip((g[:, 1] - ya).astype(int), 0, 1699); grow[gy] = True
            py = np.clip((p[:, 1] - ya).astype(int), 0, 1699)
            p_absent = pun & ~grow[py]                                  # predicted where the annotated curve has no row at all
            prow = np.zeros(1700, bool); prow[py] = True
            # horizontal travel on the annotated curve: points whose row holds a long run of annotated points
            cnt = np.bincount(gy, minlength=1700); g_h = cnt[gy] >= 12
            rows.append(dict(id=wid, ya=ya, F=F[i, j], prec=prec[i, j], rec=rec[i, j], np=len(p), ng=len(g),
                             p_un=int(pun.sum()), p_un_absent=int(p_absent.sum()), g_un=int(gun.sum()), g_un_h=int((gun & g_h).sum()),
                             g_un_norow=int((gun & ~prow[gy] & ~g_h).sum()), g_h=int(g_h.sum())))
    return rows

if __name__ == "__main__":
    wells = data.wells_table()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz"))
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]).merge(wells[["id", "mode"]], on="id")
    d.to_parquet(f"{PRED}/geo_diag.parquet")
    def summ(g):
        return pd.Series(dict(pairs=len(g), meanF=g.F.mean(), prec=g.prec.mean(), rec=g.rec.mean(), lowF=(g.F < 0.85).mean(),
                              pred_unmatched=g.p_un.sum() / g.np.sum(), of_which_gt_absent=g.p_un_absent.sum() / max(1, g.p_un.sum()),
                              gt_unmatched=g.g_un.sum() / g.ng.sum(), of_which_horizontal=g.g_un_h.sum() / max(1, g.g_un.sum()),
                              of_which_no_pred_row=g.g_un_norow.sum() / max(1, g.g_un.sum()), gt_horizontal_share=g.g_h.sum() / g.ng.sum(),
                              horiz_recall=1 - g.g_un_h.sum() / max(1, g.g_h.sum())))
    pd.set_option("display.width", 250)
    print(pd.concat([d.groupby("mode").apply(summ, include_groups=False), summ(d).to_frame("ALL").T]).round(3).to_string())
