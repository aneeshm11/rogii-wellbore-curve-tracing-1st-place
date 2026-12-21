"""Which annotated curves get no usable candidate (best F < 0.5 over ALL candidates with prob >= 0.05)?"""
import os, sys, numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, data, imio
import stage2
PRED = sys.argv[1]

def one(wid):
    curves, zone = imio.load_ann(wid); m = mt.M(); zone = np.asarray(zone, float)
    G_all = m._Parts(mt.to_arrays(curves)); rows = []
    wmap = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
    W = max(float(zone[:, 2].max()), 1.0)
    for ya, zc in mt.windows(zone):
        G = G_all.window(zc); w = wmap.get(int(ya))
        if not G: continue
        cands = infer.window_curves(w, tau=0.05, use_mult=False, **stage2.DEC) if w is not None else []
        P = m._Parts(mt.to_arrays([p for s, p in cands])).window(zc) if cands else []
        if P:
            F, prec, rec = mt.f_matrix(G, P)
        for j, g in enumerate(G):
            pts = g.pts
            best = float(F[:, j].max()) if P else 0.0
            bi = int(F[:, j].argmax()) if P else -1
            yy = pts[:, 1]; xx = pts[:, 0]
            nrow = len(np.unique(np.round(yy)))
            rows.append(dict(id=wid, ya=ya, n_g=len(G), bestF=best, bprec=float(prec[bi, j]) if P else 0.0, brec=float(rec[bi, j]) if P else 0.0,
                             length=len(pts), rows=nrow, yspan=float(yy.max() - yy.min()), xstd=float(xx.std()), xspan=float(xx.max() - xx.min()),
                             travel=len(pts) / max(1.0, nrow), edge=float(min(xx.min(), W - xx.max())), n_cand=len(P)))
    return rows

if __name__ == "__main__":
    wells = data.wells_table()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz"))
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]).merge(wells[["id", "mode"]], on="id")
    d.to_parquet(f"{PRED}/uncovered.parquet")
    d["unc"] = d.bestF < 0.5
    pd.set_option("display.width", 230)
    print(f"annotated curve-windows {len(d)} | uncovered {d.unc.mean():.4f} | partial (0.2 <= bestF < 0.5) {((d.bestF >= 0.2) & d.unc).mean():.4f} | nothing (< 0.2) {(d.bestF < 0.2).mean():.4f}")
    def prof(g): return pd.Series(dict(n=len(g), length=g.length.median(), yspan=g.yspan.median(), xstd=g.xstd.median(), travel=g.travel.median(), short=(g.yspan < 400).mean(),
                                      straight=(g.xstd < 3).mean(), spiky=(g.travel > 3).mean(), bprec=g.bprec.mean(), brec=g.brec.mean(), wells=g.id.nunique()))
    print(d.groupby("unc").apply(prof, include_groups=False).round(2).to_string())
    print("\nuncovered share by curve type:")
    d["type"] = np.where(d.yspan < 400, "short (<400 rows in window)", np.where(d.xstd < 3, "straight line", np.where(d.travel > 3, "spiky (travel > 3 px/row)", "ordinary")))
    print(d.groupby("type").agg(n=("unc", "size"), uncovered=("unc", "mean")).round(3).to_string())
    print("\nby mode:"); print(d.groupby("mode").agg(n=("unc", "size"), uncovered=("unc", "mean")).round(3).to_string())
    u = d[d.unc].groupby("id").size().sort_values(ascending=False)
    print("\nuncovered curve-windows are concentrated in wells: top 10 wells hold %.2f of them" % (u.head(10).sum() / max(1, u.sum())), u.head(10).to_dict())
    print("partial coverage: precision %.2f recall %.2f of the best candidate (uncovered with bestF >= 0.2)" % (d[d.unc & (d.bestF >= 0.2)].bprec.mean(), d[d.unc & (d.bestF >= 0.2)].brec.mean()))
