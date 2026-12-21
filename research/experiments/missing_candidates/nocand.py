"""Why does an annotated curve-window have no candidate (F >= 0.5)?  Reference merged dump, b12, by scan type.
For every annotated curve-window: best F / precision / recall over all candidates (floor 0.05), share of its points within
4 px of ANY candidate, share of its points with ink within 3 px (and the same for the curve shifted by 15 px = chance level)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data, store
import stage2
PRED = sys.argv[1]; TAB = sys.argv[2]; COL = sys.argv[3]; TAU = float(sys.argv[4]); OUT = sys.argv[5]


def ink_share(st, pts, dx=0):
    """share of points with a non-paper pixel within +-3 px horizontally (point shifted by dx)."""
    if len(pts) == 0: return np.nan
    y0 = int(max(0, np.floor(pts[:, 1].min()))); y1 = int(min(st.H, np.ceil(pts[:, 1].max()) + 1))
    x0 = int(max(0, np.floor(pts[:, 0].min()) - 20)); x1 = int(min(st.W, np.ceil(pts[:, 0].max()) + 21))
    if y1 <= y0 or x1 <= x0: return np.nan
    img = st.crop(y0, y1, x0, x1)
    mn = img[..., :3].min(-1).astype(np.int16)                       # dark or saturated = low minimum channel
    bg = np.median(mn)                                               # paper level of this patch
    ink = mn < min(bg - 50, 170)
    yy = np.clip(np.rint(pts[:, 1]).astype(int) - y0, 0, ink.shape[0] - 1); xx = np.rint(pts[:, 0]).astype(int) - x0 + dx
    hit = np.zeros(len(pts), bool)
    for d in range(-3, 4):
        hit |= ink[yy, np.clip(xx + d, 0, ink.shape[1] - 1)]
    return float(hit.mean())


def one(a):
    wid, g = a
    try:
        m = mt.M()
        ws = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        G_all = m._Parts(mt.to_arrays(curves))
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()}
        rows = []
        with store.open_store(wid) as st:
            for ya, zc in mt.windows(zone):
                ya = int(ya); G = G_all.window(zc)
                if not G: continue
                w = ws.get(ya); P = []; keep = []; pr = []
                if w is not None:
                    for k in range(len(w["prob"])):
                        parts = stage2.decode(w, k)
                        arr = mt.to_arrays([parts]) if parts else None
                        if not arr: continue
                        c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                        if c is not None:
                            P.append(c); keep.append(km.get((ya, k), 0.0) >= TAU); pr.append(float(w["prob"][k]))
                keep = np.array(keep, bool); pr = np.array(pr)
                if P:
                    F, prec, rec = mt.f_matrix(P, G) if False else mt.f_matrix(G, P)
                    allp = np.concatenate([p.pts for p in P]); tree = cKDTree(allp)
                    tk = cKDTree(np.concatenate([p.pts for p, kk in zip(P, keep) if kk])) if keep.any() else None
                for j, gcur in enumerate(G):
                    gp = gcur.pts; glen = len(gp)
                    if P:
                        # f_matrix orientation: rows = first argument?  take the axis whose length equals len(G)
                        Fj = F[:, j] if F.shape == (len(P), len(G)) else F[j]
                        Pj = prec[:, j] if F.shape == (len(P), len(G)) else prec[j]
                        Rj = rec[:, j] if F.shape == (len(P), len(G)) else rec[j]
                        b = int(np.argmax(Fj)); bk = int(np.argmax(np.where(keep, Fj, -1))) if keep.any() else -1
                        cov = float((tree.query(gp, distance_upper_bound=4.0)[0] < np.inf).mean())
                        covk = float((tk.query(gp, distance_upper_bound=4.0)[0] < np.inf).mean()) if tk is not None else 0.0
                        row = dict(bestF=float(Fj[b]), bprec=float(Pj[b]), brec=float(Rj[b]), bprob=float(pr[b]), bkept=bool(keep[b]),
                                   bestFk=float(Fj[bk]) if bk >= 0 else 0.0, cov=cov, covk=covk, ncand=len(P), nkept=int(keep.sum()))
                    else:
                        row = dict(bestF=0.0, bprec=0.0, brec=0.0, bprob=0.0, bkept=False, bestFk=0.0, cov=0.0, covk=0.0, ncand=0, nkept=0)
                    row.update(id=wid, ya=ya, j=j, glen=glen, n_g=len(G), ink=ink_share(st, gp), ink_shift=ink_share(st, gp, dx=15),
                               gx=float(gp[:, 0].mean()), gxstd=float(gp[:, 0].std()))
                    rows.append(row)
        return wid, rows, None
    except Exception:
        import traceback
        return wid, [], traceback.format_exc()[-600:]


if __name__ == "__main__":
    t0 = time.time()
    tab = pd.read_parquet(TAB, columns=["id", "ya", "k", COL])
    W = data.wells_table().set_index("id")
    want = sys.argv[6] if len(sys.argv) > 6 else "all"
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    if want != "all":
        ids = [i for i in ids if W.loc[i, "mode"] in want.split(",")]
    gs = {i: g for i, g in tab.groupby("id")}
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, [(i, gs.get(i, tab.iloc[:0])) for i in ids], chunksize=1)
    bad = [r for r in res if r[2]]
    if bad: print("ERRORS", len(bad), bad[0][2])
    df = pd.DataFrame([x for r in res for x in r[1]]); df["mode"] = W.loc[df.id, "mode"].values; df["W"] = W.loc[df.id, "W"].values
    df.to_parquet(OUT); print(f"{len(ids)} wells, {len(df)} annotated curve-windows -> {OUT} | {time.time() - t0:.0f}s")
