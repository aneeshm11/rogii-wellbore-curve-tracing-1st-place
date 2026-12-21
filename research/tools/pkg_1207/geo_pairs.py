"""Per-pair geometry decomposition on b12 (production pipeline): for every matched pair, where do the points that
miss the 4-px tolerance sit (outside the other curve's depth extent / near miss 4-8 px / mid 8-24 / far > 24), and
what would each class be worth in the official score if repaired (counterfactual F per pair -> window -> well)."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, mt, imio
import stage2
PRED = sys.argv[1] if len(sys.argv) > 1 else "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/workspace/scratch/geo/pairs.parquet"
COL = "s2"; TAU = 0.35
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", COL])
GS = {i: g for i, g in T.groupby("id")}

def _split(c):
    parts, cur = [], []
    for p in c:
        if p is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else: cur.append(p)
    if len(cur) >= 2: parts.append(cur)
    return parts

def f_of(hp, npn, hg, ngn):
    p = hp / max(npn, 1e-9); r = hg / max(ngn, 1e-9)
    return 0.0 if p + r <= 0 else 2 * p * r / (p + r)

def one(wid):
    m = mt.M()
    try:
        gt, zone = imio.load_ann(wid)
        pc = stage2.well_curves(PRED, wid, GS[wid], COL, TAU)
        pc = json.loads(mt.curves_to_json(pc)); pc = [[np.asarray(p, float) for p in _split(c)] for c in pc]
        zone = np.asarray(zone, float)
        G_all, P_all = m._Parts(mt.to_arrays(gt)), m._Parts(mt.to_arrays(pc))
    except Exception as e:
        return [dict(id=wid, err=repr(e))]
    rows = []
    from scipy.optimize import linear_sum_assignment
    for ya, zc in mt.windows(zone):
        G = G_all.window(zc)
        if not G: continue
        P = P_all.window(zc)
        if not P:
            rows.append(dict(id=wid, ya=ya, kind="win", n_g=len(G), n_p=0, pairs=0, missed=len(G), spurious=0)); continue
        F, prec, rec = mt.f_matrix(G, P)
        Ft = F.copy(); Ft[Ft < m.PAIR_F_MIN] = 0.0
        r, c = linear_sum_assignment(-Ft); ok = Ft[r, c] >= m.PAIR_F_MIN
        pairs = int(ok.sum())
        rows.append(dict(id=wid, ya=ya, kind="win", n_g=len(G), n_p=len(P), pairs=pairs, missed=len(G) - pairs, spurious=len(P) - pairs))
        # unmatched annotated curves: best F with any kept prediction (geometry-missed if in [0.2, 0.5))
        mg = set(c[ok].tolist()); mp = set(r[ok].tolist())
        for j in range(len(G)):
            if j not in mg:
                rows.append(dict(id=wid, ya=ya, kind="miss", bestF=float(F[:, j].max()), bestP=float(prec[:, j].max()), bestR=float(rec[:, j].max()), ng=len(G[j].pts)))
        for i in range(len(P)):
            if i not in mp:
                rows.append(dict(id=wid, ya=ya, kind="spur", bestF=float(F[i].max()), bestP=float(prec[i].max()), bestR=float(rec[i].max()), np_=len(P[i].pts)))
        for i, j in zip(r[ok], c[ok]):
            g = G[j].pts; p = P[i].pts
            dg = cKDTree(p).query(g)[0]; dp = cKDTree(g).query(p)[0]
            gy0, gy1 = g[:, 1].min(), g[:, 1].max(); py0, py1 = p[:, 1].min(), p[:, 1].max()
            mg_ = dg > 4.0 + 1e-9; mp_ = dp > 4.0 + 1e-9
            g_ext = mg_ & ((g[:, 1] < py0 - 4) | (g[:, 1] > py1 + 4)); p_ext = mp_ & ((p[:, 1] < gy0 - 4) | (p[:, 1] > gy1 + 4))
            g_near = mg_ & ~g_ext & (dg <= 8); p_near = mp_ & ~p_ext & (dp <= 8)
            g_mid = mg_ & ~g_ext & (dg > 8) & (dg <= 24); p_mid = mp_ & ~p_ext & (dp > 8) & (dp <= 24)
            g_far = mg_ & ~g_ext & (dg > 24); p_far = mp_ & ~p_ext & (dp > 24)
            ng, npn = len(g), len(p); hg, hp = int((~mg_).sum()), int((~mp_).sum())
            f0 = f_of(hp, npn, hg, ngn=ng)
            # counterfactuals
            f_ext = f_of(hp, npn - p_ext.sum(), hg + g_ext.sum(), ng)                     # depth extents made equal
            f_near = f_of(hp + p_near.sum(), npn, hg + g_near.sum(), ng)                    # near misses hit
            f_mid = f_of(hp + p_mid.sum(), npn, hg + g_mid.sum(), ng)
            f_far = f_of(hp + p_far.sum(), npn, hg + g_far.sum(), ng)
            # horizontal runs: share of annotated points on rows where the annotated curve moves mostly sideways
            rows.append(dict(id=wid, ya=ya, kind="pair", F=float(F[i, j]), f0=f0, prec=float(prec[i, j]), rec=float(rec[i, j]), ng=ng, np_=npn,
                             gspan=float(gy1 - gy0), pspan=float(py1 - py0), g_ext=int(g_ext.sum()), p_ext=int(p_ext.sum()), g_near=int(g_near.sum()), p_near=int(p_near.sum()),
                             g_mid=int(g_mid.sum()), p_mid=int(p_mid.sum()), g_far=int(g_far.sum()), p_far=int(p_far.sum()), f_ext=f_ext, f_near=f_near, f_mid=f_mid, f_far=f_far,
                             top_short=float(max(py0 - gy0, 0)), top_long=float(max(gy0 - py0, 0)), bot_short=float(max(gy1 - py1, 0)), bot_long=float(max(py1 - gy1, 0)),
                             gx=float(np.median(g[:, 0])), dmed=float(np.median(dg))))
    return rows

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(GS)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d.columns and d.err.notna().any(): print("errors:", d[d.err.notna()].err.head(5).tolist()); d = d[d.err.isna()]
    d.to_parquet(OUT)
    print(f"{d.id.nunique()} wells, {int((d.kind == 'win').sum())} windows, {int((d.kind == 'pair').sum())} pairs | {time.time() - t0:.0f}s")
