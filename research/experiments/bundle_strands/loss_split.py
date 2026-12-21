"""Where do kept candidates inside bundle regions lose F?  One-to-one pairs (row-wise, 4 px) of the KEPT candidates
(second-stage score >= 0.35) with the annotated strands of each predicted bundle region; the unmatched length of each
pair is split into EXTENT (the other side is absent on that row: beyond its ends or inside one of its gaps) and
POSITION (both present, more than 4 px apart).
  python loss_split.py <merged val dir with cands_s2.parquet> <inside flags parquet> <tag>"""
import sys, os
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from lib import infer, data
M, FL, TAG = sys.argv[1:4]
T = pd.read_parquet(M + '/cands_s2.parquet')[['id', 'ya', 'k', 's2', 'counted']]; F_ = pd.read_parquet(FL)
T = T.merge(F_, on=['id', 'ya', 'k'], how='inner'); T = T[T.inside & (T.s2 >= 0.35)]
G = {i: g for i, g in T.groupby('id')}
def one(wid):
    out = []
    try:
        t = G[wid]; ann = data.Ann(wid); D = {w['ya']: w for w in infer.load_dump(f'{M}/{wid}.npz')}
        for (ya, reg), q in t.groupby(['ya', 'reg']):
            w = D[int(ya)]
            if w['lo'].shape[1] != 800: continue
            ks = q.k.values; lo = w['lo'][ks].astype(np.float32); hi = w['hi'][ks].astype(np.float32); pp = lo >= 0; px = lo + hi + 0.5
            if pp.sum() == 0: continue
            x0 = float(np.where(pp, 2 * lo, 1e9).min()) - 12; x1 = float(np.where(pp, 2 * hi + 1, -1e9).max()) + 12
            lohi, z, ids = ann.crop(int(ya), int(ya) + 1600, 0, 100000, min_rows=4)
            if len(lohi) == 0: continue
            glo = lohi[:, 0:1600:2, 0]; ghi = lohi[:, 0:1600:2, 1]; gp = ghi >= glo; gx = (glo + ghi) / 2.0
            gin = gp & (gx >= x0) & (gx <= x1); gs = np.flatnonzero(gin.sum(1) >= 0.8 * np.maximum(1, gp.sum(1)))
            if len(gs) == 0: continue
            gx = gx[gs]; gp = gp[gs]; n, m = len(ks), len(gs)
            hit = np.zeros((n, m)); 
            for i in range(n): hit[i] = ((np.abs(px[i][None] - gx) <= 4.0) & pp[i][None] & gp).sum(1)
            P = hit / np.maximum(1, pp.sum(1))[:, None]; Rr = hit / np.maximum(1, gp.sum(1))[None]; Fm = np.where(P + Rr > 0, 2 * P * Rr / np.maximum(P + Rr, 1e-9), 0)
            Ft = np.where(Fm >= 0.5, Fm, 0); r, c = linear_sum_assignment(-Ft)
            for i, j in zip(r, c):
                if Ft[i, j] < 0.5: continue
                h = (np.abs(px[i] - gx[j]) <= 4.0) & pp[i] & gp[j]
                gr = np.flatnonzero(gp[j]); pr = np.flatnonzero(pp[i]); rows = np.arange(800)
                g_span = (rows >= gr[0]) & (rows <= gr[-1]); p_span = (rows >= pr[0]) & (rows <= pr[-1])
                pf = pp[i] & ~h                                        # predicted rows that are not matched
                gm = gp[j] & ~h                                        # annotated rows that are not matched
                out.append(dict(id=wid, ya=int(ya), F=float(Fm[i, j]), np_=int(pp[i].sum()), ng=int(gp[j].sum()), hit=int(h.sum()),
                                p_beyond=int((pf & ~g_span).sum()), p_gap=int((pf & g_span & ~gp[j]).sum()), p_far=int((pf & gp[j]).sum()),
                                g_beyond=int((gm & ~p_span).sum()), g_gap=int((gm & p_span & ~pp[i]).sum()), g_far=int((gm & pp[i]).sum())))
            out.append(dict(id=wid, ya=int(ya), F=np.nan, np_=0, ng=0, hit=0, p_beyond=0, p_gap=0, p_far=0, g_beyond=0, g_gap=0, g_far=0, n_pred=n, n_gt=m, n_pair=int((Ft[r, c] >= 0.5).sum())))
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:150]))
    return out
if __name__ == '__main__':
    with get_context('fork').Pool(8) as pool:
        res = pool.map(one, list(G.keys()), chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet(f'/workspace/scratch/bundle/loss_split_{TAG}.parquet')
    if 'err' in d.columns and d.err.notna().any(): print('errors', int(d.err.notna().sum()), d.err.dropna().head(1).tolist()); d = d[d.ya >= 0]
    s = d[d.n_pred.notna()] if 'n_pred' in d.columns else d.iloc[:0]; p = d[d.F.notna()]
    print(f"[{TAG}] regions {len(s)} in {s.id.nunique()} wells | kept candidates {int(s.n_pred.sum())} | annotated strands {int(s.n_gt.sum())} | pairs {int(s.n_pair.sum())} ({s.n_pair.sum() / s.n_gt.sum():.3f} of strands, {s.n_pair.sum() / s.n_pred.sum():.3f} of kept)")
    NP = p.np_.sum(); NG = p.ng.sum()
    print(f"pairs: mean F {p.F.mean():.4f} | precision {p.hit.sum() / NP:.4f} | recall {p.hit.sum() / NG:.4f}")
    print(f"unmatched PREDICTED rows ({(NP - p.hit.sum()) / NP:.4f} of predicted): beyond the annotation's ends {p.p_beyond.sum() / NP:.4f} | inside a gap of the annotation {p.p_gap.sum() / NP:.4f} | annotation present but > 4 px away {p.p_far.sum() / NP:.4f}")
    print(f"unmatched ANNOTATED rows ({(NG - p.hit.sum()) / NG:.4f} of annotated): beyond the prediction's ends {p.g_beyond.sum() / NG:.4f} | inside a gap of the prediction {p.g_gap.sum() / NG:.4f} | prediction present but > 4 px away {p.g_far.sum() / NG:.4f}")
