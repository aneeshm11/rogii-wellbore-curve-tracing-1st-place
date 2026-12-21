"""Strands inside substituted regions, before / after, against the annotation (row-wise F at 4 px, one-to-one).
  python sub_check.py <base pred dir> <substituted pred dir> <regions.parquet> [prob min 0.25]"""
import sys; sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from lib import infer, data
from scipy.optimize import linear_sum_assignment
BASE, SUB, REG = sys.argv[1:4]; PM = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
reg = pd.read_parquet(REG); reg = reg[reg.ok] if 'ok' in reg.columns else reg
def fmat(px, pp, gx, gp):
    n, m = len(px), len(gx); F = np.zeros((n, m))
    for i in range(n):
        d = np.abs(px[i][None] - gx) <= 4.0; both = pp[i][None] & gp; hit = (d & both).sum(1).astype(float)
        P = hit / max(1, pp[i].sum()); Rr = hit / np.maximum(1, gp.sum(1)); F[i] = np.where(P + Rr > 0, 2 * P * Rr / np.maximum(P + Rr, 1e-9), 0.0)
    return F
rows = []
for wid in reg.id.unique():
    ann = data.Ann(wid); A = {w['ya']: w for w in infer.load_dump(f'{BASE}/{wid}.npz')}; Bd = {w['ya']: w for w in infer.load_dump(f'{SUB}/{wid}.npz')}
    for ya, g in reg[reg.id == wid].groupby('ya'):
        if A[int(ya)]['lo'].shape[1] != 800 and len(A[int(ya)]['prob']): continue
        lohi, z, ids = ann.crop(int(ya), int(ya) + 1600, 0, 100000, min_rows=4)
        if len(lohi) == 0: continue
        glo = lohi[:, 0:1600:2, 0]; ghi = lohi[:, 0:1600:2, 1]; gp = ghi >= glo; gx = (glo + ghi) / 2.0
        for r in g.itertuples():
            gin = gp & (gx >= r.x0) & (gx <= r.x1); gs = np.flatnonzero(gin.sum(1) >= 0.8 * np.maximum(1, gp.sum(1)))
            if len(gs) < 2: continue
            rec = dict(id=wid, ya=int(ya), x0=int(r.x0), strands=len(gs))
            for key, D in (('base', A), ('sub', Bd)):
                w = D[int(ya)]; lo = w['lo'].astype(np.float32); hi = w['hi'].astype(np.float32); pp = lo >= 0; px = lo + hi + 0.5
                inx = pp & (px >= r.x0) & (px <= r.x1); keep = (inx.sum(1) >= 0.8 * np.maximum(1, pp.sum(1))) & (pp.sum(1) >= 50) & (w['prob'] >= PM)
                F = fmat(px[keep], pp[keep], gx[gs], gp[gs]); Ft = np.where(F >= 0.5, F, 0.0); a = 0; b = 0.0
                if F.size:
                    rr, cc = linear_sum_assignment(-Ft); ok = Ft[rr, cc] >= 0.5; a = int(ok.sum()); b = float(Ft[rr, cc][ok].sum())
                rec.update({f'{key}_n': int(keep.sum()), f'{key}_pairs': a, f'{key}_sumF': b, f'{key}_best': float(F.max(0).mean()) if F.size else 0.0})
            rows.append(rec)
d = pd.DataFrame(rows); print(f'{len(d)} annotated regions in {d.id.nunique()} wells, {int(d.strands.sum())} annotated strands | candidates with prob >= {PM}')
for k in ('base', 'sub'):
    print(f"{k:5s}: candidates/region {d[k + '_n'].mean():5.1f} | strands paired {d[k + '_pairs'].sum() / d.strands.sum():.3f} | mean F of pairs {d[k + '_sumF'].sum() / max(1, d[k + '_pairs'].sum()):.4f} | sum F / strands {d[k + '_sumF'].sum() / d.strands.sum():.4f} | best-F per strand {np.average(d[k + '_best'], weights=d.strands):.4f} | spurious/region {(d[k + '_n'] - d[k + '_pairs']).mean():.2f}")
df = d.sub_sumF / d.strands - d.base_sumF / d.strands; print(f'paired per region (sum F / strands): {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f} | better {int((df > 0.01).sum())} worse {int((df < -0.01).sum())}')
print(d.groupby('id').apply(lambda q: pd.Series(dict(regions=len(q), strands=q.strands.sum(), base=q.base_sumF.sum() / q.strands.sum(), sub=q.sub_sumF.sum() / q.strands.sum()))).round(4).to_string())
