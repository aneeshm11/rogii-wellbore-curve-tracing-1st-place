"""Colour strands + unfiltered strands, ONE-TO-ONE replacement: every unfiltered strand that pairs with a colour strand
(row-wise agreement within TOL px, F >= FMIN, Hungarian) is replaced by it; unfiltered strands without a partner stay
(strands the colour pass missed, coincident twins); colour strands without a partner stay too.
Read on the annotated held-out crops: strands paired / mean F of pairs / sum F per strand, candidates with prob >= PMIN.
  python union_test.py <colour dir> <unfiltered dir> <crops parquet>"""
import os, sys
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from lib import data, infer
CD, UD, CR = sys.argv[1:4]; C = pd.read_parquet(CR); PMIN = float(os.environ.get('PMIN', 0.3)); TOL = float(os.environ.get('TOL', 3.0)); FMIN = float(os.environ.get('FMIN', 0.5))
BASE = '/workspace/rogii/work/runs/d10_cst/pred_fvall'
def fm(px, pp, gx, gp, tol=4.0):
    n, m = len(px), len(gx); F = np.zeros((n, m))
    for i in range(n):
        hit = ((np.abs(px[i][None] - gx) <= tol) & pp[i][None] & gp).sum(1).astype(float)
        P = hit / max(1, pp[i].sum()); R = hit / np.maximum(1, gp.sum(1)); F[i] = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-9), 0)
    return F
def load(d, r):
    f = f'{d}/{r.id}/{int(r.ya)}_{int(r.x0)}_{int(r.x1)}.npz'
    if not os.path.exists(f): f = f'{d}/{r.id}/{int(r.ya)}_{int(r.x0)}.npz'
    if not os.path.exists(f): return None
    z = np.load(f)
    if 'lo' not in z.files: return None
    lo = z['lo'].astype(np.float32); hi = z['hi'].astype(np.float32); pp = lo >= 0; px = float(z['cx0']) + (lo + hi + 1.0) / float(z['zoom']) - 0.5
    inx = pp & (px >= r.x0 - 8) & (px <= r.x1 + 8); k = (inx.sum(1) >= 50) & (z['prob'] >= PMIN)
    return px[k], inx[k], z['prob'][k]
def score(px, pp, gx, gp):
    if len(px) == 0: return 0, 0.0
    F = fm(px, pp, gx, gp); Ft = np.where(F >= 0.5, F, 0); r, c = linear_sum_assignment(-Ft); ok = Ft[r, c] >= 0.5; return int(ok.sum()), float(Ft[r, c][ok].sum())
rows = []
for wid, g in C.groupby('id'):
    ann = data.Ann(wid); D = {w['ya']: w for w in infer.load_dump(f'{BASE}/{wid}.npz')}
    for r in g.itertuples():
        a = load(CD, r); u = load(UD, r); w = D.get(int(r.ya))
        if a is None or u is None or w is None or (len(w['prob']) and w['lo'].shape[1] != 800): continue
        lohi, z, ids = ann.crop(int(r.ya), int(r.ya) + 1600, 0, 100000, min_rows=4); sel = [k for k, i in enumerate(ids) if int(i) in set(r.gids)]
        if len(sel) < 2: continue
        glo = lohi[sel][:, 0:1600:2, 0]; ghi = lohi[sel][:, 0:1600:2, 1]; gp = ghi >= glo; gx = (glo + ghi) / 2.0; rec = dict(id=wid, ya=int(r.ya), strands=len(sel))
        lo = w['lo'].astype(np.float32); hi = w['hi'].astype(np.float32); pp = lo >= 0; px = lo + hi + 0.5; inx = pp & (px >= r.x0 - 8) & (px <= r.x1 + 8); k = (inx.sum(1) >= 50) & (w['prob'] >= PMIN)
        for key, (qx, qp) in (('prod', (px[k], inx[k])), ('col', a[:2]), ('unf', u[:2])):
            n_, s_ = score(qx, qp, gx, gp); rec.update({key + '_n': len(qx), key + '_pairs': n_, key + '_sumF': s_})
        # one-to-one replacement
        cx, cp = a[:2]; ux, up = u[:2]
        if len(cx) and len(ux):
            A = fm(ux, up, cx, cp, TOL); At = np.where(A >= FMIN, A, 0); rr, cc = linear_sum_assignment(-At); matched = set(rr[At[rr, cc] >= FMIN].tolist())
            keep_u = np.array([i not in matched for i in range(len(ux))])
        else:
            keep_u = np.ones(len(ux), bool)
        qx = np.concatenate([cx, ux[keep_u]]) if len(ux) else cx; qp = np.concatenate([cp, up[keep_u]]) if len(ux) else cp
        n_, s_ = score(qx, qp, gx, gp); rec.update(uni_n=len(qx), uni_pairs=n_, uni_sumF=s_, added=int(keep_u.sum()))
        rows.append(rec)
d = pd.DataFrame(rows); S = d.strands.sum()
print(f'{len(d)} crops, {int(S)} annotated strands | prob >= {PMIN} | pairing tolerance {TOL} px, F >= {FMIN}')
for key, lab in (('prod', 'production'), ('unf', 'specialist unfiltered'), ('col', 'colour by colour'), ('uni', 'colour + unpaired unfiltered')):
    df = d[key + '_sumF'] / d.strands - d.prod_sumF / d.strands
    print(f"{lab:30s} candidates/crop {d[key + '_n'].mean():5.1f} | strands paired {d[key + '_pairs'].sum() / S:.3f} | mean F of pairs {d[key + '_sumF'].sum() / max(1, d[key + '_pairs'].sum()):.4f} | sum F / strands {d[key + '_sumF'].sum() / S:.4f} | extra candidates/crop {(d[key + '_n'] - d[key + '_pairs']).mean():.2f} | per crop vs production {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f}")
print('unfiltered strands added per crop', round(d.added.mean(), 2))
