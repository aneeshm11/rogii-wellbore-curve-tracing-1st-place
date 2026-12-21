"""Zero-shot ribbon zoom test: do strand-level candidates exist?  For every held-out ribbon crop, the annotated strands
are matched one-to-one (row-wise agreement within 4 px, F >= 0.5) with the candidates of (a) the ordinary full-window
dump, (b) the same model on the narrow crop at zoom 1 / 2 / 3. Selection is by oracle (best candidate per strand), so
the numbers measure geometry only."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, infer
ZS = sys.argv[1] if len(sys.argv) > 1 else "/workspace/scratch/bundle/zs_d10"
BASE = sys.argv[2] if len(sys.argv) > 2 else "/workspace/rogii/work/runs/d10_cst/pred_fvall"
C = pd.read_parquet("/workspace/scratch/bundle/crops.parquet")

def fmat(px, pp, gx, gp):
    """px (n, R) pred x per mask row, pp presence; gx (m, R) annotated x at the same rows, gp presence -> F (n, m)."""
    n, m = len(px), len(gx); F = np.zeros((n, m))
    for i in range(n):
        d = np.abs(px[i][None] - gx) <= 4.0; both = pp[i][None] & gp
        hit = (d & both).sum(1).astype(float)
        P = hit / max(1, pp[i].sum()); Rr = hit / np.maximum(1, gp.sum(1))
        F[i] = np.where(P + Rr > 0, 2 * P * Rr / np.maximum(P + Rr, 1e-9), 0.0)
    return F
def summarize(F):
    if F.shape[0] == 0: return 0, 0.0, 0.0
    Ft = np.where(F >= 0.5, F, 0.0); r, c = linear_sum_assignment(-Ft); ok = Ft[r, c] >= 0.5
    return int(ok.sum()), float(Ft[r, c][ok].sum()), float(F.max(0).mean())
def one(g):
    wid, rows = g; out = []
    try:
        ann = data.Ann(wid); ws = {w["ya"]: w for w in infer.load_dump(f"{BASE}/{wid}.npz")}
        for r in rows.itertuples():
            lohi, z, ids = ann.crop(int(r.ya), int(r.ya) + 1600, 0, 100000, min_rows=4)
            sel = [k for k, i in enumerate(ids) if int(i) in set(r.gids)]
            if len(sel) < 2: continue
            glo = lohi[sel][:, 0:1600:2, 0]; ghi = lohi[sel][:, 0:1600:2, 1]; gp = ghi >= glo; gx = (glo + ghi) / 2.0
            m = len(sel); rec = dict(id=wid, ya=int(r.ya), x0=int(r.x0), x1=int(r.x1), strands=m)
            w = ws.get(int(r.ya))
            if w is not None and len(w["prob"]):
                lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); pp = lo >= 0; px = lo + hi + 1.0
                inx = pp & (px >= r.x0 - 8) & (px <= r.x1 + 8); keep = inx.sum(1) >= 50
                F = fmat(px[keep], inx[keep], gx, gp); a, b, c = summarize(F); rec.update(base_n=int(keep.sum()), base_pairs=a, base_sumF=b, base_best=c)
            else: rec.update(base_n=0, base_pairs=0, base_sumF=0.0, base_best=0.0)
            for zz in (1, 2, 3):
                f = f"{ZS}/{wid}_{int(r.ya)}_{int(r.x0)}_z{zz}.npz"
                if not os.path.exists(f): continue
                d = np.load(f); lo = d["lo"].astype(np.float32); hi = d["hi"].astype(np.float32); pp = lo >= 0
                px = r.x0 + (lo + hi + 1.0) / zz - 0.5
                keep = pp.sum(1) >= 50
                F = fmat(px[keep], pp[keep], gx, gp); a, b, c = summarize(F)
                wmean = float(np.where(pp[keep], (hi[keep] - lo[keep] + 1) * 2.0 / zz, np.nan).mean()) if keep.any() and pp[keep].any() else np.nan
                rec.update({f"z{zz}_n": int(keep.sum()), f"z{zz}_pairs": a, f"z{zz}_sumF": b, f"z{zz}_best": c, f"z{zz}_width": float(np.nanmean(np.where(pp[keep], (hi[keep] - lo[keep] + 1) * 2.0 / zz, np.nan))) if keep.any() else np.nan})
            out.append(rec)
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:160]))
    return out
if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, list(C.groupby("id")), chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet("/workspace/scratch/bundle/zs_eval.parquet")
    if "err" in d.columns and d.err.notna().any(): print("errors", int(d.err.notna().sum()), d.err.dropna().head(2).tolist()); d = d[d.ya >= 0]
    print(f"{len(d)} ribbon crops, {int(d.strands.sum())} annotated strands | {time.time() - t0:.0f}s")
    print(f"{'candidates from':34s} {'cands/crop':>10s} {'strands paired':>14s} {'mean F of pairs':>15s} {'best-F per strand':>17s} {'run width px':>12s}")
    for k, lab in (("base", "full-window dump (as in production)"), ("z1", "narrow crop, zoom 1"), ("z2", "narrow crop, zoom 2 sideways"), ("z3", "narrow crop, zoom 3 sideways")):
        if f"{k}_pairs" not in d.columns: continue
        x = d[d[f"{k}_pairs"].notna()]; wd = x[f"{k}_width"].mean() if f"{k}_width" in x else float('nan')
        print(f"{lab:34s} {x[f'{k}_n'].mean():10.1f} {x[f'{k}_pairs'].sum() / x.strands.sum():14.3f} {x[f'{k}_sumF'].sum() / max(1, x[f'{k}_pairs'].sum()):15.4f} {np.average(x[f'{k}_best'], weights=x.strands):17.4f} {wd:12.1f}")
