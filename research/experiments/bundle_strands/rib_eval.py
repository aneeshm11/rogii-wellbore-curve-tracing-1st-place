"""Do the specialist's strands beat the production candidates inside held-out bundles?  Geometry only: the annotated
strands of every held-out ribbon crop are matched with (a) the candidates of the ordinary full-window dump, (b) the
specialist's candidates on the zoomed crop.  Row-wise agreement within 4 px on the mask rows (every second scan row).
  best-F per strand = for each annotated strand the best candidate (oracle selection);  pairs = one-to-one (Hungarian, F >= 0.5)
  python rib_eval.py <specialist dir> [base dump dir] [tag]"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, infer
SP = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else "/workspace/rogii/work/runs/d10_cst/pred_fvall"
TAG = sys.argv[3] if len(sys.argv) > 3 else "rib"
C = pd.read_parquet(os.environ.get("CROPS", "/workspace/scratch/bundle/crops.parquet"))
PMIN = float(os.environ.get("PMIN", 0.0)); ONLY = os.environ.get("ONLY_DIR", "")

def fmat(px, pp, gx, gp):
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
            f = f"{SP}/{wid}/{int(r.ya)}_{int(r.x0)}_{int(r.x1)}.npz"
            if not os.path.exists(f): f = f"{SP}/{wid}/{int(r.ya)}_{int(r.x0)}.npz"
            if not os.path.exists(f): continue
            if ONLY:                                                              # same crops as another specialist directory (e.g. exact-colour regions only)
                fo = f"{ONLY}/{wid}/{int(r.ya)}_{int(r.x0)}_{int(r.x1)}.npz"
                if not os.path.exists(fo) or "lo" not in np.load(fo).files: continue
            if "lo" not in np.load(f).files: continue
            lohi, z, ids = ann.crop(int(r.ya), int(r.ya) + 1600, 0, 100000, min_rows=4)
            if lohi.shape[1] != 1600: continue                                   # window shorter than 1,600 rows (end of the scan)
            sel = [k for k, i in enumerate(ids) if int(i) in set(r.gids)]
            if len(sel) < 2: continue
            glo = lohi[sel][:, 0:1600:2, 0]; ghi = lohi[sel][:, 0:1600:2, 1]; gp = ghi >= glo; gx = (glo + ghi) / 2.0
            m = len(sel); rec = dict(id=wid, ya=int(r.ya), x0=int(r.x0), x1=int(r.x1), strands=m)
            w = ws.get(int(r.ya))
            for off, key in ((0.5, "base"), (1.0, "base1")):
                if w is not None and len(w["prob"]):
                    lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); pp = lo >= 0; px = lo + hi + off
                    inx = pp & (px >= r.x0 - 8) & (px <= r.x1 + 8); keep = (inx.sum(1) >= 50) & (w["prob"] >= PMIN)
                    F = fmat(px[keep], inx[keep], gx, gp); a, b, c = summarize(F); rec.update({f"{key}_n": int(keep.sum()), f"{key}_pairs": a, f"{key}_sumF": b, f"{key}_best": c})
                else: rec.update({f"{key}_n": 0, f"{key}_pairs": 0, f"{key}_sumF": 0.0, f"{key}_best": 0.0})
            d = np.load(f); lo = d["lo"].astype(np.float32); hi = d["hi"].astype(np.float32); pp = lo >= 0; zz = float(d["zoom"]); cx0 = float(d["cx0"])
            px = cx0 + (lo + hi + 1.0) / zz - 0.5
            inx = pp & (px >= r.x0 - 8) & (px <= r.x1 + 8); keep = (inx.sum(1) >= 50) & (d["prob"] >= PMIN)
            F = fmat(px[keep], inx[keep], gx, gp); a, b, c = summarize(F)
            wd = float(np.nanmean(np.where(inx[keep], (hi[keep] - lo[keep] + 1) * 2.0 / zz, np.nan))) if keep.any() and inx[keep].any() else np.nan
            rec.update(sp_n=int(keep.sum()), sp_pairs=a, sp_sumF=b, sp_best=c, sp_width=wd)
            out.append(rec)
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:160]))
    return out
if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, list(C.groupby("id")), chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet(f"/workspace/scratch/bundle/eval_{TAG}.parquet")
    if "err" in d.columns and d.err.notna().any(): print("errors", int(d.err.notna().sum()), d.err.dropna().head(2).tolist()); d = d[d.ya >= 0]
    print(f"[{TAG}] {len(d)} ribbon crops in {d.id.nunique()} wells, {int(d.strands.sum())} annotated strands | min prob {PMIN} | {time.time() - t0:.0f}s")
    print(f"{'candidates from':44s} {'cands/crop':>10s} {'strands paired':>14s} {'mean F of pairs':>15s} {'best-F per strand':>17s}")
    for k, lab in (("base", "production dump (full window), centre +0.5"), ("base1", "production dump, centre +1.0 (old reading)"), ("sp", "specialist, zoomed crop")):
        print(f"{lab:44s} {d[f'{k}_n'].mean():10.1f} {d[f'{k}_pairs'].sum() / d.strands.sum():14.3f} {d[f'{k}_sumF'].sum() / max(1, d[f'{k}_pairs'].sum()):15.4f} {np.average(d[f'{k}_best'], weights=d.strands):17.4f}")
    # paired per crop: sum of F over one-to-one pairs divided by the number of strands (a window-score-like quantity)
    a = d.base_sumF / d.strands; b = d.sp_sumF / d.strands; df = b - a
    print(f"paired per crop, sum F of pairs / strands: production {a.mean():.4f} | specialist {b.mean():.4f} | difference {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f} | crops better {int((df > 0.01).sum())}, worse {int((df < -0.01).sum())}")
    print(f"specialist run width {d.sp_width.mean():.2f} px")
