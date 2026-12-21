"""exact vertical (and horizontal) map annotation -> image for the mis-scaled wells, from the matched templates refined to 1 px"""
import os, sys; os.environ["RF_REP2"] = "0.7"; OUT = sys.argv[2]; SF = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
V, M = FS.V, FS.M; D = pd.read_parquet(SF)
def one(wid):
    c, z = FS.SOL[wid]; G = M._parse_curves(c, ValueError, "gt"); W_ = V.L.windows_of(wid, V.KM[wid]); H = W_[-1]["ya"] + 1600; t = D[(D.id == wid) & (D.ncc >= .85)].sort_values("y_ann")
    if len(t) < 3: return wid, None
    A = np.polyfit(t.y_ann, t.y_img, 1); res = t.y_img - np.polyval(A, t.y_ann); ok = np.abs(res - np.median(res)) < 60; ok = ok if ok.sum() >= 3 else np.ones(len(t), bool); A = np.polyfit(t.y_ann[ok], t.y_img[ok], 1); a, b = A
    P = []                                                    # our kept curves: x per 2-px row, per window
    for w in W_:
        for k in np.flatnonzero(w["prob"] >= .35):
            r = np.flatnonzero(w["lo"][k] >= 0)
            if len(r) >= 300: P.append((w["ya"], w["ya"] + 2. * r + .5, w["lo"][k][r].astype(float) + w["hi"][k][r] + .5))
    X = []
    for u in G:
        p = [np.asarray(q, float) for q in u if len(q) >= 2]
        if not p: continue
        y = np.concatenate([q[:, 1] for q in p]); x = np.concatenate([q[:, 0] for q in p]); o = np.argsort(y, kind="stable"); y, x = y[o], x[o]
        for ya, yp, xp in P:
            lo, hi = (yp[0] - b) / a, (yp[-1] - b) / a; m = (y >= lo - 40) & (y <= hi + 40)
            if m.sum() < 100: continue
            best = None
            for d in range(-30, 31, 2):
                gx = np.interp(yp + d, a * y[m] + b, x[m]); s = np.std(gx)
                if s < 4 or np.std(xp) < 4: break
                c_ = np.corrcoef(gx, xp)[0, 1]
                if best is None or c_ > best[0]: best = (c_, d, gx)
            if best and best[0] > .93:
                e = np.polyfit(best[2], xp, 1); X.append((float(yp.mean()), best[1], e[0], e[1], best[0], float(gx.std()), int(len(yp))))
    if not X: return wid, dict(a=a, b=b, n=0, H=H)
    X = np.array(X); k = X[:, 4] > .97; k = k if k.sum() >= 5 else np.ones(len(X), bool); yy = X[k, 0]
    return wid, dict(a=a, b=b, n=int(k.sum()), ax=float(np.median(X[k, 2])), bx=float(np.median(X[k, 3])), ax_iqr=float(np.subtract(*np.quantile(X[k, 2], [.75, .25]))), d_med=float(np.median(X[k, 1])), d_top=float(np.median(X[k, 1][np.argsort(yy)[:max(1, k.sum() // 5)]])), d_bot=float(np.median(X[k, 1][np.argsort(yy)[-max(1, k.sum() // 5):]])), H=H)
if __name__ == "__main__":
    FS.prep(); V.SPEC = {}
    with get_context("fork").Pool(8) as pool: r = dict(pool.map(one, sorted(D.id.unique()), chunksize=1))
    d = pd.DataFrame.from_dict({k: v for k, v in r.items() if v}, orient="index"); d.to_parquet(OUT); pd.set_option("display.width", 230); d["1/a"] = 1 / d.a; print(d.round(5).to_string())
