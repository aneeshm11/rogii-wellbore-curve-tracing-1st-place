"""12-19: structure of the annotation vertices: are the vertex y on a regular grid (step, phase)? x integer? per well and overall.
Reads the raw train_curves_*.csv (id, curves, zone)."""
import sys, os, json, glob, numpy as np, pandas as pd
from collections import Counter
from multiprocessing import get_context
DATA = "/workspace/rogii/data"
import csv; csv.field_size_limit(1 << 31)


def per_well(args):
    wid, js = args
    cv = json.loads(js)
    ys, xs, dys, n_v, firsts, lasts, plen = [], [], [], 0, [], [], []
    n_null = 0
    for c in cv:
        parts, cur = [], []
        for q in c:
            if q is None or len(q) != 2 or q[0] is None or q[1] is None:
                n_null += 1
                if cur:
                    parts.append(cur); cur = []
            else:
                cur.append(q)
        if cur:
            parts.append(cur)
        for pp in parts:
            a = np.asarray(pp, float)
            if a.ndim != 2 or len(a) < 2:
                continue
            ys.append(a[:, 1]); xs.append(a[:, 0]); dys.append(np.diff(a[:, 1])); n_v += len(a); firsts.append(a[0, 1]); lasts.append(a[-1, 1])
    if not ys:
        return dict(id=wid, n_curves=len(cv), n_v=0)
    y = np.concatenate(ys); x = np.concatenate(xs); dy = np.concatenate(dys)
    out = dict(id=wid, n_curves=len(cv), n_null=n_null, n_v=n_v, y_int=float((y == np.round(y)).mean()), x_int=float((x == np.round(x)).mean()),
               dy_neg=float((dy < 0).mean()), dy_zero=float((dy == 0).mean()), dy_pos_min=float(dy[dy > 0].min()) if (dy > 0).any() else np.nan)
    c = Counter(np.round(dy[dy > 0], 3).tolist()); tot = sum(c.values())
    top = c.most_common(4); out["dy_top"] = json.dumps([[k, round(v / tot, 3)] for k, v in top])
    out["step"] = top[0][0] if top else np.nan
    # best integer step s in 2..12: share of vertices with (y - phase) % s == 0 for the best phase
    best = (0, 0, 0)
    yi = np.round(y).astype(np.int64)
    for s in range(2, 13):
        cnt = np.bincount(yi % s, minlength=s); ph = int(cnt.argmax()); sh = cnt[ph] / len(yi)
        # require a clear excess over uniform (1/s): use the lift
        if sh - 1.0 / s > best[2] - (1.0 / best[0] if best[0] else 0):
            best = (s, ph, sh)
    out.update(grid_s=best[0], grid_ph=best[1], grid_share=float(best[2]))
    cnt5 = np.bincount(yi % 5, minlength=5); out["ph5"] = int(cnt5.argmax()); out["share5"] = float(cnt5.max() / len(yi))
    out["first_y_min"] = float(min(firsts)); out["dx_abs_mean"] = float(np.abs(np.diff(x)).mean())
    return out


if __name__ == "__main__":
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["b12"]
    rows = []
    for p in parts:
        jobs = []
        with open(f"{DATA}/train_curves_{p}.csv", newline="") as f:
            r = csv.reader(f); hdr = next(r)
            for row in r:
                jobs.append((row[0], row[1]))
        with get_context("fork").Pool(8) as pool:
            res = pool.map(per_well, jobs, chunksize=4)
        for d in res:
            d["part"] = p
        rows += res; print(p, len(res), flush=True)
    T = pd.DataFrame(rows); T.to_parquet(f"/workspace/scratch/fx/grid/vgrid_{'_'.join(parts)}.parquet")
    T = T[T.n_v > 0]
    print("wells", len(T), "| y integer share (mean) %.4f | x integer share %.4f | dy<0 share %.4f | dy==0 share %.4f" % (T.y_int.mean(), T.x_int.mean(), T.dy_neg.mean(), T.dy_zero.mean()))
    print("most common positive dy per well:", T.step.round(2).value_counts().head(12).to_dict())
    print("best grid step per well:", T.grid_s.value_counts().head(10).to_dict())
    print("share of vertices on the best grid: quantiles", T.grid_share.quantile([0.01, 0.05, 0.25, 0.5, 0.75]).round(3).to_dict())
    print("step-5 grid: share5 quantiles", T.share5.quantile([0.01, 0.05, 0.1, 0.25, 0.5]).round(3).to_dict(), "| phase (y mod 5) per well:", T.ph5[T.share5 > 0.9].value_counts().sort_index().to_dict())
    print("wells with share5 < 0.9:", int((T.share5 < 0.9).sum()), "| < 0.5:", int((T.share5 < 0.5).sum()))
    print(T[T.share5 < 0.9][["id", "n_curves", "n_v", "y_int", "x_int", "step", "grid_s", "grid_ph", "grid_share", "share5", "dy_top"]].head(25).to_string())
    print("first vertex y (min over curves) value counts:", T.first_y_min.round(1).value_counts().head(12).to_dict())
