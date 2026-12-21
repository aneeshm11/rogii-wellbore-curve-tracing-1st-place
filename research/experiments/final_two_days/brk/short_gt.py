"""short annotated appearances (50-400 px inside a window) that we miss: do they touch the window border, is the same curve kept next door, what candidates exist?"""
import sys, math; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import rowdiag as D
V, L, M = D.V, D.L, D.M; d0 = pd.read_parquet("/workspace/scratch/fx/sl/gt_b12.parquet"); d0 = d0[d0.n < 400]; S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
def one(wid):
    q = d0[d0.id == wid]; G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float); ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}; out = []
    for ya, g in q.groupby("ya"):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc); zt, zb = zc[:, 1].min(), zc[:, 3].max()
        for r in g.itertuples():
            p = G[r.j].pts; y0, y1 = p[:, 1].min(), p[:, 1].max(); top, bot = y0 - ya < 6, ya + 1600 - y1 < 6; x = np.median(p[p[:, 1] < y0 + 8, 0]) if top else np.median(p[p[:, 1] > y1 - 8, 0]); nb = ws.get(int(ya) + (-1600 if top else 1600)) if (top or bot) else None; kept = -1.0; marg = 0
            if nb is not None:
                R = nb["lo"].shape[1]; rows = np.arange(R - 8, R) if top else np.arange(0, 8)
                for k in np.flatnonzero(nb["prob"] >= .05):
                    lo, hi = nb["lo"][k][rows].astype(float), nb["hi"][k][rows].astype(float); m = lo >= 0
                    if m.any() and np.min(np.maximum(0, np.maximum(2 * lo[m] - x, x - 2 * hi[m] - 1))) < 16:
                        if nb["prob"][k] > kept: kept = float(nb["prob"][k]); marg = int((nb["plo"][k] >= 0).sum()) if "plo" in nb else 0
            out.append((wid, int(ya), r.j, r.n, r.hit, r.lo, r.bestF, r.bestf, top, bot, kept, marg, (zb - zt) < 400, y1 - y0))
    return out
if __name__ == "__main__":
    w = ws = None; i = sorted(V.KM)[3]; w = L.windows_of(i, V.KM[i])[1]; print("margin arrays", w["plo"].shape, w["plo"][0].tolist()[:32], "| path end", w["lo"][0][-4:].tolist(), w["lo"][0][:4].tolist())
    with get_context("fork").Pool(9) as pool: r = [x for a in pool.map(one, sorted(d0.id.unique()), chunksize=2) for x in a]
    t = pd.DataFrame(r, columns=["id", "ya", "j", "n", "hit", "lo", "bestF", "bestf", "top", "bot", "kept", "marg", "sliver", "yr"]); t.to_parquet("/workspace/scratch/fx/brk/short_gt.parquet"); t["pos"] = np.where(t.top & t.bot, "both", np.where(t.top, "top", np.where(t.bot, "bottom", "inside"))); t["next_kept"] = pd.cut(t.kept, [-1.1, 0, .35, 1.01], labels=["none", "dropped", "kept"]); m = t[~t.hit]; print("short annotated curve-windows", len(t), "missed", len(m), "worth", round(m.lo.sum(), 3)); print(m.groupby(["pos", "next_kept"], observed=True).agg(n=("lo", "size"), wells=("id", "nunique"), pt=("lo", "sum"), n_px=("n", "median"), has_cand=("bestf", lambda s: (s > 0).mean()), cand_p=("bestf", "median"), marg=("marg", "median")).round(3).to_string()); f = t[t.hit]; print("found ones:", f.groupby(["pos", "next_kept"], observed=True).size().to_dict()); print("by well (missed):", m.groupby("id").lo.sum().sort_values(ascending=False).head(10).round(3).to_dict())
