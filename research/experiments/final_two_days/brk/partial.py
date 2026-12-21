"""matched curve-windows with base precision < .85: where are the rows off the annotation, and do the neighbour windows' scores point to that end?"""
import numpy as np, pandas as pd, os
from multiprocessing import Pool
X = "/workspace/scratch/fx"; src = open(f"{X}/brk/feat.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C = ns["COLS"]; P = pd.read_parquet(f"{X}/rd/pairs.parquet")
def one(wid):
    f = f"{X}/rd/rows/{wid}.npz"; g = P[P.id == wid]
    if not os.path.exists(f) or not os.path.exists(f"{X}/brk/v/{wid}.npz"): return []
    z = np.load(f); b = np.load(f"{X}/brk/v/{wid}.npz"); ix = {(int(a), int(k)): j for j, (a, k) in enumerate(b["key"])}; out = []
    for r in g.itertuples():
        k = f"{r.ya}_{r.k}"
        if k + "_hc" not in z.files: continue
        h = z[k + "_hc"].astype(float); n = len(h)
        if n < 200: continue
        q = [h[int(n * a / 4):int(n * (a + 1) / 4)].mean() for a in range(4)]; j = ix.get((int(r.ya), int(r.k)), -1); x = b["X"][j] if j >= 0 else np.full(len(C), np.nan); out.append((wid, r.ya, r.k, r.n_g, r.nwin, n, h.mean(), *q, *x[[C.index(c) for c in ("f", "pu", "pd", "cu", "cd", "top", "bot", "first", "last")]]))
    return out
if __name__ == "__main__":
    with Pool(8) as p: d = pd.DataFrame([x for a in p.map(one, sorted(P.id.unique()), chunksize=4) for x in a], columns=["id", "ya", "k", "ng", "nw", "n", "hit", "q0", "q1", "q2", "q3", "f", "pu", "pd", "cu", "cd", "top", "bot", "first", "last"])
    d.to_parquet(f"{X}/brk/partial.parquet"); d["u"] = 100 / (415 * d.nw * d.ng); a = d[d.hit < .85]; print(len(d), "matched windows |", len(a), "with row hits < .85, loss of precision there", round(((1 - a.hit) / 2 * a.u).sum(), 3), "of", round(((1 - d.hit) / 2 * d.u).sum(), 3), "pt (before strokes)")
    a = a.assign(top_bad=(a.q0 < .5) & (a.q3 > .8), bot_bad=(a.q3 < .5) & (a.q0 > .8)); print("annotation starts late (first quarter off, last fine):", int(a.top_bad.sum()), "| stops early:", int(a.bot_bad.sum()), "| loss in them", round(((1 - a.hit) / 2 * a.u)[a.top_bad | a.bot_bad].sum(), 3))
    for nm, m, own, oth in (("starts late", a.top_bad, "pu", "pd"), ("stops early", a.bot_bad, "pd", "pu")): q = a[m]; o_, t_ = q[own].where(q[own] >= 0, 0), q[oth].where(q[oth] >= 0, 0); print(nm, "| score of the same curve in the window on the bad side: mean", round(o_.mean(), 3), "on the good side", round(t_.mean(), 3), "| bad side lower by > .2 in", round(((t_ - o_) > .2).mean(), 3), "| first / last window", round(q[("first" if own == "pu" else "last")].mean(), 3))
    n_ = d[d.hit > .97]; print("normal windows: |score above - below| > .2 in", round(((n_.pu.clip(lower=0) - n_.pd.clip(lower=0)).abs() > .2)[(n_["first"] == 0) & (n_["last"] == 0)].mean(), 3))
