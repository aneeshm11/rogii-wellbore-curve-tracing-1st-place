"""where kept curves lie relative to the x-edges of the annotated zone (edge at 0, positive = inside): fate by distance of the curve's median x to the nearest zone edge"""
import sys, os, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import rowdiag as D
V, L, M = D.V, D.L, D.M; T = pd.read_parquet("/workspace/scratch/fx/poke_tab.parquet"); T = {w: g for w, g in T.groupby("id")}


def one(wid):
    g = T.get(wid); out = []
    if g is None: return out
    zone = D.ZONE[wid]; key = {(int(a), int(b)): (c, d, e, f) for a, b, c, d, e, f in zip(g.ya, g.k, g.cls, g.nw, g.ng, g.f)}
    for w in L.windows_of(wid, V.KM[wid]):
        ya = int(w["ya"]); z = zone[(zone[:, 1] < ya + 1600) & (zone[:, 3] > ya)]
        if len(z) == 0: continue
        for k in np.flatnonzero(w["prob"] >= 0.35):
            q = key.get((ya, int(k)))
            if q is None: continue
            lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0); m = float(np.median(lo[r] + hi[r] + 0.5)); d = np.where((m >= z[:, 0]) & (m <= z[:, 2]), np.minimum(m - z[:, 0], z[:, 2] - m), -np.minimum(np.abs(m - z[:, 0]), np.abs(m - z[:, 2]))).max(); c = lo[r] + hi[r] + 0.5; out.append((wid, float(d), q[0], q[1], q[2], q[3], float(np.quantile(c, .9) - np.quantile(c, .1))))
    return out


if __name__ == "__main__":
    sol = L.sol_b12()
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(T), chunksize=2)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "d", "cls", "nw", "ng", "f", "spread"]);  d.to_parquet("/workspace/scratch/fx/margin.parquet"); d["pt"] = np.where(d.cls.isin(["dip", "spurious inside"]), 50.0 * 0.9 / (415 * d.nw * np.maximum(1, d.ng)), 0); d["b"] = pd.cut(d.d, [-1e9, -24, 0, 8, 16, 22, 28, 40, 60, 1e9]); t = d.pivot_table(index="b", columns="cls", values="nw", aggfunc="count", observed=False).fillna(0).astype(int); t["spurious pt"] = d.groupby("b", observed=False).pt.sum().round(3); t["wells with spurious"] = d[d.pt > 0].groupby("b", observed=False).id.nunique(); print(t.to_string())
