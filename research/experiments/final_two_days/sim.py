"""Offline simulator of stroke allocation on the row diagnostic (pairs fixed as in the stroke-free frame).
P' = (good + sum of stroke hits) / (N + sum of stroke points); F' = 2 P' R / (P' + R); window S changes by sum(dF) / ((n_g + n_p) / 2).
Policies choose the stroke sites of every paired candidate; budget T = K * f(nwin) * plen points as in production."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
D = "/workspace/scratch/fx/rd"
P = pd.read_parquet(f"{D}/pairs.parquet"); W = pd.read_parquet(f"{D}/win.parquet")
R = pd.read_parquet(f"{D}/rows_all.parquet")
from lib import data
mode = data.wells_table().set_index("id")["mode"]; PM = data.TEST_MODE_P
base_w = W.groupby("id").S.mean()


def report(dF, label):
    d = P[["id", "ya"]].copy(); d["dF"] = dF
    g = d.groupby(["id", "ya"]).dF.sum().rename("d").reset_index().merge(W[["id", "ya", "n_g", "n_p"]], on=["id", "ya"])
    g["dS"] = g.d / ((g.n_g + g.n_p) / 2.0)
    full = W[["id", "ya"]].merge(g[["id", "ya", "dS"]], on=["id", "ya"], how="left").fillna({"dS": 0.0})
    dw = full.groupby("id").dS.mean()
    by = dw.groupby(mode.reindex(dw.index)).mean()
    rew = sum(PM[k] * by[k] for k in by.index) / sum(PM[k] for k in by.index)
    print(f"{label:46s} plain {dw.mean() * 100:+.3f} pt | rew {rew * 100:+.3f} pt | " + " ".join(f"{k}:{v * 100:+.2f}" for k, v in by.items()), flush=True)
    return dw


def run(site_mask, hit, K=3.5, label="", per_site_cap=2000.0, dot=400.0, weights=None):
    """site_mask: bool per row (eligible sites); hit: per-row hit share of a stroke placed there (0..1)."""
    f = np.clip(29.0 / P.nwin.values, 0.25, 4.0)
    T = K * f * P.plen.values                                     # stroke points per pair
    g = pd.DataFrame(dict(pi=R.pi.values[site_mask], h=np.asarray(hit)[site_mask], w=R.w.values[site_mask]))
    if weights is not None:
        g["wt"] = np.asarray(weights)[site_mask]
    ns = g.groupby("pi").size().reindex(P.index).fillna(0).values
    # production: budget spread evenly over the sites; if a site would get < dot points -> only the widest n = T / dot sites get dot points
    per = np.where(ns > 0, T / np.maximum(ns, 1), 0.0)
    few = per < dot
    g["rk"] = g.groupby("pi").w.rank(method="first", ascending=False)
    nd = np.maximum(1, np.round(T / dot))
    g["nd"] = nd[g.pi.values]; g["few"] = few[g.pi.values]; g["per"] = np.minimum(per_site_cap, np.maximum(50.0, per[g.pi.values]))
    g["pts"] = np.where(g.few, np.where(g.rk <= g.nd, dot, 0.0), g.per)
    ok10 = (ns >= 10)
    g.loc[~ok10[g.pi.values], "pts"] = 0.0
    sp = g.groupby("pi").pts.sum().reindex(P.index).fillna(0).values
    sh = (g.pts * g.h).groupby(g.pi).sum().reindex(P.index).fillna(0).values
    good = P.P.values * P.N.values
    P2 = (good + sh) / (P.N.values + sp)
    F2 = np.where(P2 + P.R.values > 0, 2 * P2 * P.R.values / (P2 + P.R.values), 0.0)
    dw = report(F2 - P.F.values, label)
    return P2, F2, sp


if __name__ == "__main__":
    prod = (R.w.values > 3) & (R.d.values >= 16) & (R.xm.values >= 16)
    print("pairs", len(P), "rows", len(R), "| base S plain %.4f" % base_w.mean())
    run(prod, R.hs.values, 3.5, "production rule K3.5 (simulated)")
    run(prod, np.ones(len(R)), 3.5, "ORACLE hits on production sites K3.5")
    run(prod & R.hc.values, np.ones(len(R)), 3.5, "ORACLE site choice (hit rows only) K3.5")
    run(prod, R.hs.values, 8.0, "production rule K8")
    run(prod & R.hc.values, np.ones(len(R)), 8.0, "ORACLE site choice K8")
    run(prod & R.hc.values, np.ones(len(R)), 30.0, "ORACLE site choice K30")
    allr = (R.d.values >= 0)
    run(allr & R.hc.values, np.ones(len(R)), 30.0, "ORACLE any hit row K30 (perfect precision)")
    dF = 2 * P.R.values / (1 + P.R.values) - P.F.values
    report(dF, "exact: precision = 1 for every pair")
    dF = 2 * P.P.values / (1 + P.P.values) - P.F.values
    report(dF, "exact: recall = 1 for every pair")
    report(1 - P.F.values, "exact: F = 1 for every pair")
