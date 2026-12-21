"""Extra inputs for the keep/drop stage (computable for any dump, no labels): where a window lies inside the range in which the
well / the candidate's chain shows curves, and the importance of a well's (mode x familiarity) cell in the test set."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
EDGE = ["wi_start", "wi_end", "wi_n", "ci_start", "ci_end", "ch_start_rel", "ch_end_rel", "wn_prev", "wn_next", "wn_here"]

def add_edge(d):
    d = d.copy(); conf = (d.prob >= 0.5)
    cw = conf.groupby([d.id, d.ya]).sum()                                       # confident candidates per window
    act = cw[cw > 0].reset_index().groupby("id").ya.agg(["min", "max"])
    a0 = d.id.map(act["min"]); a1 = d.id.map(act["max"])
    d["wi_start"] = np.clip((d.ya - a0) / 1600.0, -3, 6); d["wi_end"] = np.clip((a1 - d.ya) / 1600.0, -3, 6); d["wi_n"] = np.clip((a1 - a0) / 1600.0 + 1, 0, 60)
    has = d.ch >= 0; g = d[has].groupby(["id", "ch"]).ya.agg(["min", "max"]); key = pd.MultiIndex.from_frame(d[["id", "ch"]])
    c0 = pd.Series(g["min"].reindex(key).values, index=d.index).where(has, d.ya); c1 = pd.Series(g["max"].reindex(key).values, index=d.index).where(has, d.ya)
    d["ci_start"] = np.clip((d.ya - c0) / 1600.0, 0, 6); d["ci_end"] = np.clip((c1 - d.ya) / 1600.0, 0, 6)
    d["ch_start_rel"] = np.clip((c0 - a0) / 1600.0, -3, 6); d["ch_end_rel"] = np.clip((a1 - c1) / 1600.0, -3, 6)
    for name, dy in (("wn_prev", -1600), ("wn_next", 1600), ("wn_here", 0)):
        d[name] = cw.reindex(pd.MultiIndex.from_arrays([d.id, d.ya + dy])).values
    return d

def cell_weights(ids):
    """per row: share of the well's (mode, unfamiliar) cell in the test set / its share in the wells given (mean 1 over wells)."""
    from lib import data
    import stage2
    W = data.wells_table().set_index("id"); T = data.test_table()
    fa_t, _ = stage2.fam_counts(list(T.id)); tc = pd.Series([(m, fa_t[i] < 20) for i, m in zip(T.id, T["mode"])]).value_counts(normalize=True)
    u = pd.unique(ids); fa, _ = stage2.fam_counts(list(u)); cell = {i: (W.loc[i, "mode"], fa[i] < 20) for i in u}
    vc = pd.Series(list(cell.values())).value_counts(normalize=True)
    w = {i: float(tc.get(c, 0.0) / vc[c]) for i, c in cell.items()}
    return np.array([w[i] for i in ids])
