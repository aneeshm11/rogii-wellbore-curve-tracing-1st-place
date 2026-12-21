#!/usr/bin/env python
"""Verifier: c08_scbw vs c07_sc / c03_long under test-like reweightings of b12: (a) mode only (production),
(b) mode x familiarity bin (familiarity = training wells with the same (W, mode); test computed against all training wells),
(c) width group. Paired per-well, weighted-mean SE by linearisation. Light."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id"); tr = w[w.part != "b12"]
fam = tr.groupby(["W", "mode"]).size()
b = w[w.part == "b12"].copy(); b["fam"] = [int(fam.get((r.W, r.mode), 0)) for r in b.itertuples()]
t = data.test_table(); t["fam"] = [int(fam.get((r.W, r.mode), 0)) for r in t.itertuples()]
bins = [-1, 4, 19, 10**9]
b["fb"] = np.digitize(b.fam, bins[1:-1], right=True); t["fb"] = np.digitize(t.fam, bins[1:-1], right=True)
wb = [0, 1024, 1500, 1728, 2048, 10**9]
b["wg"] = np.digitize(b.W, wb[1:-1], right=True); t["wg"] = np.digitize(t.W, wb[1:-1], right=True)
print("test unfamiliar(<20) share %.3f, b12 %.3f" % ((t.fam < 20).mean(), (b.fam < 20).mean()))
def weights(keycols):
    kb = b[keycols].astype(str).agg("|".join, axis=1); kt = t[keycols].astype(str).agg("|".join, axis=1)
    pt = kt.value_counts(normalize=True); nb = kb.value_counts()
    wt = np.array([pt.get(k, 0.0) / nb[k] for k in kb]); 
    lost = pt[~pt.index.isin(nb.index)].sum()
    return wt / wt.sum(), lost
def rd(tg): return pd.read_parquet(D + tg).s.reindex(b.index)
for keyname, keycols in (("mode", ["mode"]), ("mode x fam", ["mode", "fb"]), ("width group", ["wg"])):
    wt, lost = weights(keycols)
    neff = 1 / (wt ** 2).sum()
    out = []
    for kind, tau in (("prob", "0.6"), ("s2", "0.35")):
        for A, B in (("c07", "c08"), ("c03", "c08"), ("c03", "c07")):
            d = rd(f"L6v_chk1_{B}_{kind}_{tau}.parquet") - rd(f"L6v_chk1_{A}_{kind}_{tau}.parquet")
            dm = float((d * wt).sum()); se = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum()))
            out.append(f"{kind} {B}-{A} {dm*100:+.2f}+-{se*100:.2f}")
    print(f"[{keyname}] n_eff {neff:.0f}, test mass without b12 support {lost:.3f}: " + " | ".join(out))
