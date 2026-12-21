"""expected score of every well from our own keep/drop scores:  expS.py <val|test>  -> fx/expS_<kind>.parquet (id, nw, kept/window, E[S], share of empty windows, sum of doubt)"""
import sys; KIND = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
if KIND == "val":
    import alt_var; import variants_g1 as V
else:
    import build_test as B; V = B.V
KM = V.KM; out = []
for wid, d in KM.items():
    w = {}
    for (ya, q), s in d.items(): w.setdefault(int(ya), []).append(float(s))
    E, nk, emp, db = [], [], 0, []
    for ya, s in w.items():
        s = np.array(s); k = s >= .35; p = s[k].sum(); sp = (1 - s[k]).sum(); ms = s[~k][s[~k] > .03].sum(); D = p + .5 * ms + .5 * sp; E.append(.985 * p / D if D > .02 else np.nan); nk.append(int(k.sum())); emp += k.sum() == 0; db.append(np.minimum(s, 1 - s).sum())
    out.append((wid, len(w), float(np.mean(nk)), float(np.nanmean(E)) if np.isfinite(E).any() else 0.0, emp / len(w), float(np.mean(db)), int(np.median(nk))))
t = pd.DataFrame(out, columns=["id", "nw", "kept", "ES", "empty", "doubt", "kmed"]); t.to_parquet(f"/workspace/scratch/fx/expS_{KIND}.parquet"); print(KIND, len(t), "wells | mean E[S]", round(t.ES.mean(), 4), "| quantiles 1/5/10/25/50", t.ES.quantile([.01, .05, .1, .25, .5]).round(3).tolist())
