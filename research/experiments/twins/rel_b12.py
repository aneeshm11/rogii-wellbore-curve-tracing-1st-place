"""Relatives of the held-out wells among the training wells: annotated curves with the same shape over their full extent.
Signature: x(y) of a curve resampled to 256 points over its y-extent, standardised. |corr| >= 0.985 between curves of
different wells = the same physical curve scanned twice.  Then: how do the held-out wells WITH a relative score today?"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, imio
N = 256
W = data.wells_table()
sig = []; meta = []
for r in W.itertuples():
    try:
        curves, zone = imio.load_ann(r.id)
    except Exception:
        continue
    for ci, parts in enumerate(curves):
        pts = np.concatenate([np.asarray(p, float) for p in parts]) if len(parts) else np.zeros((0, 2))
        if len(pts) < 8: continue
        o = np.argsort(pts[:, 1], kind="stable"); y = pts[o, 1]; x = pts[o, 0]
        if y[-1] - y[0] < 400: continue
        yy = np.linspace(y[0], y[-1], N); xx = np.interp(yy, y, x)
        s = xx - xx.mean(); sd = s.std()
        if sd < 2.0: continue                                    # straight lines carry no fingerprint
        sig.append(s / sd / np.sqrt(N)); meta.append((r.id, ci, r.part, y[0], y[-1], sd, r.H, r.W, r.mode))
S = np.asarray(sig, np.float32); M = pd.DataFrame(meta, columns=["id", "ci", "part", "y0", "y1", "sd", "H", "W", "mode"])
print(len(M), "curves with a fingerprint in", M.id.nunique(), "wells")
q = np.flatnonzero(M.part.values == "b12"); t = np.flatnonzero(M.part.values != "b12")
C = S[q] @ S[t].T
rows = []
for a, i in enumerate(q):
    j = int(np.argmax(np.abs(C[a]))); c = float(C[a, j])
    if abs(c) >= 0.97:
        rows.append(dict(id=M.id[i], ci=int(M.ci[i]), rel=M.id[t[j]], rel_ci=int(M.ci[t[j]]), corr=c, mode=M["mode"][i], rel_mode=M["mode"][t[j]], H=M.H[i], rel_H=M.H[t[j]], W=M.W[i], rel_W=M.W[t[j]],
                         span=M.y1[i] - M.y0[i], rel_span=M.y1[t[j]] - M.y0[t[j]]))
R = pd.DataFrame(rows); R.to_parquet("/workspace/scratch/twins/rel_b12.parquet")
pw = pd.read_parquet("/workspace/rogii/work/runs/merged/s06m2_c03_c04/val/s2_perwell.parquet")["s2_0.35"]
for thr in (0.985, 0.97):
    x = R[R["corr"].abs() >= thr]; ids = x.id.unique()
    print(f"|corr| >= {thr}: {len(x)} held-out curves in {len(ids)} wells have a relative | mean score of these wells {pw.reindex(ids).mean():.4f} (all 415: {pw.mean():.4f}) | by mode {pd.Series(W.set_index('id').loc[ids, 'mode']).value_counts().to_dict()}")
x = R[R["corr"].abs() >= 0.985]
g = x.groupby("id").agg(n=("ci", "size"), rel=("rel", lambda s: s.value_counts().index[0]), nrel=("rel", "nunique"), corr=("corr", lambda s: float(np.abs(s).mean())), mode=("mode", "first"), rel_mode=("rel_mode", "first"),
                        H=("H", "first"), rel_H=("rel_H", "first"), W=("W", "first"), rel_W=("rel_W", "first"))
g["score"] = pw.reindex(g.index); nc = M[M.part == "b12"].groupby("id").size(); g["curves"] = nc.reindex(g.index)
pd.set_option("display.width", 250); print(g.sort_values("score").round(3).to_string())
