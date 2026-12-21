"""12-19: family gate for the single-copy run. For every candidate of the single-copy fused table: g = mean over the six members of
the best two-copy (original image) first-stage probability among that member's candidates that match it after folding modulo P
(>= 60 % of the common rows within 6 px). Held-out wells: also whether the candidate lies on an annotated curve (any copy shift).
  gate.py <b12|test> <single-copy fusion dir> <out parquet>"""
import sys, os
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from lib import imio
import repfix
REP = repfix.load()
kind, Z, OUT = sys.argv[1:4]
R = "/workspace/rogii/work/runs"; TAG = "fvall" if kind == "b12" else "ftest"
MEM = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]


def load(path):
    z = np.load(path, allow_pickle=True); out = {}; o = 0; k = 0
    for i in range(len(z["n"])):
        n = int(z["n"][i]); Rr = int(z["R"][i])
        lo = z["lo"][o:o + n * Rr].reshape(n, Rr).astype(np.int32); hi = z["hi"][o:o + n * Rr].reshape(n, Rr).astype(np.int32)
        out[int(z["ya"][i])] = (z["prob"][k:k + n].astype(np.float32), lo, hi); o += n * Rr; k += n
    return out


def centre(lo, hi):
    return np.where(lo >= 0, lo + hi + 0.5, np.nan)          # px


t = pd.read_parquet(f"{Z}/fusedf.parquet"); rows = []
for wid, g in t.groupby("id"):
    info = REP[wid]; P = info["P"]; xo = info["x_off"]
    single = load(f"{Z}/{wid}.npz"); two = {m: load(f"{R}/{m}/pred_{TAG}/{wid}.npz") for m in MEM}
    ann = None
    if kind == "b12":
        curves, zone = imio.load_ann(wid); ann = {}
        for ci, c in enumerate(curves):
            for part in c:
                p = np.asarray(part, float)
                for x, y in p:
                    ann.setdefault(int(y), []).append(x)
    for r in g.itertuples():
        prob, lo, hi = single[int(r.ya)]; k = int(r.k); c = centre(lo[k], hi[k]); ok = np.isfinite(c); nrow = int(ok.sum())
        if nrow < 4:
            continue
        cf = (c - xo) % P                                      # folded position of the single-copy candidate
        gs = []
        for m in MEM:
            best = 0.0
            if int(r.ya) in two[m]:
                p2, l2, h2 = two[m][int(r.ya)]
                if len(p2):
                    c2 = centre(l2, h2); n_r = min(c2.shape[1], len(c))
                    both = np.isfinite(c2[:, :n_r]) & ok[None, :n_r]
                    d = np.abs(((c2[:, :n_r] - xo) % P) - cf[None, :n_r]); d = np.minimum(d, P - d)
                    nb = both.sum(1); hit = ((d <= 6) & both).sum(1)
                    match = (nb >= 0.5 * nrow) & (hit >= 0.6 * np.maximum(nb, 1))
                    if match.any():
                        best = float(p2[match].max())
            gs.append(best)
        row = dict(id=wid, ya=int(r.ya), k=k, f=float(r.f), g=float(np.mean(gs)), gmin=float(np.min(gs)), gmax=float(np.max(gs)), nrow=nrow,
                   xstd=float(np.nanstd(cf)), xmed=float(np.nanmedian(cf)), width=float(np.nanmean(np.where(lo[k] >= 0, 2.0 * (hi[k] - lo[k] + 1), np.nan))))
        if ann is not None:
            ys = int(r.ya) + 2 * np.flatnonzero(ok); cc = c[ok]; on = 0; tot = 0
            for y, x in zip(ys[::4], cc[::4]):
                a = ann.get(int(y)) or ann.get(int(y) + 1)
                if a is None:
                    continue
                tot += 1; da = np.abs(((np.asarray(a) - xo) % P) - ((x - xo) % P)); da = np.minimum(da, P - da); on += int(da.min() <= 4)
            row["on_ann"] = on / tot if tot >= 10 else np.nan; row["ann_rows"] = tot
        rows.append(row)
d = pd.DataFrame(rows); d.to_parquet(OUT)
pd.set_option("display.width", 250)
for wid, g in d.groupby("id"):
    k = g[g.f >= 0.35]
    s = f"{wid} P {REP[wid]['P']} copies {REP[wid]['ncop']} | windows {g.ya.nunique()} | kept {len(k)} ({len(k) / g.ya.nunique():.2f}/window) | gate g of kept: quantiles 10/50/90 {np.round(k.g.quantile([.1, .5, .9]).values, 2).tolist()} | kept with g < 0.5: {int((k.g < 0.5).sum())} | straight (x std < 3 px) kept {int((k.xstd < 3).sum())}, of them g < 0.5: {int(((k.xstd < 3) & (k.g < 0.5)).sum())}"
    if "on_ann" in g:
        a = k[k.on_ann >= 0.5]; u = k[k.on_ann < 0.5]
        s += f" | on annotation {len(a)} (g median {a.g.median():.2f}, g < 0.5: {int((a.g < 0.5).sum())}) | off annotation {len(u)} (g median {u.g.median() if len(u) else float('nan'):.2f}, g < 0.5: {int((u.g < 0.5).sum())})"
    print(s)
