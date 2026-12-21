"""Stroke-site reliability by position inside a run of consecutive wide rows (thick sideways ink): middle rows vs edge rows."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import get_context
D = "/workspace/scratch/fx/rd"
P = pd.read_parquet(f"{D}/pairs.parquet"); P["key"] = P.ya.astype(str) + "_" + P.k.astype(str)


def one(wid):
    g = P[P.id == wid]; f = f"{D}/rows/{wid}.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f); acc = {}
    for key, pP in zip(g.key, g.P):
        r = z[key + "_r"].astype(np.int64); w = z[key + "_w"]; hc = z[key + "_hc"]; hs = z[key + "_hs"]; hz = z[key + "_hz"]; d = z[key + "_d"]; xm = z[key + "_xm"]
        sw = w > 3.0
        # runs of consecutive rows (row index + 1) that are all wide
        brk = np.r_[True, (np.diff(r) != 1) | ~sw[1:] | ~sw[:-1]]
        rid = np.cumsum(brk) - 1
        n = np.bincount(rid); L = n[rid]
        first = np.r_[0, np.flatnonzero(brk[1:]) + 1]; pos = np.arange(len(r)) - first[rid]
        e = np.minimum(pos, L - 1 - pos)
        site = sw & (d >= 16) & (xm >= 16)
        Lb = np.digitize(L, [2, 3, 5, 9, 17])           # 1 | 2 | 3-4 | 5-8 | 9-16 | 17+
        eb = np.minimum(e, 3)
        wb = np.digitize(w, [6, 12, 24, 48])
        lowp = int(pP < 0.9)
        for a, b, c, lp, s_, hc_, hs_, hz_ in zip(Lb[site], eb[site], wb[site], np.full(site.sum(), lowp), np.ones(site.sum()), hc[site], hs[site], hz[site]):
            k = (int(a), int(b), int(c), int(lp))
            t = acc.setdefault(k, [0, 0.0, 0.0, 0.0])
            t[0] += 1; t[1] += float(hc_); t[2] += float(hs_); t[3] += float(hz_)
    return acc


if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(P.id.unique()), chunksize=2)
    tot = {}
    for a in res:
        if a:
            for k, v in a.items():
                t = tot.setdefault(k, [0, 0.0, 0.0, 0.0])
                for i in range(4): t[i] += v[i]
    T = pd.DataFrame([k + tuple(v) for k, v in tot.items()], columns=["Lb", "eb", "wb", "lowp", "n", "hc", "hs", "hz"])
    T.to_parquet("/workspace/scratch/fx/runpos.parquet")
    LN = ["1", "2", "3-4", "5-8", "9-16", "17+"]; EN = ["edge", "1 in", "2 in", ">=3 in"]
    for lab, m in (("ALL pairs", T.lowp >= 0), ("LOW-precision pairs (P < 0.9)", T.lowp == 1)):
        g = T[m].groupby(["Lb", "eb"])[["n", "hc", "hs", "hz"]].sum()
        g["centre_hit"] = g.hc / g.n; g["stroke_hit"] = g.hs / g.hz
        print(f"\n{lab}: production stroke sites by run length (consecutive wide rows) x distance to the run's edge")
        print("stroke hit share:"); print(g.stroke_hit.unstack().rename(index=dict(enumerate(LN)), columns=dict(enumerate(EN))).round(4).to_string())
        print("sites (thousands):"); print((g.n.unstack() / 1e3).rename(index=dict(enumerate(LN)), columns=dict(enumerate(EN))).round(0).to_string())
    g = T.groupby(["wb"])[["n", "hs", "hz"]].sum(); print("\nstroke hit by row width (<6, 6-12, 12-24, 24-48, >48):", (g.hs / g.hz).round(4).tolist(), "| sites (k):", (g.n / 1e3).round(0).tolist())
