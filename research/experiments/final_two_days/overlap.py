"""paged scans: gap length and repeated strip at every page break (rows below the gap that repeat rows above it), labelled scans with their status and the test scans"""
import sys, pickle; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import store
X = "/workspace/scratch/fx"; p = pd.read_parquet(f"{X}/pagegap14.parquet").set_index("id"); bad = set(open(f"{X}/misplaced.txt").read().split()); q = p[(p.pshare >= .6) & (p.phit >= 2) & ((p.lmax >= 12) | (p.src == "test"))]
def one(w):
    st = store.open_store(w); H, W = st.shape[:2]; k = []
    for y in range(0, min(H, 60000), 8192): k.append((st.rows(y, min(H, y + 8192)).min(2) < 200).sum(1))
    k = np.concatenate(k); b = k <= .004 * W; e = np.flatnonzero(np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))); s, t = e[::2], e[1::2]; m = (t - s) >= 6; s, t = s[m], t[m]; R, G, C = [], [], []
    for a, z in zip(s, t):
        if a < 130 or z > H - 130: continue
        up = st.rows(int(a) - 120, int(a)).astype(np.float32).mean(2); dn = st.rows(int(z), int(z) + 120).astype(np.float32).mean(2); best = (0, -1.)
        for r in range(4, 90):                                   # the last r rows above the gap against the first r rows below it
            u, v = up[-r:], dn[:r]; u = u - u.mean(0, keepdims=True); v = v - v.mean(0, keepdims=True); n = np.sqrt((u ** 2).sum() * (v ** 2).sum())
            if n < 1: continue
            c = float((u * v).sum() / n)
            if c > best[1] + .01: best = (r, c)
        R.append(best[0]); C.append(best[1]); G.append(int(z - a))
    st.close(); ok = np.array(C) > .6; return w, int(len(G)), float(np.median(G)) if G else 0, float(np.median(np.array(R)[ok])) if ok.any() else 0., float(np.mean(ok)) if len(ok) else 0., float(np.median(C)) if C else 0.
if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool: r = pool.map(one, list(q.index), chunksize=1)
    d = pd.DataFrame(r, columns=["id", "breaks", "gap", "repeat", "share", "corr"]).set_index("id"); d = d.join(q[["src", "W", "H", "P"]]); d["shifted"] = ["test" if s == "test" else ("SHIFTED" if i in bad else "ok") for i, s in zip(d.index, d.src)]; print(d.sort_values(["shifted", "P", "gap"])[["shifted", "W", "H", "P", "breaks", "gap", "repeat", "share", "corr"]].round(2).to_string())
