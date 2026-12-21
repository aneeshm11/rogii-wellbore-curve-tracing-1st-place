"""exact left border and period of every flagged repeated-track scan (column-wise match), compared with the rule's x_off / P"""
import sys, os; os.environ["RF_REP2"] = "0.7"; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd, repfix
from multiprocessing import get_context
from lib import store
D = "/workspace/scratch/dup"; R = repfix.load(); T = pd.concat([pd.read_parquet(f"{D}/localp_{s}.parquet").assign(src=s) for s in ("test", "train")]).set_index("id")
def one(w):
    info = R[w]; st = store.open_store(w); H, W, C = st.shape; im = np.concatenate([st.rows(int(H * f), int(H * f) + 512) for f in (.15, .3, .45, .6, .75, .88)]); st.close(); ink = im.min(2) < 150; ink = ink[ink.mean(1) < .6]; q = ink | np.roll(ink, 1, 1) | np.roll(ink, -1, 1); P0 = int(info["P"]); best = None
    for P in range(P0 - 3, P0 + 4):
        if W - P < 40: continue
        s = float((ink[:, :W - P] & ink[:, P:]).sum() / max(1, ink[:, :W - P].sum()))
        if best is None or s > best[0]: best = (s, P)
    s, P = best; n = ink[:, :W - P].sum(0); m = (ink[:, :W - P] & q[:, P:]).sum(0) / np.maximum(1, n); good = (m >= .9) | (n < 3)
    lw = min(60, P // 4); run = np.convolve((m * (n >= 3)), np.ones(lw), "valid") / np.maximum(1, np.convolve((n >= 3).astype(float), np.ones(lw), "valid")); cand = np.flatnonzero((run >= .93) & (np.convolve((n >= 3).astype(float), np.ones(lw), "valid") >= .3 * lw))          # first stretch of columns that all reappear P px to the right
    if len(cand) == 0: return w, W, P0, info["x_off"], info["ncop"], P, -1, 0, round(s, 3)
    x = int(cand[0]) + lw // 2
    while x > 0 and good[x - 1]: x -= 1
    e = x                                                              # end of the matching stretch -> number of copies
    last = int(np.flatnonzero(good & (n >= 3))[-1]) if (good & (n >= 3)).any() else x; nc = max(1, int(round((min(W, last + P) - x) / P)))
    return w, W, P0, info["x_off"], info["ncop"], P, x, nc, round(s, 3)
if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool: r = pool.map(one, sorted(R), chunksize=2)
    d = pd.DataFrame(r, columns=["id", "W", "P_rule", "x_rule", "n_rule", "P", "x", "n", "match"]).set_index("id"); d["src"] = T.src.reindex(d.index); d["part"] = T.part.reindex(d.index) if "part" in T else ""; d["dx"] = d.x - d.x_rule; d.to_parquet(f"{D}/border_all.parquet"); print(len(d), "flagged scans | border agrees within 8 px:", int((d.dx.abs() <= 8).sum())); print(d[(d.dx.abs() > 8) | (d.n != d.n_rule) | ((d.P - d.P_rule).abs() > 2)].to_string())
