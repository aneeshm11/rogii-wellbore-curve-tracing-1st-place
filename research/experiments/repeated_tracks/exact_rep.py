"""12-20: scans whose two neighbouring blocks are exact copies but that the whole-width rule misses: left border of the first copy and period from the column-wise match.
exact_rep.py <test|train> <localp table> <out json>   rule: match >= .99 both ways, excess over wrong shifts >= .15, period >= 300 px"""
import sys, json, os; os.environ.setdefault("RF_REP2", "0.7"); sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd, repfix
from lib import store
T = pd.read_parquet(sys.argv[2]).set_index("id"); R = repfix.load(); out = {}
for w, r in T[(T.pP >= 300) & (T.pm >= .99) & (T.pexc >= .15)].iterrows():
    if w in R and r.px0 < R[w]['x_off'] + 150: continue                       # flagged scans: only a wrong left border (copies that start beside another track) is corrected
    st = store.open_store(w); H, W, C = st.shape; im = np.concatenate([st.rows(int(H * f), int(H * f) + 512) for f in (.2, .4, .6, .8)]); st.close(); ink = im.min(2) < 150; ink = ink[ink.mean(1) < .6]; q = ink | np.roll(ink, 1, 1) | np.roll(ink, -1, 1); best = None
    for P in range(int(r.pP) - 3, int(r.pP) + 4):
        x = slice(int(r.px0), min(int(r.px0) + P, W - P)); s = float((ink[:, x] & ink[:, x.start + P:x.stop + P]).sum() / max(1, ink[:, x].sum()))
        if best is None or s > best[0]: best = (s, P)
    s, P = best; m = np.array([(ink[:, x] & q[:, x + P]).sum() / max(1, ink[:, x].sum()) if ink[:, x].sum() >= 3 else 1.0 for x in range(0, W - P)]); x = int(r.px0)
    while x > 0 and m[x - 1] >= .9: x -= 1
    xo = max(0, x - 1); out[w] = dict(P=int(P), W=int(W), x_off=int(xo), ncop=int(max(1, (W - xo + .15 * P) // P))); print(w, out[w], "exact match", round(s, 4), "columns left of the border match", np.round(m[max(0, x - 4):x], 2).tolist())
json.dump(out, open(sys.argv[3], "w")); print("added:", len(out))
