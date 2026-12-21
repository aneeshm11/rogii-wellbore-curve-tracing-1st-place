"""which curves beyond a strip border still count as spurious after the split, and the depth of the true zone edge relative to our cut"""
import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); SPEC = json.loads(sys.argv[1]); sys.argv = ["x"]
import numpy as np, pandas as pd, os
from multiprocessing import get_context
import fastscore as FS
V, M, L = FS.V, FS.M, FS.L; X = "/workspace/scratch/fx"; PR = pd.read_parquet(f"{X}/rd/pairs.parquet", columns=["id", "ya", "k"]); PS = {(a, int(b), int(c)) for a, b, c in PR.itertuples(index=False)}
def one(wid):
    f = f"{X}/strip_pw/{wid}.npy"
    if not os.path.exists(f): return []
    p = np.load(f); p = p[p[:, 4] >= .25]; z = np.asarray(M._parse_zone(FS.SOL[wid][1]), float); out = []
    for ya, k, side, cut, q in p:
        zc = z[(z[:, 3] > ya) & (z[:, 1] < ya + 1600)]
        if len(zc) == 0: continue
        e = cut + 26 if side == 1 else cut - 26; ed = [a for a in zc[:, 0] if -60 < e - a < 60] if side == 1 else [b for b in zc[:, 2] if -60 < b - e < 60]
        out.append((wid, int(ya), int(k), int(side), float(min((e - a) if side == 1 else (b - e) for a, b in [(x0, x1) for x0, _, x1, _ in zc] if True) if not ed else (min(abs(e - a) for a in ed))), (wid, int(ya), int(k)) in PS, len(ed) > 0))
    return out
if __name__ == "__main__":
    FS.prep()
    with get_context("fork").Pool(6) as pool: r = [x for a in pool.map(one, sorted(FS.SOL), chunksize=4) for x in a]
    d = pd.DataFrame(r, columns=["id", "ya", "k", "side", "depth", "matched", "edge"]); d.to_parquet(f"{X}/comb_why.parquet"); u = d[~d.matched & d.edge]; print("strips at p >= .25:", len(d), "| unmatched curves with a zone edge within 60 px of their extreme:", len(u)); print("depth of the zone edge behind the curve's extreme, quantiles:", u.depth.quantile([0, .05, .1, .25, .5, .75, .9, .95, 1]).round(1).tolist()); print(u.groupby("id").depth.agg(["size", "median", "max"]).round(1).sort_values("size", ascending=False).head(16).to_string())
