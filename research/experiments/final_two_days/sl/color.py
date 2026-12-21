"""ink colour under straight annotated curve-windows (res <= 8 px), missed and found"""
import sys; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["x"]
import numpy as np, pandas as pd, math
from multiprocessing import get_context
import variants_g1 as V
from lib import store
L = V.L; M = L.official(); d = pd.read_parquet("/workspace/scratch/fx/sl/gt_b12.parquet"); d = d[d.res <= 8]; S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
def one(wid):
    q = d[d.id == wid]; G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float); st = store.open_store(wid); H, W = st.shape[:2]; out = []
    if len(q) > 40: q = pd.concat([q[~q.hit], q[q.hit].sample(min(20, int(q.hit.sum())), random_state=0)]).drop_duplicates(["ya", "j"])
    for ya, g in q.groupby("ya"):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc); im = st.rows(int(ya), int(min(H, ya + 1600))); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3]
        for r in g.itertuples():
            p = G[r.j].pts; p = p[np.linspace(0, len(p) - 1, min(len(p), 800)).astype(int)]; y = np.clip(np.rint(p[:, 1] - ya).astype(int), 0, im.shape[0] - 1); x = np.rint(p[:, 0]).astype(int); best = np.full(len(y), 255.0); col = np.zeros((len(y), 3))
            for dx in range(-3, 4):
                c = im[y, np.clip(x + dx, 0, W - 1)].astype(float); m = c.min(1); b = m < best; best[b] = m[b]; col[b] = c[b]
            far = np.concatenate([im[y, np.clip(x + dx, 0, W - 1)] for dx in (-9, -8, 8, 9)]).astype(float).min(1); ink = best < 200; sat = (col.max(1) - col.min(1)); md = np.median(col[ink], 0) if ink.sum() > 10 else np.array([255, 255, 255.]); out.append((wid, int(ya), r.j, r.hit, r.lo, r.res, float(ink.mean()), float(np.median(sat[ink])) if ink.sum() > 10 else 0.0, *md.tolist(), float((far < 200).mean())))
    st.close(); return out
if __name__ == "__main__":
    with get_context("fork").Pool(9) as pool: r = [x for a in pool.map(one, sorted(d.id.unique()), chunksize=1) for x in a]
    t = pd.DataFrame(r, columns=["id", "ya", "j", "hit", "lo", "res", "ink", "sat", "r", "g", "b", "side"]); t.to_parquet("/workspace/scratch/fx/sl/color.parquet"); t["kind"] = np.where(t.ink < .35, "no ink", np.where(t.sat >= 60, "coloured", np.where(t[["r", "g", "b"]].max(axis=1) < 110, "black", "grey/pale"))); z = t[~t.hit]; print(pd.DataFrame({"missed": z.groupby("kind").size(), "missed_pt": z.groupby("kind").lo.sum(), "found": t[t.hit].groupby("kind").size()}).round(3).to_string()); g = z[z.kind == "coloured"].groupby("id").agg(n=("lo", "size"), pt=("lo", "sum"), r=("r", "median"), g=("g", "median"), b=("b", "median"), ink=("ink", "median")).sort_values("pt", ascending=False); print(g.head(20).round(3).to_string())
