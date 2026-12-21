"""VERIFY L4-F7: (1) the threshold / weight variants in pw/ reproduce submission 15 at 0.35 / 2:1:1:1:1;
(2) oracle per-mode best threshold / weighting vs current (b12, test-mode weighted);
(3) public-only probing of per-mode knobs (fresh code, superpopulation bootstrap of a 300-well public set);
(4) group-swap probing with an equally good second pipeline (per-well random role swap, as the analyst), public gain only,
    with public and private drawn INDEPENDENTLY (no shared wells -> no duplicate artefact) and board rounding to 4 decimals."""
import sys, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"; PW = "/workspace/scratch/diag/L4_stats/pw/"
W = data.wells_table(); b12 = W[W.part == "b12"].set_index("id")
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}; t_ = sum(P.values()); P = {k: v / t_ for k, v in P.items()}
ids = np.array(sorted(b12.index)); mode = b12.loc[ids, "mode"].values; idx = {m: np.where(mode == m)[0] for m in P}
def ld(path): return pd.read_parquet(path)["s"].reindex(ids).values.astype(float)
def rw(x): return float(sum(P[m] * x[mode == m].mean() for m in P))
b15 = ld(D + "best15_f_0.35.parquet"); p35 = ld(PW + "w21111_t0.35.parquet")
print(f"(1) pw w21111_t0.35 vs dec best15_f: max |diff| {np.abs(b15 - p35).max():.2e}, rew {rw(p35):.4f} vs {rw(b15):.4f}")
taus = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
VT = np.vstack([ld(PW + f"w21111_t{t:.2f}.parquet") for t in taus])
wn = sorted(os.path.basename(f)[:-14] for f in glob.glob(PW + "w*_t0.35.parquet")); VW = np.vstack([ld(PW + f"{w}_t0.35.parquet") for w in wn])
for lab, V, base in (("thresholds", VT, taus.index(0.35)), ("weightings", VW, wn.index("w21111"))):
    mm = {m: V[:, idx[m]].mean(1) for m in P}
    best = sum(P[m] * mm[m].max() for m in P); cur = sum(P[m] * mm[m][base] for m in P)
    glob_best = max(sum(P[m] * mm[m][k] for m in P) for k in range(len(V)))
    print(f"(2) {lab}: current {100*cur:.3f}, best global {100*glob_best:.3f} ({100*(glob_best-cur):+.3f} pt), best per mode {100*best:.3f} ({100*(best-cur):+.3f} pt); "
          f"spread of global settings {100*min(sum(P[m]*mm[m][k] for m in P) for k in range(len(V))):.2f}-{100*glob_best:.2f}")
rng = np.random.default_rng(5)
cnt = {"bw": 58, "pal": 55, "rgb": 172, "rgba": 15}
R = 6000
for lab, V, base in (("thresholds", VT, taus.index(0.35)), ("weightings", VW, wn.index("w21111"))):
    mm = {m: V[:, idx[m]].mean(1) for m in P}
    pg = np.empty(R); tg = np.empty(R)
    for r in range(R):
        ch = {}; g = 0.0
        for m in P:
            j = rng.choice(idx[m], cnt[m]); pmm = V[:, j].mean(1); k = int(pmm.argmax()); ch[m] = k
            g += cnt[m] * (pmm[k] - pmm[base]) / 300
        pg[r] = g; tg[r] = sum(P[m] * (mm[m][ch[m]] - mm[m][base]) for m in P)
    print(f"(3) per-mode {lab} tuned on public ({(len(V)-1)*4} subs): public gain {100*pg.mean():+.3f} pt, true/private gain {100*tg.mean():+.3f} pt")
# (4) group swap
E = ld(D + "single_e01_0.35.parquet"); d0 = E - b15
cnt_prv = {"bw": 135, "pal": 130, "rgb": 399, "rgba": 36}
def draw(cnt_):
    j = np.concatenate([rng.choice(idx[m], cnt_[m]) for m in P]); return j
for G in (6, 16, 64):
    res = []
    for r in range(3000):
        jp = draw(cnt); sp = rng.random(300) < 0.5          # public wells and their random role swap
        a_pub = np.where(sp, E[jp], b15[jp]); dp = np.where(sp, -d0[jp], d0[jp])
        gp = rng.integers(0, G, 300)
        sA = a_pub.mean(); dpub = np.bincount(gp, weights=dp, minlength=G) / 300
        shown = np.round(sA + dpub, 4) - np.round(sA, 4) > 0
        jq = draw(cnt_prv); sq = rng.random(700) < 0.5; dq = np.where(sq, -d0[jq], d0[jq]); gq = rng.integers(0, G, 700)
        dprv = np.bincount(gq, weights=dq, minlength=G) / 700
        res.append((dpub[shown].sum(), dprv[shown].sum()))
    res = 100 * np.array(res)
    print(f"(4) group swap, equal-quality independent B, {G} submissions: public gain {res[:,0].mean():+.3f} pt (p90 {np.percentile(res[:,0],90):+.3f}), private {res[:,1].mean():+.3f} pt")
