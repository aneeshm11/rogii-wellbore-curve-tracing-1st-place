"""L7 / M3: how large can a PUBLIC-board gap between two pipelines be by the luck of the 300-well public draw?
Uses per-well official scores on the 415 held-out wells of several of our own pipelines (dec/*.parquet, column s),
mode-reweighted to the test mix by resampling wells with test-mode weights. Light CPU script."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
pipes = {"best15 (sub15 fusion)": "best15_f_0.35", "d10 single": "d10_base_0.35", "base (older)": "base_0.35",
         "lc_a01 (early model)": "lc_a01_1.0_0.35", "c03 (12-05 model)": "c03_-0.5_0.4_0.3"}
S = pd.DataFrame({k: pd.read_parquet(D + v + ".parquet")["s"] for k, v in pipes.items()}).dropna()
wells = data.wells_table().set_index("id"); m = wells.loc[S.index, "mode"]
p_b12 = m.value_counts(normalize=True); w = m.map(lambda x: data.TEST_MODE_P.get(x, 0) / p_b12[x]).values; w = w / w.sum()
print("wells", len(S)); print("plain means:", S.mean().round(4).to_dict())
print("reweighted means:", {k: round(float((S[k] * w).sum()), 4) for k in S})
print("per-well SD of score (reweighted):", {k: round(float(np.sqrt((w * (S[k] - (S[k] * w).sum()) ** 2).sum())), 3) for k in S})
rng = np.random.default_rng(0)
ref = "best15 (sub15 fusion)"
print("\nPaired difference ref - other: per-well SD and the SD of (public 300 mean - full 1000 mean) of that difference")
for k in S:
    if k == ref: continue
    d = (S[ref] - S[k]).values
    mu = float((d * w).sum()); sd = float(np.sqrt((w * (d - mu) ** 2).sum()))
    # simulate a 1000-well test from the reweighted b12 wells, split 300/700, read public and private gaps
    pub, prv = [], []
    for _ in range(4000):
        idx = rng.choice(len(d), 1000, p=w); perm = rng.permutation(1000)
        pub.append(d[idx[perm[:300]]].mean()); prv.append(d[idx[perm[300:]]].mean())
    pub, prv = np.array(pub) * 100, np.array(prv) * 100
    print(f"{ref} - {k:22s}: true gap {mu*100:+.2f} pt | per-well SD {sd*100:.1f} pt | public-gap SD {pub.std():.2f} pt | "
          f"P(public gap <= 0) {np.mean(pub <= 0):.3f} | corr(public, private gap) {np.corrcoef(pub, prv)[0,1]:+.2f}")
# One pipeline's own public-vs-private noise (per-well SD of the score itself, split noise)
x = S[ref].values; pubs = []
for _ in range(4000):
    idx = rng.choice(len(x), 1000, p=w); perm = rng.permutation(1000)
    pubs.append(x[idx[perm[:300]]].mean() - x[idx[perm[300:]]].mean())
print(f"\nsame pipeline, public(300) minus private(700) mean: SD {np.std(pubs)*100:.2f} pt (absolute-level luck of the public draw)")
# winner's curse: best of K submissions whose TRUE scores are equal but whose public readings differ by paired noise
for sd_pair in (0.05, 0.10, 0.20):
    for K in (10, 30, 60):
        mx = rng.normal(0, sd_pair, size=(20000, K)).max(1)
        print(f"selection inflation, paired public-noise SD {sd_pair:.2f} pt, best of {K:2d} equal-true submissions: +{mx.mean():.2f} pt")
