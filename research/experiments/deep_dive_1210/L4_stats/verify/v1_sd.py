"""VERIFY L4-F1 / F9 / F10-tail: independent recomputation (no import of the analyst's common.py) of
 - per-well SD of submission 15 under test-mode weights, SE(public-test), SE(public-private), SE(private-test)
 - per-well SD of paired differences for a few pairs, b12 SE of the reweighted difference
 - variance share of bw + pal wells in the reweighted estimator
 - tail: wells < 0.5, worst-k share of the reweighted loss
 - heavy-tail check: distribution of a 300-well public mean (resampling) vs the normal approximation
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data

D = "/workspace/scratch/dec/"
W = data.wells_table()
b12 = W[W.part == "b12"].set_index("id")
print("b12 wells", len(b12), b12["mode"].value_counts().to_dict())
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}
tot = sum(P.values()); P = {k: v / tot for k, v in P.items()}
print("test mode weights renormalised over b12 modes:", {k: round(v, 4) for k, v in P.items()})
ids = np.array(sorted(b12.index))
mode = b12.loc[ids, "mode"].values
n_m = pd.Series(mode).value_counts().to_dict()
w = np.array([P[m] / n_m[m] for m in mode]); w = w / w.sum()


def ld(tag):
    s = pd.read_parquet(D + tag + ".parquet")["s"]
    assert s.index.is_unique
    miss = set(ids) - set(s.index)
    assert not miss, (tag, len(miss))
    x = s.reindex(ids).values.astype(float)
    assert np.isfinite(x).all(), tag
    return x


def rw(x):
    return float(sum(P[m] * x[mode == m].mean() for m in P))


def mixsd(x):
    mu = (w * x).sum()
    return float(np.sqrt((w * (x - mu) ** 2).sum()))


def se_b12(x):  # stratified SE of the reweighted mean (within-mode variance)
    return float(np.sqrt(sum(P[m] ** 2 * x[mode == m].var(ddof=1) / (mode == m).sum() for m in P)))


b15 = ld("best15_f_0.35")
print(f"\nsub15: plain {b15.mean():.4f} reweighted {rw(b15):.4f}  (brief: 0.9193 / 0.9080)")
S = mixsd(b15)
N, n = 1000, 300
print(f"per-well SD under test-mode mixture S = {S:.4f}  (analyst 0.1604)")
print(f"SE(pub-test) = S*sqrt((1-n/N)/n) = {100*S*np.sqrt((1-n/N)/n):.3f} pt (analyst 0.77)")
print(f"SE(pub-priv) = S*sqrt(1/300+1/700) = {100*S*np.sqrt(1/300+1/700):.3f} pt (analyst 1.11)")
print(f"SE(priv-test) = S*sqrt((1-0.7)/700) = {100*S*np.sqrt(0.3/700):.3f} pt (analyst 0.33)")
# within-mode SD (stratified split)
wit = np.sqrt(sum(P[m] * b15[mode == m].var(ddof=0) for m in P))
print(f"within-mode SD {wit:.4f} -> SE(pub-test) if split stratified by mode {100*wit*np.sqrt(0.7/300):.3f} pt (analyst 0.76)")
for m in P:
    print(f"   {m}: n {int((mode==m).sum())}, mean {b15[mode==m].mean():.4f}, sd {b15[mode==m].std(ddof=1):.4f}")
print(f"b12 SE of the reweighted level (stratified) {100*se_b12(b15):.3f} pt (analyst t1b 1.106)")

# heavy tail: resample 300-well public sets with the test mode mix from b12 (with replacement), compare to normal
rng = np.random.default_rng(1)
cnt = {"bw": 58, "pal": 55, "rgb": 172, "rgba": 15}
idx = {m: np.where(mode == m)[0] for m in P}
R = 20000
pm = np.empty(R)
for r in range(R):
    pm[r] = sum(b15[rng.choice(idx[m], cnt[m])].sum() for m in P) / 300
z = (pm - pm.mean()) / pm.std()
print(f"\n300-well public mean, resampled (superpop): SD {100*pm.std():.3f} pt (normal approx S/sqrt(300) = {100*S/np.sqrt(300):.3f}); "
      f"skew {float(((z)**3).mean()):+.3f}, excess kurt {float((z**4).mean()-3):+.3f}; "
      f"p2.5/p97.5 z {np.percentile(z,2.5):+.2f}/{np.percentile(z,97.5):+.2f}")

pairs = [("d10 decoder sx25", "orcb_s2_0.35", "d10_sx25_0.35"), ("keep/drop bagging", "orcb_s2_0.35", "bag_sbag_0.35"),
         ("refit other folds", "ctrl_chk1_d10c_sA_0.35", "ctrl_chk1_d10c_sB_0.35"),
         ("bundle transplant F", "orcb_s2_0.35", "ctrl_s20s_d10r53f_sA_0.35"),
         ("d10 -> sub15", "orcb_s2_0.35", "best15_f_0.35"), ("sub9 -> d10", "s2_0.35", "orcb_s2_0.35"),
         ("c03 -> c04_st", "single_c03_0.35", "single_c04_st_0.35"), ("c04 vs c05", "single_c04_st_0.35", "single_c05_st_0.35"),
         ("e01 vs d10", "single_e01_0.35", "orcb_s2_0.35"), ("e01 vs sub15", "single_e01_0.35", "best15_f_0.35"),
         ("d10 vs d11 (L6v)", "L6v_s13s_d10_0.35", "L6v_s15s_d11_0.35"), ("d10 vs d12 (L6v)", "L6v_s13s_d10_0.35", "L6v_s15s_d12_0.35")]
print("\nPAIRED DIFFERENCES (pt): d_rew | per-well SD (mode mix) | SE on 300 (superpop) | b12 SE (stratified) | share of b12 variance from bw+pal")
rows = []
for lab, a, b in pairs:
    try:
        x = ld(b) - ld(a)
    except Exception as e:
        print("  skip", lab, e); continue
    sd = mixsd(x)
    v = {m: P[m] ** 2 * x[mode == m].var(ddof=1) / (mode == m).sum() for m in P}
    share = (v["bw"] + v["pal"]) / sum(v.values())
    rows.append(dict(pair=lab, d_rew=100 * rw(x), sd=100 * sd, se300=100 * sd / np.sqrt(300), se_b12=100 * se_b12(x), share_bwpal=share))
t = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# tail of submission 15
loss = (1 - b15) * w; L = loss.sum()
o = np.argsort(-loss)
print(f"\nreweighted loss {100*L:.2f} pt; wells < 0.5: {(b15 < 0.5).sum()} ({100*w[b15 < 0.5].sum():.1f} % of weight) hold {100*loss[b15 < 0.5].sum()/L:.1f} % of loss")
for k in (1, 5, 10):
    print(f"  worst {k}: {100*loss[o[:k]].sum():.2f} pt = {100*loss[o[:k]].sum()/L:.1f} %")
print("one zero well in bw / pal moves the reweighted level by", {m: round(100 * P[m] / n_m[m], 3) for m in P}, "pt (x its loss)")
