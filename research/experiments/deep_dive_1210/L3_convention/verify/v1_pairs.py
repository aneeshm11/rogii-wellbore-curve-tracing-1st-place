"""VERIFY L3-F5/F6/F7/F8/F10: independent recomputation of the paired per-well differences from the analyst's
per-well official-metric files (my own reweighting code, not rib_pair.py), group splits, and the family-absent penalty.
Also: correlation of the per-well differences across variants in the "no family refs" control group (is the control
one shared draw or independent draws?)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
P = data.TEST_MODE_P
w = data.wells_table().set_index("id")
tt = data.test_table()


def load(name):
    return pd.read_parquet(D + f"L3_{name}_0.35.parquet").s


def summ(a, b, mask=None):
    ids = a.index.intersection(b.index)
    a = a[ids]; b = b[ids]
    if mask is not None:
        mask = mask.reindex(ids).fillna(False).astype(bool); a = a[mask]; b = b[mask]
    d = (b - a)
    mode = w["mode"].reindex(d.index)
    # reweighted: each mode gets weight P[mode] split equally over its wells; renormalised over the modes present
    nm = mode.value_counts()
    wt = mode.map(lambda m: P[m] / nm[m]).astype(float); wt = wt / wt.sum()
    dm = float((wt * d).sum()); se_w = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum()))
    return dict(n=len(d), plain=d.mean() * 100, se=d.std(ddof=1) / np.sqrt(len(d)) * 100, rw=dm * 100, se_rw=se_w * 100,
                lev_a=a.mean(), lev_b=b.mean(), rlev_a=float((wt * a).sum()), rlev_b=float((wt * b).sum()))


def fmt(r):
    return f"n {r['n']:3d} | plain {r['plain']:+.3f} +- {r['se']:.3f} | rw {r['rw']:+.3f} +- {r['se_rw']:.3f} | levels {r['lev_a']:.4f}->{r['lev_b']:.4f} rw {r['rlev_a']:.4f}->{r['rlev_b']:.4f}"


base = load("k15_s2")
ids = base.index
# families of the b12 wells: W x mode; number of OTHER b12 wells in the family; training wells of the family
wt_ = w.loc[ids]
fam = wt_.W.astype(str) + "_" + wt_["mode"]
nfam = fam.map(fam.value_counts()) - 1
tr = w[~w.part.isin(["b12"])]
trc = (tr.W.astype(str) + "_" + tr["mode"]).value_counts()
fam_tr = fam.map(trc).fillna(0).astype(int)
print(f"b12 wells {len(ids)} | parts of train table: {sorted(w.part.unique())}")
print(f"wells with >= 1 other b12 well of the family {int((nfam >= 1).sum())} | without {int((nfam == 0).sum())} | unfamiliar (<20 train wells) {int((fam_tr < 20).sum())} | zero train wells {int((fam_tr == 0).sum())}")
groups = {"all": None, "has refs": nfam >= 1, "no refs": nfam == 0, "refs&unfam": (nfam >= 1) & (fam_tr < 20), "refs&fam": (nfam >= 1) & (fam_tr >= 20)}
print("\n== well-fold k-shot variants vs L3_k15_s2 (analyst baseline)")
for v in ["k15_k15_L1", "k15_k15_L3", "k15_k15_Lall", "k15_k15_V1", "k15_k15_V3", "k15_k15_Vall", "k15_k15_Pall", "x_x_Xall", "orc15_orc_all", "orc15_orc_conv", "orc15_orc_vote", "orc15_naive_conv",
          "orc075_orc_conv", "orc075_orc_vote", "orc30_orc_conv", "orc30_orc_vote"]:
    b = load(v)
    for g, m in groups.items():
        if g != "all" and not v.startswith("k15") and not v.startswith("x_"):
            continue
        print(f"{v:18s} {g:11s} {fmt(summ(base, b, m))}")
print("\n== leave-family-out variants vs L3_lfo_s_lfo")
lb = load("lfo_s_lfo")
for v in ["lfo_lfo_L3", "lfo_lfo_Lall", "lfo_lfo_Vall", "lfo_lfo_Pall"]:
    b = load(v)
    for g, m in groups.items():
        print(f"{v:18s} {g:11s} {fmt(summ(lb, b, m))}")
print("\n== family-absent penalty: s_lfo (family-grouped folds) vs s2 (well folds)")
for g, m in {"all": None, "unfamiliar (<20)": fam_tr < 20, "familiar (>=20)": fam_tr >= 20, "zero train wells": fam_tr == 0,
             "has b12 refs": nfam >= 1, "no b12 refs": nfam == 0}.items():
    print(f"  {g:18s} {fmt(summ(base, lb, m))}")
# is the no-refs control one shared draw? per-well differences across variants, correlation
ctrl = nfam[nfam == 0].index
M = pd.DataFrame({v: (load(v) - base).reindex(ctrl) * 100 for v in ["k15_k15_L1", "k15_k15_L3", "k15_k15_Lall", "k15_k15_V1", "k15_k15_V3", "k15_k15_Vall", "k15_k15_Pall"]})
C = M.corr().values
print(f"\nno-refs control ({len(ctrl)} wells): mean pairwise correlation of per-well differences across the 7 variants {C[np.triu_indices(7, 1)].mean():.3f} | "
      f"wells moved |d| > 0.2 pt in >= 1 variant: {int((M.abs() > 0.2).any(axis=1).sum())} | mean of the 7-variant average {M.mean(axis=1).mean():+.3f} +- {M.mean(axis=1).std() / np.sqrt(len(M)):.3f}")
print("largest control movers (pt):")
print(M.assign(avg=M.mean(axis=1)).sort_values("avg").iloc[[0, 1, 2, -3, -2, -1]].round(2).to_string())
