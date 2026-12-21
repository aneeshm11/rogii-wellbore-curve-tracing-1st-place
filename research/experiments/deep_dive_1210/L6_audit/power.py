#!/usr/bin/env python
"""L6 audit: statistical power of the b12 harness, measured from existing per-well official scores.

For pairs of per-well result files (official metric, same 415 held-out wells) compute the paired difference, its
per-well SD, SE (plain and test-mode-reweighted) and the minimum detectable effect at 80 % power / two-sided 5 %
(MDE = 2.8 SE), overall and inside the sub-groups the log argued about (palette 25, 1-bit 31, unfamiliar 73).
Reads only /workspace/scratch/dec/*.parquet (column s, index id). Light: seconds, < 1 GB.
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data

D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id")
tr = w[w.part != "b12"]
fam_cnt = tr.groupby(["W", "mode"]).size()
b12 = w[w.part == "b12"].copy()
b12["fam"] = [int(fam_cnt.get((r.W, r.mode), 0)) for r in b12.itertuples()]
P = data.TEST_MODE_P


def load(name):
    return pd.read_parquet(D + name).s


def rw_weights(ids):
    mode = b12["mode"].reindex(ids)
    n_m = mode.value_counts()
    wt = np.array([P[m] / n_m[m] for m in mode])
    return wt / wt.sum()


def stats(a, b, mask=None):
    ids = a.index.intersection(b.index)
    a = a[ids]; b = b[ids]
    d = (b - a)
    if mask is not None:
        m = mask.reindex(ids).fillna(False).values
        d = d[m]; ids = ids[m]
    n = len(d)
    sd = d.std()
    se = sd / np.sqrt(n)
    wt = rw_weights(ids)
    dm = float((d * wt).sum())
    se_w = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum()))
    return n, d.mean() * 100, sd * 100, se * 100, dm * 100, se_w * 100


pairs = [
    ("lineage: c03_long -> c04_st (self-training)", "single_c03_0.35.parquet", "single_c04_st_0.35.parquet"),
    ("lineage: c03_long -> c10_long (+24k supervised)", "single_c03_0.35.parquet", "single_c10_long_0.35.parquet"),
    ("lineage: c10_long -> c11_st (self-training)", "single_c10_long_0.35.parquet", "single_c11_st_0.35.parquet"),
    ("twins: c04_st vs c05_st", "single_c04_st_0.35.parquet", "single_c05_st_0.35.parquet"),
    ("aug: c03_long -> g01_noaug", "single_c03_0.35.parquet", "single_g01_noaug_0.35.parquet"),
    ("independent: c03_long vs e01_cnb", "single_c03_0.35.parquet", "single_e01_0.35.parquet"),
    ("c01_r3 -> c03_long", "single_c01_r3_0.35.parquet", "single_c03_0.35.parquet"),
    ("d10 single (ctrl) -> best fusion 15", "ctrl_s13s_d10_s0_0.35.parquet", "best15_f_0.35.parquet"),
    ("keep/drop bagging (same folds)", "bag_s0_0.35.parquet", "bag_sbag_0.35.parquet"),
    ("text features (same folds)", "text_s0_0.35.parquet", "text_sX_0.35.parquet"),
    ("tags features (same folds)", "tags_s0_0.35.parquet", "tags_sG_0.35.parquet"),
    ("mode-out keep/drop proxy", "modeout_s0_0.35.parquet", "modeout_sX_0.35.parquet"),
]

groups = {
    "all": None,
    "palette": (b12["mode"] == "pal"),
    "1-bit": (b12["mode"] == "bw"),
    "unfamiliar(<20)": (b12["fam"] < 20),
    "familiar(>=20)": (b12["fam"] >= 20),
}
out = []
for lab, fa, fb in pairs:
    if not (os.path.exists(D + fa) and os.path.exists(D + fb)):
        print("missing", fa, fb); continue
    a = load(fa); b = load(fb)
    for g, m in groups.items():
        n, dmean, sd, se, dmw, sew = stats(a, b, m)
        out.append(dict(pair=lab, group=g, n=n, diff_plain=dmean, sd_well=sd, se_plain=se, mde80_plain=2.8 * se,
                        diff_rw=dmw, se_rw=sew, mde80_rw=2.8 * sew))
df = pd.DataFrame(out)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(df.round(3).to_string(index=False))
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "power.csv"), index=False)
print()
print("b12 group sizes:", {g: int(m.sum()) if m is not None else len(b12) for g, m in groups.items()})
# public board: 300 wells drawn with the test mode mix -> SE of one board score and of a paired difference
s15 = load("best15_f_0.35.parquet").reindex(b12.index)
print("per-well SD of best15 scores (plain): %.3f" % s15.std())
