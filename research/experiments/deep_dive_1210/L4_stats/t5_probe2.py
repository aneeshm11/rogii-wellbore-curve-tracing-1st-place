"""L4 task 5 addendum: group-swap probing when B is as good as A on average (centred=True: per-well random swap of the roles of A and B, so both have the same expected score and realistic per-well differences),
and the ceiling of ANY public-only well choice between A and B (oracle: knows the public wells and per-well outcomes)."""
import numpy as np, pandas as pd
from common import *
rng = np.random.default_rng(12)
mode = B12.loc[IDS, "mode"].values; idx = {m: np.where(mode == m)[0] for m in MODES}
cnt_t = {"bw": 193, "pal": 185, "rgb": 571, "rgba": 51}
A = load("best15_f_0.35").values
rows = []
for labB, tagB in (("d10 single", "orcb_s2_0.35"), ("sub9 pair", "s2_0.35"), ("c01_r3", "single_c01_r3_0.35"), ("e01 ConvNeXt-B (independent)", "single_e01_0.35")):
    B = load(tagB).values.copy()
    for centred in (False, True):
        d0 = B - A
        dd = (np.abs(d0) / 2) if centred else d0                                     # E[max(0, d)] = |d|/2 under a random swap
        oracle = sum(PM[m] * np.maximum(dd[idx[m]], 0).mean() for m in MODES)     # per-well best of A/B on public wells
        for G in (6, 16, 64, 300):
            res = []
            for r in range(2000):
                test = np.concatenate([rng.choice(idx[m], size=cnt_t[m], replace=True) for m in MODES]); rng.shuffle(test)
                grp = rng.integers(0, G, size=1000)
                if centred:   # equal-quality pair: per-well random swap of the roles of A and B, re-drawn every replicate
                    sw = rng.random(len(A)) < 0.5
                    Aref = np.where(sw, B, A); d = np.where(sw, A, B) - Aref
                else:
                    Aref = A; d = d0
                sA = Aref[test[:300]].mean()
                dpub = np.bincount(grp[:300], weights=d[test[:300]], minlength=G) / 300
                dprv = np.bincount(grp[300:], weights=d[test[300:]], minlength=G) / 700
                shown = np.round(sA + dpub, 4) - np.round(sA, 4) > 0
                res.append((dpub[shown].sum(), dprv[shown].sum()))
            res = 100 * np.array(res)
            rows.append(dict(B=labB, centred=centred, oracle_public_only_pt=100 * oracle, submissions=G, public_gain_pt=res[:, 0].mean(),
                             private_gain_pt=res[:, 1].mean()))
t = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}")); t.to_csv("t5_probe_swap2.csv", index=False)
