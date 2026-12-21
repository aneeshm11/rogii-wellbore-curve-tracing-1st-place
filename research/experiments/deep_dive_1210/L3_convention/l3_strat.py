"""Does the family convention carry information about the label BEYOND the model's own score? d10 table, labelled rows,
strata of the production score s2. In each stratum: paired share, AUC of the convention (traced share of the matched
chains in the other family wells, labels) and of the allowed vote (chain-mean s2 of the matched chains) for the label.
Also the coin-flip reference for the oracle gate: share of wrong rows a fair coin would 'fix'."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
R = "/workspace/rogii/work/runs/merged/"
b = pd.read_parquet(R + "s13s_d10/val/cands_s2.parquet")
c = l3lib.chain_table(b, score_cols=["s2"])
nwork = (b.ng_win.fillna(0) > 0).groupby([b.id, b.ch]).sum()
c["nwork"] = nwork.reindex(pd.MultiIndex.from_frame(c[["id", "ch"]])).values
c["yref"] = np.where(c.nwork > 0, c.npair / np.maximum(c.nwork, 1), np.nan)
fk = l3lib.family_keys(c.id.unique()); c["fam"] = c.id.map(fk.fam0)
fam_w = {f: sorted(w) for f, w in c.groupby("fam").id.unique().items() if len(w) >= 2}
pm = l3lib.pair_matches(c, "fam", "S3all", fam_w, b_mask=(c.n >= 2).values)
key = {(i, ch): j for j, (i, ch) in enumerate(zip(c.id.values, c.ch.values))}
ci = np.array([key[(i, ch)] for i, ch in zip(b.id.values, b.ch.values)])
lab = (b.counted & b.paired.notna()).values; y = b.paired.values; s = b.s2.values
for thr in (1.5, 3.0):
    m = pm[pm.d <= thr].copy(); m["yl"] = c.yref.values[m.ib]; m["vs"] = c.s2_m.values[m.ib]
    g = m.groupby("ia").agg(conv=("yl", "mean"), vote=("vs", "mean"))
    conv = g.conv.reindex(range(len(c))).values[ci]; vote = g.vote.reindex(range(len(c))).values[ci]
    print(f"== thr {thr}")
    for lo, hi in ((0, 0.05), (0.05, 0.35), (0.35, 0.65), (0.65, 0.95), (0.95, 1.01)):
        k = lab & (s >= lo) & (s < hi) & (conv == conv)
        if k.sum() < 50 or len(np.unique(y[k])) < 2:
            continue
        print(f"  s2 in [{lo:.2f},{hi:.2f}) rows {int(k.sum()):6d} paired {y[k].mean():.3f} | AUC within stratum: convention(labels) {roc_auc_score(y[k], conv[k]):.3f}  "
              f"vote(scores) {roc_auc_score(y[k], vote[k]):.3f}  own s2 {roc_auc_score(y[k], s[k]):.3f}")
    wrong = lab & ((s >= 0.35) != (y == 1)) & (conv == conv)
    print(f"  wrong rows with a convention {int(wrong.sum())}: convention = truth {np.mean((conv[wrong] >= 0.5) == (y[wrong] == 1)):.3f} | vote = truth {np.mean((vote[wrong] >= 0.35) == (y[wrong] == 1)):.3f} | fair coin 0.500")
