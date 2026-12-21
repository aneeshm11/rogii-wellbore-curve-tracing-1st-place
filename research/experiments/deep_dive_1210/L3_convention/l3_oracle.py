"""Upper bounds for family conventions on the d10 table (production s2 = fixed-fold baseline), scored later with the
official metric (tools/dec_eval.py). Per chain, the family "convention" = majority over the OTHER wells of the family
(W x mode, >= 2 wells) of the traced share of the matched chain (S3all, distance <= THR, references with >= 2 windows).
Columns (keep if >= 0.35):
  s2           production scores
  orc_all      every labelled row set to its label (perfect keep/drop on counted rows; unlabelled rows untouched)
  orc_conv     oracle gate: a labelled row is set to its label only where the decision is wrong AND the family
               convention says the truth (the most any convention-based feature could fix)
  orc_vote     the same gate with the allowed vote (chain-mean s2 of the matched chains >= 0.35 in the majority)
  naive_conv   follow the convention blindly: every row of a chain whose convention disagrees with its decision is
               flipped (keep <-> drop); rows of chains without matches untouched
  python l3_oracle.py [thr]"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
os.environ.setdefault("FAM_SET", "all")
import stage2, l3lib
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
R = "/workspace/rogii/work/runs/merged/"; OUT = "/workspace/scratch/diag/L3_convention/"
b = pd.read_parquet(R + "s13s_d10/val/cands_s2.parquet")
c = l3lib.chain_table(b, score_cols=["s2"])
nwork = (b.ng_win.fillna(0) > 0).groupby([b.id, b.ch]).sum()
c["nwork"] = nwork.reindex(pd.MultiIndex.from_frame(c[["id", "ch"]])).values
c["yref"] = np.where(c.nwork > 0, c.npair / np.maximum(c.nwork, 1), np.nan)
fk = l3lib.family_keys(c.id.unique()); c["fam"] = c.id.map(fk.fam0)
fam_w = {f: sorted(w) for f, w in c.groupby("fam").id.unique().items() if len(w) >= 2}
pm = l3lib.pair_matches(c, "fam", "S3all", fam_w, b_mask=(c.n >= 2).values)
m = pm[pm.d <= THR].copy(); m["yl"] = c.yref.values[m.ib]; m["vs"] = c.s2_m.values[m.ib]
g = m.groupby("ia").agg(conv=("yl", "mean"), vote=("vs", lambda x: float((x >= 0.35).mean())), nref=("yl", "size"))
c["conv"] = g.conv.reindex(c.index).values; c["vote"] = g.vote.reindex(c.index).values
key = {(i, ch): j for j, (i, ch) in enumerate(zip(c.id.values, c.ch.values))}
ci = np.array([key[(i, ch)] for i, ch in zip(b.id.values, b.ch.values)])
conv = c.conv.values[ci]; vote = c.vote.values[ci]
dec = (b.s2.values >= 0.35); lab = (b.counted & b.paired.notna()).values; y = b.paired.values
wrong = lab & (dec != (y == 1))
out = b[["id", "ya", "k", "s2"]].copy()
setv = lambda s, mask: np.where(mask, np.where(y == 1, 0.99, 0.01), s)
out["orc_all"] = setv(b.s2.values, lab)
out["orc_conv"] = setv(b.s2.values, wrong & (conv == conv) & ((conv >= 0.5) == (y == 1)))
out["orc_vote"] = setv(b.s2.values, wrong & (vote == vote) & ((vote >= 0.5) == (y == 1)))
cdec = conv >= 0.5
flip = (conv == conv) & (cdec != dec)
out["naive_conv"] = np.where(flip, np.where(cdec, 0.99, 0.01), b.s2.values)
out.to_parquet(OUT + f"oracle_t{THR}.parquet")
print(f"thr {THR}: labelled rows {lab.sum()}, wrong {wrong.sum()} | convention available for {np.mean(conv[lab] == conv[lab]):.3f} of labelled rows | "
      f"wrong rows the convention would fix {int((wrong & (conv == conv) & ((conv >= 0.5) == (y == 1))).sum())} "
      f"(vote: {int((wrong & (vote == vote) & ((vote >= 0.5) == (y == 1))).sum())}) | naive flips {int(flip.sum())} rows, of them labelled right->wrong {int((flip & lab & ~wrong).sum())}, wrong->right {int((flip & lab & wrong).sum())}")
