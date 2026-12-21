"""VERIFY the interpretation of L3-F3 ('wrongly kept curves are types traced in ~77 % of the family's other wells: the
annotator deviated'): what is the annotated share of the matched references for ALL target chains (base rate), and
for targets by their own label? If the wrongly-kept chains' 77 % equals the base rate of matched references, the
references carry no type-specific information for them."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet")
c = l3lib.chain_table(t, score_cols=["f"]); nw = t.groupby("id").nw_sc.first(); c["wt"] = c.nl / c.id.map(nw).clip(lower=1)
fk = l3lib.family_keys(c.id.unique()); c["fam0"] = c.id.map(fk.fam0)
lab = (c.nl > 0).values
fam_wells = {f: list(w) for f, w in c.groupby("fam0").id.unique().items() if len(w) >= 3}
bm = lab & (c.n.values >= 3)
pm = l3lib.pair_matches(c, "fam0", "S3all", fam_wells, b_mask=bm); pm = pm[lab[pm.ia.values]]
m = pm[pm.d <= 1.0]
g = m.assign(yb=c.y.values[m.ib]).groupby("ia").agg(rate=("yb", "mean"))
tg = c.loc[g.index].copy(); tg["rate"] = g.rate.values
dec = (tg.f_dl >= 0.5).astype(float); wrong = dec != tg.y
W = lambda s, col="rate": np.average(s[col], weights=s.wt)
print(f"targets {len(tg)}: annotated share of matched refs, all targets {W(tg):.3f} | targets with y=1 {W(tg[tg.y == 1]):.3f} | y=0 {W(tg[tg.y == 0]):.3f}")
print(f"  kept & y=1 (right) {W(tg[(dec == 1) & (tg.y == 1)]):.3f} | kept & y=0 (wrongly kept) {W(tg[(dec == 1) & (tg.y == 0)]):.3f} | dropped & y=0 (right) {W(tg[(dec == 0) & (tg.y == 0)]):.3f} | dropped & y=1 (wrongly dropped) {W(tg[(dec == 0) & (tg.y == 1)]):.3f}")
print(f"  annotated share of ALL substantial labelled reference chains (n>=3) in these families: {np.average(c.y.values[bm & c.fam0.isin(fam_wells).values], weights=c.wt.values[bm & c.fam0.isin(fam_wells).values]):.3f}")
