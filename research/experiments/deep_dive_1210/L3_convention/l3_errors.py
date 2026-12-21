"""Are the model's whole-chain mistakes family conventions (the matched chains of the other wells of the family carry
the TRUE label) or per-well deviations (the matched chains carry the model's decision)? Fused table, S3all matches of
step 1 (references: labelled chains of the other wells; also restricted to substantial references n >= 3)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet")
c = l3lib.chain_table(t, score_cols=["f"]); nw = t.groupby("id").nw_sc.first(); c["wt"] = c.nl / c.id.map(nw).clip(lower=1)
fk = l3lib.family_keys(c.id.unique()); c["fam0"] = c.id.map(fk.fam0); c["fam_tr"] = c.id.map(fk.fam_tr)
lab = (c.nl > 0).values
fam_wells = {f: list(w) for f, w in c.groupby("fam0").id.unique().items() if len(w) >= 3}
for refmin in (1, 3):
    bm = lab & (c.n.values >= refmin)
    pm = l3lib.pair_matches(c, "fam0", "S3all", fam_wells, b_mask=bm)
    pm = pm[lab[pm.ia.values]]
    for thr in (0.75, 1.0, 1.5, 2.0):
        m = pm[pm.d <= thr]
        g = m.assign(yb=c.y.values[m.ib]).groupby("ia").agg(rate=("yb", "mean"), nref=("yb", "size"))
        tg = c.loc[g.index].copy(); tg["rate"] = g.rate.values; tg["nref"] = g.nref.values
        dec = (tg.f_dl >= 0.5).astype(float); wrong = dec != tg.y
        for name, sel in (("model-wrong chains", wrong), ("model-right chains", ~wrong)):
            s = tg[sel]
            if len(s) == 0: continue
            # share of the matched references that carry the TRUE label of the target chain
            true_share = np.average(np.where(s.y == 1, s.rate, 1 - s.rate), weights=s.wt)
            maj_true = np.average(((s.rate >= 0.5) == (s.y == 1)).astype(float), weights=s.wt)
            print(f"refs n>={refmin} thr {thr:4.2f} | {name:18s} {len(s):5d} chains w {s.wt.sum():7.2f} | matched refs carrying the TRUE label {true_share:.3f} | majority = truth {maj_true:.3f} | median refs {np.median(s.nref):.0f}")
        # wrongly kept vs wrongly dropped separately
        for name, sel in (("  kept, not annotated", wrong & (dec == 1)), ("  dropped, annotated", wrong & (dec == 0))):
            s = tg[sel]
            if len(s) == 0: continue
            true_share = np.average(np.where(s.y == 1, s.rate, 1 - s.rate), weights=s.wt)
            print(f"      {name:22s} {len(s):5d} chains w {s.wt.sum():6.2f} | matched refs carrying the TRUE label {true_share:.3f}")
