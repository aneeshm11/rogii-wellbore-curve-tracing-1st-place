"""Agreement of matched chains split by family familiarity (training wells of the family < 20 vs >= 20), from the
saved step-1 matches (S3all, labelled references incl. fragments) and also with substantial references (n >= 3).
  python l3_agree_bins.py <table.parquet> <tag>"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
tab, tag = sys.argv[1], sys.argv[2]
t = pd.read_parquet(tab)
c = l3lib.chain_table(t); nw = t.groupby("id").nw_sc.first(); c["wt"] = c.nl / c.id.map(nw).clip(lower=1)
fk = l3lib.family_keys(c.id.unique()); c["fam0"] = c.id.map(fk.fam0); c["fam_tr"] = c.id.map(fk.fam_tr); c["mode"] = c["mode"]
lab = (c.nl > 0).values
fam_w = {f: list(w) for f, w in c.groupby("fam0").id.unique().items() if len(w) >= 3}
def kap(ya, yb, w):
    w = w / w.sum(); po = (w * (ya == yb)).sum(); p1 = (w * ya).sum(); p2 = (w * yb).sum(); pe = p1 * p2 + (1 - p1) * (1 - p2)
    return po, pe, (po - pe) / max(1e-9, 1 - pe)
for refmin in (1, 3):
    pm = l3lib.pair_matches(c, "fam0", "S3all", fam_w, b_mask=lab & (c.n.values >= refmin))
    pm = pm[lab[pm.ia.values]]
    for thr in (0.5, 1.0, 1.5):
        m = pm[pm.d <= thr]
        ft = c.fam_tr.values[m.ia]; md = c["mode"].values[m.ia]
        for name, sel in (("fam_tr < 20", ft < 20), ("fam_tr >= 20", ft >= 20), ("bw+pal", np.isin(md, ["bw", "pal"])), ("rgb+rgba", np.isin(md, ["rgb", "rgba"]))):
            mm = m[sel]
            if len(mm) < 50: continue
            ya = c.y.values[mm.ia]; yb = c.y.values[mm.ib]; w = c.wt.values[mm.ia]
            po, pe, k = kap(ya, yb, w)
            # how many families / wells
            print(f"refs n>={refmin} thr {thr:3.1f} | {name:12s} | families {mm.fam.nunique():3d} wells {mm.A.nunique():4d} pairs {len(mm):7d} | agreement {po:.3f} chance {pe:.3f} kappa {k:.3f}")
