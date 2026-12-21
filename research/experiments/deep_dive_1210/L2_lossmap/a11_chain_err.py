"""L2 lens: decision errors of submission 15 on b12 by CHAIN class (same curve across windows, column ch of the shared
table). FP = kept (f >= 0.35) & paired == 0; FN = not kept & paired == 1 (a dropped pairable candidate).
Chain classes: 'never annotated' (paired == 0 in all its counted windows), 'always annotated' (paired == 1 in all),
'mixed' (annotated in some windows only = ragged start / stop / pause). Impact of one error in a window ~ 0.5 / den
(official per-window denominator), weighted with the TEST (mode x fam) weight of the well / its number of windows."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250)
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "counted", "paired", "bestF", "ch", "length"])
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet")
win = pd.read_parquet(f"{OUT}/win_f_annot.parquet")[["id", "ya", "nwin", "den", "iw"]]
t = t[t.counted & t.paired.notna()].copy()
t["kept"] = t.f >= 0.35
t["FP"] = t.kept & (t.paired == 0); t["FN"] = ~t.kept & (t.paired == 1)
ch = t.groupby(["id", "ch"]).agg(n=("paired", "size"), npair=("paired", "sum"), nkept=("kept", "sum"))
ch["cls"] = np.where(ch.npair == 0, "never annotated", np.where(ch.npair == ch.n, "always annotated", "mixed"))
ch["kcls"] = np.where(ch.nkept == 0, "never kept", np.where(ch.nkept == ch.n, "always kept", "mixed kept"))
t = t.merge(ch[["cls", "kcls", "n"]].rename(columns={"n": "ch_n"}), left_on=["id", "ch"], right_index=True)
t = t.merge(win, on=["id", "ya"], how="left").merge(v[["w_test"]], left_on="id", right_index=True)
t["imp"] = np.where(t.den > 0, 0.5 / t.den, 0) * t.w_test / t.nwin * 100      # approx test pts per error
print(f"counted labelled candidates {len(t)}, FP {int(t.FP.sum())}, FN {int(t.FN.sum())}; approx test pts FP {t.imp[t.FP].sum():.3f}, FN {t.imp[t.FN].sum():.3f}")
for e in ["FP", "FN"]:
    s = t[t[e]]
    o = s.groupby(["cls", "kcls"]).agg(errors=("imp", "size"), chains=("ch", lambda x: 0), test_pts=("imp", "sum"))
    o["chains"] = s.groupby(["cls", "kcls"]).apply(lambda x: x[["id", "ch"]].drop_duplicates().shape[0])
    o["share"] = o.test_pts / o.test_pts.sum()
    print(f"\n== {e} by chain class (annotation status of the chain x keep status of the chain) =="); print(o.round(3).to_string())
# whole-curve errors: FP on chains never annotated and kept everywhere / FN on chains always annotated and never kept
wc_fp = t[t.FP & (t.cls == "never annotated")]; wc_fn = t[t.FN & (t.cls == "always annotated")]
mx = t[(t.FP | t.FN) & (t.cls == "mixed")]
print(f"\nwhole-curve-type errors (chain never annotated -> FP, or always annotated -> FN): {wc_fp.imp.sum() + wc_fn.imp.sum():.3f} test pts;"
      f" errors on MIXED chains (annotated only in part of the well): {mx.imp.sum():.3f} test pts")
# inside mixed chains: is the error at the chain's annotation boundary (window next to a window with the other status)?
t = t.sort_values(["id", "ch", "ya"])
t["prev_p"] = t.groupby(["id", "ch"]).paired.shift(1); t["next_p"] = t.groupby(["id", "ch"]).paired.shift(-1)
t["at_bnd"] = (t.prev_p.notna() & (t.prev_p != t.paired)) | (t.next_p.notna() & (t.next_p != t.paired))
m = t[(t.FP | t.FN) & (t.cls == "mixed")]
print(f"mixed-chain errors at an annotation boundary of their chain: {m.imp[m.at_bnd].sum():.3f} pts; away from a boundary: {m.imp[~m.at_bnd].sum():.3f} pts")
print("bestF of FP candidates on mixed chains (do they half-trace something?):", m[m.FP].bestF.describe().round(2).to_dict())
# concentration of whole-curve errors
wcw = pd.concat([wc_fp, wc_fn]).groupby("id").imp.sum().sort_values(ascending=False)
print(f"whole-curve errors: {len(wcw)} wells; top-10 wells hold {wcw.head(10).sum() / wcw.sum():.1%}:", wcw.head(10).round(3).to_dict())
