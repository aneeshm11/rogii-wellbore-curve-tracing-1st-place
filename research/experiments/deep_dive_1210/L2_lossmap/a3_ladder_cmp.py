"""L2 lens, item 1: oracle ladder of submission 15 (fused) vs d10 single model, per mode, plain / mode-reweighted /
test (mode x fam) reweighted; per-well paired comparison of every rung."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
VARS = ["base", "-xleak", "-off", "-dup", "-partial", "+dropped", "selection", "bestdup", "geometry", "sel+geo", "sel+geo+cover"]
lf = pd.read_parquet(f"{OUT}/ladder_f/ladder_f_0.35.parquet")
ld = pd.read_parquet("/workspace/rogii/work/runs/merged/s13s_d10/val/ladder_s2_0.35.parquet")
v = pd.read_parquet(f"{OUT}/perwell_b12.parquet")
print("windows fused / d10:", len(lf), len(ld), "| wells", lf.id.nunique(), ld.id.nunique())
pf = lf.groupby("id")[VARS].mean(); pdd = ld.groupby("id")[VARS].mean()
pf["cover"] = pf["sel+geo+cover"] - pf["sel+geo"]; pdd["cover"] = pdd["sel+geo+cover"] - pdd["sel+geo"]
common_ids = pf.index.intersection(pdd.index); print("common wells", len(common_ids))
pf = pf.loc[common_ids]; pdd = pdd.loc[common_ids]
mode = v.loc[common_ids, "mode"]

# test (mode x fam5) weight per b12 well (same borrowing rule as a2: rgba/0 -> rgba <20; gray -> fam bin over all modes)
_, t, _ = tables()
w = pd.Series(0.0, index=v.index)
unf = lambda f: f in ("0", "1-4", "5-19")
for (mo, fb), n_te in t.groupby(["mode", "fam"], observed=True).size().items():
    idx = v.index[(v["mode"] == mo) & (v.fam == fb)]
    if len(idx) == 0:
        idx = v.index[(v["mode"] == mo) & (v.fam.map(unf) == unf(fb))]
    if len(idx) == 0:
        idx = v.index[v.fam == fb]
    w[idx] += n_te / len(t) / len(idx)
assert abs(w.sum() - 1) < 1e-9
w.rename("w_test").to_frame().to_parquet(f"{OUT}/w_test_fam5.parquet")
wm = pd.Series({i: data.TEST_MODE_P[m] / (mode == m).sum() for i, m in mode.items()}); wm /= wm.sum()


def summ(p, name):
    bym = p.groupby(mode)[VARS + ["cover"]].mean()
    out = bym.copy()
    out.loc["ALL plain"] = p[VARS + ["cover"]].mean()
    out.loc["MODE-REW"] = (p[VARS + ["cover"]].mul(wm, axis=0)).sum()
    out.loc["TEST-REW(mode x fam)"] = (p[VARS + ["cover"]].mul(w.loc[p.index], axis=0)).sum()
    return out


sf = summ(pf, "fused"); sd = summ(pdd, "d10")
print("\n== FUSED (submission 15) ladder levels ==="); print(sf.round(4).to_string())
print("\n== d10 ladder levels ==="); print(sd.round(4).to_string())
gain = lambda s: pd.DataFrame({v_: s[v_] - s["base"] for v_ in VARS[1:]})
gf = gain(sf) * 100; gd = gain(sd) * 100
print("\n== gain of each repair alone (pts), FUSED ==="); print(gf.round(2).to_string())
print("\n== gain of each repair alone (pts), d10 ==="); print(gd.round(2).to_string())
print("\n== change fused - d10 of the LEVEL (pts) ==="); print(((sf - sd) * 100).round(2).to_string())
print("\n== change fused - d10 of the GAP (pts; negative = gap shrank) ==="); print((gf - gd).round(2).to_string())
# blocks: decisions = selection - base; tracing = sel+geo - selection; coverage = sel+geo+cover - sel+geo
for nm, s in (("fused", sf), ("d10", sd)):
    b = pd.DataFrame({"base": s["base"], "decisions": s["selection"] - s["base"], "tracing|decisions": s["sel+geo"] - s["selection"],
                      "coverage": s["sel+geo+cover"] - s["sel+geo"], "tracing alone": s["geometry"] - s["base"]})
    b.iloc[:, 1:] *= 100
    print(f"\n== blocks ({nm}): decisions -> tracing -> coverage (pts) ==="); print(b.round(3).to_string())
# per-well paired change of base and of the decision gap
d_base = (pf["base"] - pdd["base"]) * 100; d_gap = ((pf["selection"] - pf["base"]) - (pdd["selection"] - pdd["base"])) * 100
d_sel = (pf["selection"] - pdd["selection"]) * 100; d_cov = (pf["cover"] - pdd["cover"]) * 100; d_geo = ((pf["geometry"] - pf["base"]) - (pdd["geometry"] - pdd["base"])) * 100
print(f"\nper-well paired (fused - d10): base mean {d_base.mean():+.3f} pts (better {int((d_base > 0.1).sum())} / worse {int((d_base < -0.1).sum())} wells by >0.1 pt)")
print(f"  selection-oracle level {d_sel.mean():+.3f}; decision gap {d_gap.mean():+.3f}; tracing gap {d_geo.mean():+.3f}; coverage gap {d_cov.mean():+.3f}")
print("  top-10 wells of the base gain hold", f"{d_base.sort_values(ascending=False).head(10).sum() / d_base.sum():.2f}", "of the net base gain")
print(pd.concat([d_base.rename("d_base"), d_gap.rename("d_decgap"), d_geo.rename("d_trgap"), d_cov.rename("d_covgap"), mode], axis=1)
      .sort_values("d_base").iloc[np.r_[0:8, -8:0]].round(2).to_string())
pf.to_parquet(f"{OUT}/ladder_pw_fused.parquet"); pdd.to_parquet(f"{OUT}/ladder_pw_d10.parquet")
