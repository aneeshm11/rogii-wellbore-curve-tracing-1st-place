"""VERIFY L8-4: is the deficit of scanned / unfamiliar wells 'coverage, tracing and zero-score wells, not keep/drop'?
Uses the oracle ladder of the FUSED pipeline (submission 15, f >= 0.35) already computed by lens L2
(/workspace/scratch/diag/L2_lossmap/ladder_f/ladder_f_0.35.parquet; same f column, checked identical).
Per well = mean over scored windows (as the metric); per cell = mean over wells.  For every cell: base, gain of each oracle
repair alone, and the deficit against rgb-familiar decomposed in the order selection -> geometry -> coverage.
Also re-derives the analyst's candidate-level calibration numbers (calib_mode.py) and per-well count of zero wells.
Light job."""
import numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
A = "/workspace/scratch/diag/L8_testside"; S = "/workspace/scratch/diag/shared"
d = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/ladder_f/ladder_f_0.35.parquet")
sv = pd.read_parquet(f"{A}/wellstats_val.parquet")
V = ["base", "-xleak", "-off", "-dup", "-partial", "+dropped", "selection", "geometry", "sel+geo", "sel+geo+cover"]
pw = d.groupby("id")[V].mean()
pw["s"] = sv.s.reindex(pw.index); pw["mode"] = sv["mode"].reindex(pw.index); pw["unf"] = sv.unf.reindex(pw.index)
print(f"ladder base vs official per-well score: corr {pw[['base', 's']].corr().iloc[0, 1]:.4f}, mean {pw.base.mean():.4f} vs {pw.s.mean():.4f}")
pw["scan"] = np.where(pw["mode"].isin(["bw", "pal"]), "scan", "rgbx")
pw["cellA"] = pw.scan + "_" + np.where(pw.unf == 1, "unf", "fam")
pw["cellB"] = pw["mode"] + "_" + np.where(pw.unf == 1, "unf", "fam")
for cell in ("mode", "cellA", "cellB"):
    g = pw.groupby(cell)[V].mean(); g.insert(0, "n", pw.groupby(cell).size())
    gain = g[V[1:]].sub(g.base, axis=0)
    print(f"\n== by {cell}: base and gain of each repair alone (points of the per-well mean x100)")
    out = pd.concat([g[["n", "base"]], (gain * 100).round(2)], axis=1)
    print(out.round(4).to_string())
# deficit decomposition against rgb(a)-familiar, ordered selection -> geometry -> coverage
g = pw.groupby("cellA")[V].mean()
ref = g.loc["rgbx_fam"]
print("\n== deficit vs rgb/rgba-familiar, decomposed (points): selection | geometry (after selection) | coverage (after both)")
for c in g.index:
    x = g.loc[c]; tot = ref.base - x.base
    sel = tot - (ref.selection - x.selection); geo = (ref.selection - x.selection) - (ref["sel+geo"] - x["sel+geo"]); cov = ref["sel+geo"] - x["sel+geo"] - (ref["sel+geo+cover"] - x["sel+geo+cover"])
    rest = ref["sel+geo+cover"] - x["sel+geo+cover"]
    print(f"  {c:9s} deficit {tot * 100:+.2f} = selection {sel * 100:+.2f} + geometry {geo * 100:+.2f} + coverage {cov * 100:+.2f} + rest {rest * 100:+.2f}")
g = pw.groupby("mode")[V].mean(); ref = g.loc["rgb"]
for c in g.index:
    x = g.loc[c]; tot = ref.base - x.base
    sel = tot - (ref.selection - x.selection); geo = (ref.selection - x.selection) - (ref["sel+geo"] - x["sel+geo"]); cov = ref["sel+geo"] - x["sel+geo"] - (ref["sel+geo+cover"] - x["sel+geo+cover"])
    print(f"  {c:9s} (vs rgb) deficit {tot * 100:+.2f} = selection {sel * 100:+.2f} + geometry {geo * 100:+.2f} + coverage {cov * 100:+.2f}")
# alternative order: geometry first
g = pw.groupby("cellA")[V].mean(); ref = g.loc["rgbx_fam"]
print("  (order geometry -> selection -> coverage):")
for c in g.index:
    x = g.loc[c]; tot = ref.base - x.base
    geo = tot - (ref.geometry - x.geometry); sel = (ref.geometry - x.geometry) - (ref["sel+geo"] - x["sel+geo"]); cov = ref["sel+geo"] - x["sel+geo"] - (ref["sel+geo+cover"] - x["sel+geo+cover"])
    print(f"  {c:9s} deficit {tot * 100:+.2f} = geometry {geo * 100:+.2f} + selection {sel * 100:+.2f} + coverage {cov * 100:+.2f}")
# per annotated curve error counts by cell
d["cellA"] = d.id.map(pw.cellA)
cnt = d.groupby("cellA")[["fp_xleak", "fp_off", "fp_dup", "fp_partial", "fn_dropped", "fn_nocand"]].sum().div(d.groupby("cellA").n_g.sum(), axis=0)
cnt["n_g_per_win"] = d.groupby("cellA").n_g.mean()
print("\n== per annotated curve: false positives / false negatives by cell (+ annotated curves per scored window)"); print(cnt.round(4).to_string())
# zero / near-zero wells
pw["zero"] = pw.s < 0.3
print("\n== wells with s < 0.3 by cell: " + str(pw.groupby("cellA").zero.agg(["sum", "mean"]).round(3).to_dict()))
print("   loss share of s<0.3 wells by cell: " + str(((1 - pw.s) * pw.zero).groupby(pw.cellA).sum().div((1 - pw.s).groupby(pw.cellA).sum()).round(3).to_dict()))
# re-derive the calibration table of calib_mode.py
v = pd.read_parquet(f"{S}/best_val_table.parquet", columns=["id", "f", "paired", "counted", "bestF", "mode_id"])
v = v[v.counted & v.paired.notna()].copy(); v["cellA"] = v.id.map(pw.cellA)
k = v[v.f >= 0.35]; dr = v[v.f < 0.35]
r = pd.DataFrame({"n_kept": k.groupby("cellA").size(), "mean_f": k.groupby("cellA").f.mean(), "kept_prec": k.groupby("cellA").paired.mean(),
                  "dropped_paired": dr.groupby("cellA").paired.mean(),
                  "recall_lost_to_drop": dr.groupby("cellA").paired.sum() / (k.groupby("cellA").paired.sum() + dr.groupby("cellA").paired.sum())})
# per-well kept precision (well-averaged, as the metric averages wells)
kw = k.groupby("id").paired.mean(); r["kept_prec_wellavg"] = kw.groupby(kw.index.map(pw.cellA)).mean()
print("\n== calibration re-derived (candidate-weighted and well-averaged):"); print(r.round(3).to_string())
