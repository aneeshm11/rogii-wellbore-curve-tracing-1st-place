"""VERIFY L4-F10: per-well oracle choice among existing (non-label) variants; worst wells under every variant; the
TIFF-resolution-tag statement (no analyst script produced it); expected count of catastrophic public wells."""
import sys, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"; PW = "/workspace/scratch/diag/L4_stats/pw/"
W = data.wells_table(); b12 = W[W.part == "b12"].set_index("id")
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}; t_ = sum(P.values()); P = {k: v / t_ for k, v in P.items()}
ids = np.array(sorted(b12.index)); mode = b12.loc[ids, "mode"].values
n_m = pd.Series(mode).value_counts().to_dict(); w = np.array([P[m] / n_m[m] for m in mode]); w /= w.sum()
def ld(path): return pd.read_parquet(path)["s"].reindex(ids).values.astype(float)
b15 = ld(D + "best15_f_0.35.parquet")
CUT = 1796860800  # 2026-12-10 00:00 UTC, as the analyst
excl = ("or_", "orc2", "orcb_orc", "gtmask", "apply_insample", "trim_", "L")
allf = [f for f in glob.glob(D + "*.parquet") if os.path.getmtime(f) < CUT]
tags = [os.path.basename(f)[:-8] for f in allf]
keep = [t for t in tags if not t.startswith(excl) and "oracle" not in t]
print(f"dec files before 12-10: {len(tags)}; kept as non-oracle: {len(keep)}; excluded: {sorted(set(tags) - set(keep))}")
V = {t: ld(D + t + ".parquet") for t in keep}
V["best15_f_0.35"] = b15
for f in glob.glob(PW + "*.parquet"):
    V["pw_" + os.path.basename(f)[:-8]] = ld(f)
M = np.vstack(list(V.values())); names = list(V.keys())
print("n variants", len(names))
best = M.max(0)
print(f"sub15 reweighted {100*(w*b15).sum():.2f}; per-well max over all {100*(w*best).sum():.2f} ({100*(w*(best-b15)).sum():+.2f} pt)")
# conservative family: singles + production pipelines + the 25 threshold / weight variants only
cons = [n for n in names if n.startswith(("single_", "pw_")) or n in ("orcb_s2_0.35", "s2_0.35", "best15_f_0.35", "base_0.35", "wide3_0.35")]
bc = np.vstack([V[n] for n in cons]).max(0)
print(f"per-well max over {len(cons)} production-like files: {100*(w*(bc-b15)).sum():+.2f} pt")
# how the per-well max grows with the number of variants (noise-driven part): random subsets
rng = np.random.default_rng(0)
for k in (5, 20, 80, 160, len(names)):
    g = [100 * (w * (M[rng.choice(len(names), k, replace=False)].max(0) - b15)).sum() for _ in range(50)]
    print(f"   random {k:3d} variants: per-well max gain {np.mean(g):+.2f} pt")
o = np.argsort(b15)[:10]
print("\nworst 10 wells of sub15: id | sub15 | max over all variants | mode")
for i in o:
    print(f"  {ids[i]} | {b15[i]:.3f} | {best[i]:.3f} | {mode[i]}")
print("wells <= 0.22 under every variant:", int((best <= 0.22).sum()), "| exactly 0 under every variant:", int((best == 0).sum()),
      "| sub15 exactly 0:", int((b15 == 0).sum()))
# expected public wells below 0.2 at the test mix
for thr in (0.2, 0.5):
    e = sum(300 * P[m] * (b15[mode == m] < thr).mean() for m in P)
    print(f"expected public wells (of 300) with sub15 score < {thr}: {e:.1f}")
# TIFF resolution tags
T = pd.read_parquet("/workspace/scratch/tiff/tags.parquet").set_index("id")
hr = T.has_res.reindex(ids).fillna(-1).values
print(f"\nhas_res in b12: {(hr == 1).sum()} of {len(ids)} wells ({100*(hr == 1).mean():.1f} %), share of reweighted weight {100*w[hr == 1].sum():.1f} %")
loss = (1 - b15) * w
print(f"share of reweighted loss on has_res wells {100*loss[hr == 1].sum()/loss.sum():.1f} %")
bad = best <= 0.22
print("has_res among wells <= 0.22 under every variant:", int((hr[bad] == 1).sum()), "of", int(bad.sum()))
te = data.test_table().set_index("id")
hte = T.has_res.reindex(te.index)
print(f"has_res share: test {100*(hte == 1).mean():.1f} % (n={int(hte.notna().sum())}); b12 plain {100*(hr == 1).mean():.1f} %")
tr = W[W.part != "b12"].set_index("id"); htr = T.has_res.reindex(tr.index)
print(f"has_res share in training batches b01-b11: {100*(htr == 1).mean():.1f} %")
