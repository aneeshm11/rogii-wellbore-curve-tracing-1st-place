"""Diagnostic: are kept-but-unannotated curves 'backup' copies (same shape, other scale) of another kept curve?
For every window of the b12 best fused table: kept candidates (f >= 0.35), centre trajectory x(row) from the dump;
for each kept candidate the max |Pearson r| with any OTHER kept candidate over >= 100 common rows, and that partner's
fused score. Compared between paired (annotated) and unpaired kept candidates.
  bash cpu.sh 8 shape_corr.py"""
import sys, time
sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import infer

PRED = "/workspace/scratch/diag/shared/best_val"
T = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "paired", "counted"])
TAB = {wid: g for wid, g in T.groupby("id")}


def one(wid):
    g = TAB[wid]; ws = infer.load_dump(f"{PRED}/{wid}.npz"); out = []
    for w in ws:
        gw = g[g.ya == w["ya"]]
        kept = gw[gw.f >= 0.35]
        if len(kept) < 2:
            for r in kept.itertuples():
                out.append((wid, int(w["ya"]), int(r.k), float(r.f), r.paired, bool(r.counted), np.nan, np.nan, np.nan, 0))
            continue
        cx = {}; ok = {}
        for k in kept.k.astype(int):
            lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32)
            ok[k] = lo >= 0; cx[k] = lo + hi
        ks = list(cx)
        for r in kept.itertuples():
            k = int(r.k); best = 0.0; bf = np.nan; slope = np.nan; ncm = 0
            for k2 in ks:
                if k2 == k:
                    continue
                m = ok[k] & ok[k2]
                if m.sum() < 100:
                    continue
                a = cx[k][m]; b = cx[k2][m]
                if a.std() < 1.0 or b.std() < 1.0:
                    continue
                c = float(np.corrcoef(a, b)[0, 1])
                if abs(c) > abs(best):
                    best = c; bf = float(kept[kept.k == k2].f.iloc[0]); slope = float(a.std() / b.std()); ncm = int(m.sum())
            out.append((wid, int(w["ya"]), k, float(r.f), r.paired, bool(r.counted), best, bf, slope, ncm))
    return out


if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(TAB), chunksize=2)
    D = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "k", "f", "paired", "counted", "r", "f_partner", "scale", "n_common"])
    D.to_parquet("/workspace/scratch/g1/dc/shape_corr.parquet")
    D = D[D.counted & D.paired.notna()].copy(); D["paired"] = D.paired.astype(bool)
    D["rb"] = pd.cut(D.r.abs(), [-0.01, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0])
    print(f"kept counted candidates {len(D)} | paired share {D.paired.mean():.3f} | {time.time() - t0:.0f}s")
    print(D.groupby("rb", observed=True).agg(n=("paired", "size"), paired=("paired", "mean"), f_mean=("f", "mean")).round(3).to_string())
    hi = D[D.r.abs() >= 0.95]
    print("|r| >= 0.95: weaker of the two (f < partner f) paired share", round(hi[hi.f < hi.f_partner].paired.mean(), 3), "n", int((hi.f < hi.f_partner).sum()),
          "| stronger", round(hi[hi.f >= hi.f_partner].paired.mean(), 3), "n", int((hi.f >= hi.f_partner).sum()))
    print("unpaired kept with |r| >= 0.95:", int((~hi.paired).sum()), "of all unpaired kept", int((~D.paired).sum()))
