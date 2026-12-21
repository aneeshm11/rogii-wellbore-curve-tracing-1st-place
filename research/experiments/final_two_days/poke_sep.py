"""can the curves of unannotated tracks be recognised without labels?  features of every kept curve from the fused dump (first-stage zone head etc.)"""
import sys, os, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V
L = V.L


def one(wid):
    out = []
    for w in L.windows_of(wid, V.KM[wid]):
        ks = np.flatnonzero(w["prob"] >= 0.35); zc = np.asarray(w["zcol"], float) if "zcol" in w and np.size(w["zcol"]) else None
        for k in ks:
            lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0)
            if len(r) < 6: continue
            c = (lo[r] + hi[r]) / 2; med = np.median(c); q1, q9 = np.quantile(c, [.1, .9]); row = [wid, int(w["ya"]), int(k), float(w["zfrac"][k]), float(w["qual"][k]), float(w["msc"][k]), len(r), float(q9 - q1) * 2, float(c.max() - c.min()) * 2]
            if zc is not None:
                s = len(zc) and (2 * c / max(1, 1)); st = 8 if len(zc) else 1; ix = np.clip((2 * c / 8).astype(int), 0, len(zc) - 1); z = zc[ix]; row += [float(np.median(z)), float(z.mean()), float((z >= .5).mean()), float(zc[np.clip(int(2 * med / 8), 0, len(zc) - 1)]), float(zc.max()), len(zc)]
            else: row += [np.nan] * 6
            out.append(row)
    return out


if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "k", "zfrac", "qual", "msc", "nrow", "spread", "range", "z_med", "z_mean", "z_in", "z_home", "z_max", "nz"])
    p = pd.concat([pd.read_parquet(f"/workspace/scratch/fx/pokes_{i}.parquet") for i in range(2)]); m = p.merge(d, on=["id", "ya", "k"]); m["cls"] = np.where(m.st == "paired", "paired", np.where(m.share <= .3, np.where(m.st == "idle", "idle", "dip"), "spurious inside")); m.to_parquet("/workspace/scratch/fx/poke_tab.parquet")
    pd.set_option("display.width", 250); print(m.groupby("cls")[["f", "zfrac", "z_home", "z_mean", "z_in", "z_max", "qual", "msc", "range", "nz"]].median().round(3).to_string())
    for c in ("f", "zfrac", "z_home", "z_mean", "z_in"):
        a = m[m.cls == "dip"][c].values; b = m[m.cls == "paired"][c].values; s = np.sort(b); print(f"{c:8s} AUC dip below paired {1 - np.searchsorted(s, a, 'right').mean() / len(s):.3f} | cut that loses 0.3 % of the correct curves ({np.quantile(b, .003):.3f}) catches {np.mean(a <= np.quantile(b, .003)):.2f} of the dips; 1 % ({np.quantile(b, .01):.3f}): {np.mean(a <= np.quantile(b, .01)):.2f}")
    print(f"{time.time() - t0:.0f}s")
