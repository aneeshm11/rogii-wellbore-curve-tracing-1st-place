"""CPU: does prediction quality depend on the row position inside the 1600-row window?  (training crops are 1024 rows,
inference windows 1664 rows.)   bash cpu.sh 8 tools/row_profile.py <pred_dir> <table.parquet> <col> <tau>
For every INTERIOR scored window (annotated curves also in the window above and below): 1-px points of the kept
predictions and of the annotated curves, clipped exactly as the metric does; per 100-row bin of the window:
  miss  = share of annotated points farther than 4 px from every kept prediction
  false = share of predicted points farther than 4 px from every annotated curve"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2

PRED, TAB, COL, TAU = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
NB = 16


def one(a):
    wid, g = a
    try:
        m = mt.M()
        ws = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        G_all = m._Parts(mt.to_arrays(curves))
        wins = [(int(ya), zc) for ya, zc in mt.windows(zone)]
        has = {ya: bool(G_all.window(zc)) for ya, zc in wins}
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()}
        out = np.zeros((4, NB))                      # annotated points, missed, predicted points, false
        for ya, zc in wins:
            if not (has.get(ya) and has.get(ya - 1600) and has.get(ya + 1600)):
                continue
            G = G_all.window(zc); w = ws.get(ya)
            gp = np.concatenate([c.pts for c in G])
            pp = []
            if w is not None:
                for k in range(len(w["prob"])):
                    if km.get((ya, k), 0.0) < TAU: continue
                    parts = stage2.decode(w, k)
                    if not parts: continue
                    arr = mt.to_arrays([parts])
                    if not arr: continue
                    c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                    if c is not None: pp.append(c.pts)
            gb = np.clip(((gp[:, 1] - ya) / (1600 / NB)).astype(int), 0, NB - 1)
            out[0] += np.bincount(gb, minlength=NB)
            if pp:
                pp = np.concatenate(pp)
                dg, _ = cKDTree(pp).query(gp, distance_upper_bound=4.0 + 1e-9)
                out[1] += np.bincount(gb[~np.isfinite(dg)], minlength=NB)
                pb = np.clip(((pp[:, 1] - ya) / (1600 / NB)).astype(int), 0, NB - 1)
                dp, _ = cKDTree(gp).query(pp, distance_upper_bound=4.0 + 1e-9)
                out[2] += np.bincount(pb, minlength=NB); out[3] += np.bincount(pb[~np.isfinite(dp)], minlength=NB)
            else:
                out[1] += np.bincount(gb, minlength=NB)
        return wid, out
    except Exception:
        import traceback
        return wid, traceback.format_exc()[-300:]


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_parquet(TAB)
    jobs = [(wid, g[["ya", "k", COL]]) for wid, g in d.groupby("id")]
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, jobs, chunksize=2)
    bad = [r for r in res if isinstance(r[1], str)]
    if bad: print("errors", len(bad), bad[0][1])
    res = [r for r in res if not isinstance(r[1], str)]
    W = data.wells_table().set_index("id")
    def show(name, rs):
        o = np.sum([r[1] for r in rs], 0)
        print(f"{name}: wells {len(rs)}, annotated px {int(o[0].sum())}")
        print("   rows      " + " ".join(f"{int(i * 1600 / NB):5d}" for i in range(NB)))
        print("   miss %    " + " ".join(f"{100 * o[1][i] / max(1, o[0][i]):5.2f}" for i in range(NB)))
        print("   false %   " + " ".join(f"{100 * o[3][i] / max(1, o[2][i]):5.2f}" for i in range(NB)))
        top = slice(0, 10); bot = slice(10, 16)            # rows 0-1000 (inside the training crop height) vs 1000-1600
        print(f"   rows 0-1000: miss {100 * o[1][top].sum() / o[0][top].sum():.2f} false {100 * o[3][top].sum() / o[2][top].sum():.2f} | rows 1000-1600: miss {100 * o[1][bot].sum() / o[0][bot].sum():.2f} false {100 * o[3][bot].sum() / o[2][bot].sum():.2f}")
    show("ALL", res)
    for mo in ("rgb", "bw", "pal"):
        show(mo, [r for r in res if W.loc[r[0], "mode"] == mo])
    # well-median to remove the dominance of long / bad wells
    per = np.array([[r[1][1][:10].sum() / max(1, r[1][0][:10].sum()), r[1][1][10:].sum() / max(1, r[1][0][10:].sum()), r[1][3][:10].sum() / max(1, r[1][2][:10].sum()), r[1][3][10:].sum() / max(1, r[1][2][10:].sum())] for r in res if r[1][0].sum() > 0])
    print(f"per-well means: miss top {100 * per[:, 0].mean():.2f} bottom {100 * per[:, 1].mean():.2f} (paired diff {100 * (per[:, 1] - per[:, 0]).mean():+.3f} +- {100 * (per[:, 1] - per[:, 0]).std() / np.sqrt(len(per)):.3f}) | false top {100 * per[:, 2].mean():.2f} bottom {100 * per[:, 3].mean():.2f} (paired diff {100 * (per[:, 3] - per[:, 2]).mean():+.3f} +- {100 * (per[:, 3] - per[:, 2]).std() / np.sqrt(len(per)):.3f})")
    print(f"done {time.time() - t0:.0f}s")
