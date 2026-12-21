"""CPU: prediction quality by x position for scans wider than the largest training crop (2048 px).
  bash cpu.sh 8 tools/x_profile.py <pred_dir> <table.parquet> <col> <tau> [min_W]
Per 512-px bin in x: miss = share of annotated points farther than 4 px from every kept prediction, false = share of
predicted points farther than 4 px from every annotated curve (all scored windows of wells with W > min_W)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2

PRED, TAB, COL, TAU = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
MINW = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
NB = 16; BW = 512


def one(a):
    wid, g = a
    try:
        m = mt.M()
        ws = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        G_all = m._Parts(mt.to_arrays(curves))
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()}
        out = np.zeros((4, NB))
        for ya, zc in mt.windows(zone):
            ya = int(ya); G = G_all.window(zc)
            if not G: continue
            w = ws.get(ya)
            gp = np.concatenate([c.pts for c in G]); pp = []
            if w is not None:
                for k in range(len(w["prob"])):
                    if km.get((ya, k), 0.0) < TAU: continue
                    parts = stage2.decode(w, k)
                    if not parts: continue
                    arr = mt.to_arrays([parts])
                    if not arr: continue
                    c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                    if c is not None: pp.append(c.pts)
            gb = np.clip((gp[:, 0] / BW).astype(int), 0, NB - 1)
            out[0] += np.bincount(gb, minlength=NB)
            if pp:
                pp = np.concatenate(pp)
                dg, _ = cKDTree(pp).query(gp, distance_upper_bound=4.0 + 1e-9)
                out[1] += np.bincount(gb[~np.isfinite(dg)], minlength=NB)
                pb = np.clip((pp[:, 0] / BW).astype(int), 0, NB - 1)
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
    W = data.wells_table().set_index("id")
    d = pd.read_parquet(TAB, columns=["id", "ya", "k", COL])
    d = d[d.id.map(W.W) > MINW]
    jobs = [(wid, g[["ya", "k", COL]]) for wid, g in d.groupby("id")]
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, jobs, chunksize=1)
    bad = [r for r in res if isinstance(r[1], str)]
    if bad: print("errors", len(bad), bad[0][1])
    res = [r for r in res if not isinstance(r[1], str)]
    o = np.sum([r[1] for r in res], 0)
    print(f"wells with W > {MINW}: {len(res)} | widths {sorted(int(W.loc[r[0], 'W']) for r in res)}")
    print("   x          " + " ".join(f"{i * BW:6d}" for i in range(NB) if o[0][i] + o[2][i] > 0))
    print("   annot Mpx  " + " ".join(f"{o[0][i] / 1e6:6.2f}" for i in range(NB) if o[0][i] + o[2][i] > 0))
    print("   miss %     " + " ".join(f"{100 * o[1][i] / max(1, o[0][i]):6.2f}" for i in range(NB) if o[0][i] + o[2][i] > 0))
    print("   false %    " + " ".join(f"{100 * o[3][i] / max(1, o[2][i]):6.2f}" for i in range(NB) if o[0][i] + o[2][i] > 0))
    a = slice(0, 4); b = slice(4, NB)
    print(f"   x < 2048: miss {100 * o[1][a].sum() / max(1, o[0][a].sum()):.2f} false {100 * o[3][a].sum() / max(1, o[2][a].sum()):.2f} | x >= 2048: miss {100 * o[1][b].sum() / max(1, o[0][b].sum()):.2f} false {100 * o[3][b].sum() / max(1, o[2][b].sum()):.2f}")
    per = [(r[0], int(W.loc[r[0], 'W']), r[1][1][a].sum() / max(1, r[1][0][a].sum()), r[1][1][b].sum() / max(1, r[1][0][b].sum()), r[1][0][a].sum(), r[1][0][b].sum()) for r in res]
    for p in sorted(per, key=lambda t: t[1]):
        print(f"   {p[0]} W {p[1]}: miss x<2048 {100 * p[2]:.1f}% ({p[4] / 1e3:.0f}k px) | x>=2048 {100 * p[3]:.1f}% ({p[5] / 1e3:.0f}k px)")
    print(f"done {time.time() - t0:.0f}s")
