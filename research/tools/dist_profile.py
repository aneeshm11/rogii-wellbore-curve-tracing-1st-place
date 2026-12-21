"""CPU: how far are matched predictions from the annotation? Distance profile of the pairs of a pipeline.
  bash cpu.sh 8 tools/dist_profile.py <pred_dir> [tau] [col]
For every matched (prediction, annotated curve) pair: share of predicted length farther than d px from the annotated
curve, and of annotated length farther than d px from the prediction, d = 1..50. Split by local direction of the curve
(steep = mostly vertical travel, flat = horizontal travel)."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2

PRED = sys.argv[1]; TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35; COL = sys.argv[3] if len(sys.argv) > 3 else "s2"
TH = np.array([1, 2, 3, 4, 5, 6, 8, 12, 20, 50], float)
TABLE = None


def flat_mask(pts):
    """True where the curve travels mostly sideways (|dx| > |dy| over a 5-point neighbourhood)."""
    if len(pts) < 6:
        return np.zeros(len(pts), bool)
    d = np.abs(pts[4:] - pts[:-4]); f = d[:, 0] > d[:, 1]
    return np.concatenate([np.repeat(f[:1], 2), f, np.repeat(f[-1:], 2)])


def one(wid):
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz")
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        m = mt.M(); G_all = m._Parts(mt.to_arrays(curves))
        g = TABLE.get(wid)
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()} if g is not None else {}
        wmap = {w["ya"]: w for w in ws}
        acc = np.zeros((4, len(TH) + 1))            # rows: pred steep, pred flat, gt steep, gt flat ; col 0 = length
        for ya, zc in mt.windows(zone):
            G = G_all.window(zc)
            w = wmap.get(int(ya))
            if not G or w is None:
                continue
            P = []
            for k in range(len(w["prob"])):
                if km.get((int(ya), k), 0.0) < TAU or (w["lo"][k] >= 0).sum() < 6:
                    continue
                parts = stage2.decode(w, k)
                if not parts or infer.piece_len(parts) < 50:
                    continue
                arr = mt.to_arrays([parts])
                if not arr:
                    continue
                pr = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                if pr is not None:
                    P.append(pr)
            if not P:
                continue
            F, _, _ = mt.f_matrix(G, P)
            Ft = np.where(F >= 0.5, F, 0.0)
            rr, cc = linear_sum_assignment(-Ft)
            for r, c in zip(rr, cc):
                if Ft[r, c] < 0.5:
                    continue
                pp, gp = P[r].pts, G[c].pts
                dp = cKDTree(gp).query(pp)[0]; dg = cKDTree(pp).query(gp)[0]
                fp, fg = flat_mask(pp), flat_mask(gp)
                for row, (dd, ff) in enumerate(((dp, ~fp), (dp, fp), (dg, ~fg), (dg, fg))):
                    v = dd[ff]
                    acc[row, 0] += len(v); acc[row, 1:] += (v[:, None] > TH[None, :]).sum(0)
        return acc
    except Exception:
        import traceback
        print(wid, traceback.format_exc()[-300:], flush=True)
        return np.zeros((4, len(TH) + 1))


if __name__ == "__main__":
    t0 = time.time()
    t = pd.read_parquet(f"{PRED}/cands_s2.parquet")
    TABLE = {wid: g[["ya", "k", COL]] for wid, g in t.groupby("id")}
    wells = data.wells_table().set_index("id")
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    for name, sel in (("ALL", ids), ("bw", [i for i in ids if wells.loc[i, "mode"] == "bw"]), ("pal", [i for i in ids if wells.loc[i, "mode"] == "pal"]), ("rgb", [i for i in ids if wells.loc[i, "mode"] == "rgb"])):
        idx = [ids.index(i) for i in sel]
        a = sum(res[i] for i in idx)
        print(f"\n{name}: {len(sel)} wells | pairs' length: prediction steep {a[0, 0]:.0f}, flat {a[1, 0]:.0f} ({a[1, 0] / (a[0, 0] + a[1, 0]):.1%}) | annotation steep {a[2, 0]:.0f}, flat {a[3, 0]:.0f} ({a[3, 0] / (a[2, 0] + a[3, 0]):.1%})")
        df = pd.DataFrame(a[:, 1:] / np.maximum(a[:, :1], 1), index=["prediction, steep parts: share farther than", "prediction, flat parts", "annotation, steep parts", "annotation, flat parts"], columns=[f">{int(x)}px" for x in TH])
        tot = pd.DataFrame([(a[0, 1:] + a[1, 1:]) / (a[0, 0] + a[1, 0]), (a[2, 1:] + a[3, 1:]) / (a[2, 0] + a[3, 0])], index=["prediction, all", "annotation, all"], columns=df.columns)
        pd.set_option("display.width", 250)
        print(pd.concat([df, tot]).round(4).to_string())
    print(f"{time.time() - t0:.0f}s")
