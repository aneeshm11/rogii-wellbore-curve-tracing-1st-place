"""CPU: why is a matched pair below F = 1?  Per pair the unmatched length is split into
  over  : predicted points in rows where the annotated curve does not exist (no annotated point within +-6 rows)
  pdev  : predicted points farther than 4 px although the annotated curve exists in those rows (a different path)
  under : annotated points in rows where the prediction does not exist
  gdev  : annotated points farther than 4 px although the prediction exists in those rows
  bash cpu.sh 8 tools/pair_causes.py <pred_dir> <table.parquet> <col> <tau>"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2
PRED, TAB, COL, TAU = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])


def rows_present(pts, ya, pad=6):
    occ = np.zeros(1600 + 2 * pad + 2, bool)
    r = np.clip(np.rint(pts[:, 1] - ya).astype(int) + pad, 0, len(occ) - 1)
    occ[r] = True
    # dilate by pad rows
    idx = np.flatnonzero(occ)
    out = np.zeros_like(occ)
    for d in range(-pad, pad + 1):
        j = idx + d; j = j[(j >= 0) & (j < len(occ))]; out[j] = True
    return out


def one(a):
    wid, g = a
    try:
        m = mt.M()
        ws = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        G_all = m._Parts(mt.to_arrays(curves))
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()}
        rows = []
        wins = [(int(ya), zc) for ya, zc in mt.windows(zone)]
        nsc = sum(1 for ya, zc in wins if G_all.window(zc))
        for ya, zc in wins:
            G = G_all.window(zc)
            if not G: continue
            w = ws.get(ya); P = []
            if w is not None:
                for k in range(len(w["prob"])):
                    if km.get((ya, k), 0.0) < TAU: continue
                    parts = stage2.decode(w, k)
                    arr = mt.to_arrays([parts]) if parts else None
                    if not arr: continue
                    c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                    if c is not None: P.append(c)
            if not P: continue
            F, prec, rec = mt.f_matrix(G, P)
            Ft = np.where(F >= 0.5, F, 0.0)
            r, c = linear_sum_assignment(-Ft)
            n_pairs = int((Ft[r, c] >= 0.5).sum()); den = n_pairs + 0.5 * (len(G) - n_pairs) + 0.5 * (len(P) - n_pairs)
            for i, j in zip(r, c):
                if Ft[i, j] < 0.5: continue
                pp, gp = P[i].pts, G[j].pts
                dp = cKDTree(gp).query(pp, distance_upper_bound=4.0 + 1e-9)[0]; dg = cKDTree(pp).query(gp, distance_upper_bound=4.0 + 1e-9)[0]
                fp_ = ~np.isfinite(dp); fg_ = ~np.isfinite(dg)
                go = rows_present(gp, ya); po = rows_present(pp, ya)
                pr = np.clip(np.rint(pp[:, 1] - ya).astype(int) + 6, 0, len(go) - 1); gr = np.clip(np.rint(gp[:, 1] - ya).astype(int) + 6, 0, len(po) - 1)
                over = fp_ & ~go[pr]; under = fg_ & ~po[gr]
                rows.append(dict(id=wid, ya=ya, F=float(F[i, j]), prec=float(prec[i, j]), rec=float(rec[i, j]), plen=len(pp), glen=len(gp),
                                 over=float(over.mean()), pdev=float((fp_ & ~over).mean()), under=float(under.mean()), gdev=float((fg_ & ~under).mean()),
                                 n_g=len(G), den=den, nsc=nsc))
        return rows
    except Exception:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-300:])]


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_parquet(TAB, columns=["id", "ya", "k", COL])
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, [(wid, g) for wid, g in d.groupby("id")], chunksize=2)
    p = pd.DataFrame([r for rr in res for r in rr])
    if "err" in p.columns and p.err.notna().any():
        print("errors", int(p.err.notna().sum()), p[p.err.notna()].err.iloc[0]); p = p[p.err.isna()]
    W = data.wells_table().set_index("id"); P_ = data.TEST_MODE_P
    p["mode"] = W.loc[p.id, "mode"].values; nmode = W[W.part == "b12"]["mode"].value_counts()
    p["wt"] = p["mode"].map(lambda m_: P_[m_] / nmode[m_]) / p.nsc / p.den
    p["loss"] = (1 - p.F) * p.wt
    p.to_parquet(f"{PRED}/pair_causes_{COL}_{TAU}.parquet")
    print(f"pairs {len(p)} | geometry loss (reweighted) {p.loss.sum():.4f} | {time.time() - t0:.0f}s")
    # attribute each pair's loss to the four causes in proportion to their share of its unmatched length
    tot = (p.over + p.pdev) * p.plen / (p.plen + p.glen) * 2 + (p.under + p.gdev) * p.glen / (p.plen + p.glen) * 2
    for name, part in (("over (prediction where the annotation has a gap / has ended)", p.over * p.plen), ("pdev (prediction on a different path)", p.pdev * p.plen),
                       ("under (annotation where the prediction is missing)", p.under * p.glen), ("gdev (annotation on a different path)", p.gdev * p.glen)):
        sh = part / np.maximum(1e-9, (p.over + p.pdev) * p.plen + (p.under + p.gdev) * p.glen)
        print(f"  {name:62s}: {float((p.loss * sh).sum()):.4f} ({float((p.loss * sh).sum() / p.loss.sum()):.2f} of the geometry loss) | pairs where it is the main cause: {int((sh > 0.5).sum())}")
    bad = p[p.F < 0.9]
    print(f"pairs with F < 0.9: {len(bad)} ({len(bad) / len(p):.3f}) hold {bad.loss.sum() / p.loss.sum():.2f} of the loss; their mean shares: over {bad.over.mean():.3f} pdev {bad.pdev.mean():.3f} under {bad.under.mean():.3f} gdev {bad.gdev.mean():.3f}")
    for lo_, hi_ in ((0.5, 0.7), (0.7, 0.9), (0.9, 0.98)):
        q = p[(p.F >= lo_) & (p.F < hi_)]
        print(f"  F in [{lo_}, {hi_}): n {len(q)} loss share {q.loss.sum() / p.loss.sum():.2f} | over {q.over.mean():.3f} pdev {q.pdev.mean():.3f} under {q.under.mean():.3f} gdev {q.gdev.mean():.3f} | glen median {q.glen.median():.0f} plen median {q.plen.median():.0f}")
    print("short annotated pieces (< 400 px in the window): pairs", int((p.glen < 400).sum()), "loss share", round(float(p.loss[p.glen < 400].sum() / p.loss.sum()), 3), "| mean F", round(float(p.F[p.glen < 400].mean()), 3))
