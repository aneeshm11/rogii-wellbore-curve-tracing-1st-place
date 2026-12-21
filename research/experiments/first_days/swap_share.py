"""How much of the pair-level path deviation is identity swapping inside bundles? For every matched pair: predicted
points that are > 4 px from their own annotated curve but <= 4 px from ANOTHER annotated curve of the window (and the
mirror image for annotated points)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2
PRED, TAB, COL, TAU = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])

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
            ok = Ft[r, c] >= 0.5
            n_pairs = int(ok.sum()); den = n_pairs + 0.5 * (len(G) - n_pairs) + 0.5 * (len(P) - n_pairs)
            for i, j in zip(r[ok], c[ok]):
                pp, gp = P[i].pts, G[j].pts
                fp_ = ~np.isfinite(cKDTree(gp).query(pp, distance_upper_bound=4.0 + 1e-9)[0]); fg_ = ~np.isfinite(cKDTree(pp).query(gp, distance_upper_bound=4.0 + 1e-9)[0])
                og = [G[x].pts for x in range(len(G)) if x != j]; op = [P[x].pts for x in range(len(P)) if x != i]
                sp = float((fp_ & np.isfinite(cKDTree(np.concatenate(og)).query(pp, distance_upper_bound=4.0 + 1e-9)[0])).mean()) if og else 0.0
                sg = float((fg_ & np.isfinite(cKDTree(np.concatenate(op)).query(gp, distance_upper_bound=4.0 + 1e-9)[0])).mean()) if op else 0.0
                rows.append(dict(id=wid, ya=ya, F=float(F[i, j]), fp=float(fp_.mean()), fg=float(fg_.mean()), swap_p=sp, swap_g=sg, plen=len(pp), glen=len(gp), n_g=len(G), den=den, nsc=nsc))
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
    p["wt"] = p["mode"].map(lambda m_: P_[m_] / nmode[m_]) / p.nsc / p.den; p["loss"] = (1 - p.F) * p.wt
    # F the pair would have if the swapped length counted as matched (identity-free geometry)
    pr2 = 1 - p.fp + p.swap_p; rc2 = 1 - p.fg + p.swap_g
    p["F_noswap"] = 2 * pr2 * rc2 / np.maximum(pr2 + rc2, 1e-9)
    p["loss_noswap"] = (1 - p.F_noswap) * p.wt
    p.to_parquet(f"{PRED}/swap_{COL}_{TAU}.parquet")
    print(f"pairs {len(p)} | geometry loss {p.loss.sum():.4f} | if swapped length counted as matched: {p.loss_noswap.sum():.4f} -> identity swapping is worth {p.loss.sum() - p.loss_noswap.sum():.4f} ({(p.loss.sum() - p.loss_noswap.sum()) / p.loss.sum():.2f} of the geometry loss) | {time.time() - t0:.0f}s")
    b = pd.cut(p.n_g, [0, 1, 2, 3, 5, 8, 100])
    t = p.groupby(b, observed=True).agg(n=("F", "size"), loss=("loss", "sum"), loss_noswap=("loss_noswap", "sum"), F=("F", "mean"), F_noswap=("F_noswap", "mean"))
    t["swap"] = t.loss - t.loss_noswap
    print("by annotated curves in the window:"); print(t.round(4).to_string())
    print("by mode:", {mo: (round(float(q.loss.sum()), 4), round(float(q.loss.sum() - q.loss_noswap.sum()), 4)) for mo, q in p.groupby("mode")})
