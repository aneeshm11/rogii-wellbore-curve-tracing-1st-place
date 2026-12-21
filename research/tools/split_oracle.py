"""CPU: upper bound of cutting predictions where one annotated curve ends and the next begins (sectioned annotation).

  bash cpu.sh 8 tools/split_oracle.py <pred_dir> [tau] [col]
An emitted candidate that covers two or more annotated curves lying one after the other in depth (each covered >= 60 %)
is cut between them (in the middle of their overlap or gap) and the pieces are scored as separate curves.
Also reports how often annotated curves start / end inside a window."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2
PRED = sys.argv[1]; TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35; COL = sys.argv[3] if len(sys.argv) > 3 else "s2"
TABLE = None


def wscore(F, n_g):
    if F.shape[0] == 0:
        return 0.0
    Ft = np.where(F >= 0.5, F, 0.0); r, c = linear_sum_assignment(-Ft); ok = Ft[r, c] >= 0.5
    pairs = int(ok.sum()); return float(Ft[r, c][ok].sum()) / (pairs + 0.5 * (n_g - pairs) + 0.5 * (F.shape[0] - pairs))


def cut_parts(parts, ys):
    """Split polyline parts at the rows ys (list)."""
    out = [[]]
    ys = sorted(ys)
    pieces = [[] for _ in range(len(ys) + 1)]
    for p in parts:
        seg = np.searchsorted(ys, p[:, 1], side="right")
        for s_ in np.unique(seg):
            q = p[seg == s_]
            if len(q) >= 2:
                pieces[s_].append(q)
    return [pc for pc in pieces if pc]


def one(wid):
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz")
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        m = mt.M(); G_all = m._Parts(mt.to_arrays(curves))
        g = TABLE.get(wid); km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()} if g is not None else {}
        wmap = {w["ya"]: w for w in ws}
        rows = []
        for ya, zc in mt.windows(zone):
            G = G_all.window(zc); w = wmap.get(int(ya))
            if not G:
                continue
            n_g = len(G)
            gy = [(float(c.pts[:, 1].min()), float(c.pts[:, 1].max())) for c in G]
            inner = sum(1 for a, b in gy if a > ya + 40) + sum(1 for a, b in gy if b < min(ya + 1600, zc[:, 3].max()) - 40)
            cand = []
            if w is not None:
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
                        cand.append((parts, pr))
            r = dict(id=wid, ya=int(ya), n_g=n_g, n_e=len(cand), inner_ends=inner, n_cut=0)
            if not cand:
                r.update(base=0.0, split=0.0); rows.append(r); continue
            P = [c[1] for c in cand]
            F, prec, rec = mt.f_matrix(G, P)
            r["base"] = wscore(F, n_g)
            newP = []; ncut = 0
            for i, (parts, pr) in enumerate(cand):
                cov = np.flatnonzero(rec[i] >= 0.6)
                if len(cov) >= 2:
                    order = sorted(cov, key=lambda j: gy[j][0])
                    cuts = []
                    for a, b in zip(order[:-1], order[1:]):
                        if gy[b][0] > gy[a][0] + 40 and gy[b][1] > gy[a][1] + 40:          # b lies below a (not a coincident twin)
                            cuts.append(0.5 * (gy[a][1] + gy[b][0]))
                    if cuts:
                        for pc in cut_parts(parts, cuts):
                            arr = mt.to_arrays([pc])
                            if arr:
                                q = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                                if q is not None:
                                    newP.append(q)
                        ncut += 1; continue
                newP.append(pr)
            r["n_cut"] = ncut
            r["split"] = wscore(mt.f_matrix(G, newP)[0], n_g) if (ncut and newP) else r["base"]
            rows.append(r)
        return rows
    except Exception:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-400:])]


if __name__ == "__main__":
    t0 = time.time()
    t = pd.read_parquet(f"{PRED}/cands_s2.parquet") if COL != "prob" else pd.read_parquet(f"{PRED}/cands.parquet")
    TABLE = {wid: g[["ya", "k", COL]] for wid, g in t.groupby("id")}
    wells = data.wells_table().set_index("id")
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d.columns and d.err.notna().any():
        print("errors", int(d.err.notna().sum())); print(d[d.err.notna()].err.iloc[0]); d = d[d.err.isna()]
    d["mode"] = d.id.map(wells["mode"])
    pw = d.groupby("id")[["base", "split"]].mean(); pw["mode"] = wells.loc[pw.index, "mode"]
    bym = pw.groupby("mode")[["base", "split"]].mean(); P_ = data.TEST_MODE_P
    rew = bym.mul(pd.Series({k: P_[k] for k in bym.index}), axis=0).sum() / sum(P_[k] for k in bym.index)
    df = pw.split - pw.base
    print(f"{d.id.nunique()} wells, {len(d)} windows, {time.time() - t0:.0f}s")
    print(f"base: plain {pw.base.mean():.4f} reweighted {rew['base']:.4f} | with perfect cuts: plain {pw.split.mean():.4f} reweighted {rew['split']:.4f} | gain plain {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f}, reweighted {rew['split'] - rew['base']:+.4f}")
    print("by mode:", (bym.split - bym.base).round(4).to_dict(), "| wells that gain > 0.02:", int((df > 0.02).sum()), "| windows with a cut:", int((d.n_cut > 0).sum()), f"({(d.n_cut > 0).mean():.3%})")
    print(f"windows where an annotated curve starts or ends inside the window: {(d.inner_ends > 0).mean():.3%} | inner ends per annotated curve-window: {d.inner_ends.sum() / d.n_g.sum():.4f}")
    top = df.sort_values(ascending=False).head(10)
    print(pd.DataFrame({"gain": top, "base": pw.loc[top.index, "base"], "mode": pw.loc[top.index, "mode"], "ncurves": wells.loc[top.index, "n_curves"]}).round(3).to_string())
