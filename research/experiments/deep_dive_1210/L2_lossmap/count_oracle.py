"""L2 lens: COUNT vs IDENTITY oracles on the fused pipeline (submission 15) on b12, ladder machinery (copy of
tools/oracle_ladder.py candidate preparation). Per scored window, from the F matrix of all counted candidates:
  tau_<t>    emitted = score >= t (t on a grid)                      -> per-well / per-window best-threshold oracles
  topk       emitted = the n_g highest-scoring candidates (n_g = TRUE number of annotated curves in the window)
  topk_tau   n_g highest among the candidates with score >= 0.05 (the count is known, identity from the score)
  sel        the ladder's selection oracle is reproduced as 'selection' for reference (all decisions right)
Writes count_oracle.parquet (one row per window)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2
OUT = "/workspace/scratch/diag/L2_lossmap"
PRED = f"{OUT}/ladder_f"; COL = "f"
TAUS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
TABLE = None


def wscore(F, n_g):
    n_e = F.shape[0]
    if n_e == 0:
        return 0.0
    Ft = np.where(F >= 0.5, F, 0.0)
    r, c = linear_sum_assignment(-Ft)
    ok = Ft[r, c] >= 0.5
    pairs = int(ok.sum()); sumF = float(Ft[r, c][ok].sum())
    den = pairs + 0.5 * (n_g - pairs) + 0.5 * (n_e - pairs)
    return sumF / den if den > 0 else 0.0


def one(wid):
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz")
        curves, zone = imio.load_ann(wid)
        zone = np.asarray(zone, float)
        m = mt.M()
        G_all = m._Parts(mt.to_arrays(curves))
        g = TABLE.get(wid)
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()} if g is not None else {}
        wmap = {w["ya"]: w for w in ws}
        rows = []
        for ya, zc in mt.windows(zone):
            G = G_all.window(zc)
            if not G:
                continue
            n_g = len(G)
            w = wmap.get(int(ya))
            P = []; sc = []
            if w is not None:
                for k in range(len(w["prob"])):
                    if (w["lo"][k] >= 0).sum() < 6:
                        continue
                    parts = stage2.decode(w, k)
                    if not parts or infer.piece_len(parts) < 50:
                        continue
                    arr = mt.to_arrays([parts])
                    if not arr:
                        continue
                    sp = m._Sampled(*m._sample_curve(arr[0]))
                    pr = m._prepare_sampled([sp], zc)
                    if pr is None:
                        continue
                    P.append(pr); sc.append(km.get((int(ya), k), 0.0))
            r = dict(id=wid, ya=int(ya), n_g=n_g, n_c=len(P))
            if not P:
                for t in TAUS: r[f"tau_{t}"] = 0.0
                r.update(topk=0.0, topk_tau=0.0, n_pairable=0, n_c50=0)
                rows.append(r); continue
            sc = np.asarray(sc)
            F, _, _ = mt.f_matrix(G, P)
            for t in TAUS:
                r[f"tau_{t}"] = wscore(F[sc >= t], n_g)
            order = np.argsort(-sc)
            r["topk"] = wscore(F[order[:n_g]], n_g)
            o2 = order[sc[order] >= 0.05]
            r["topk_tau"] = wscore(F[o2[:n_g]], n_g)
            # how many annotated curves have at least one candidate with F >= 0.5
            r["n_pairable"] = int((F.max(0) >= 0.5).sum()); r["n_c50"] = int((sc >= 0.5).sum())
            r["n_e35"] = int((sc >= 0.35).sum())
            rows.append(r)
        return rows
    except Exception:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-500:])]


if __name__ == "__main__":
    t0 = time.time()
    t = pd.read_parquet(f"{PRED}/cands_s2.parquet")
    TABLE = {wid: g[["ya", "k", COL]] for wid, g in t.groupby("id")}
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz"))
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d.columns and d.err.notna().any():
        print("errors", int(d.err.notna().sum())); print(d[d.err.notna()].err.iloc[0]); d = d[d.err.isna()]
    d.to_parquet(f"{OUT}/count_oracle.parquet")
    print(f"{d.id.nunique()} wells, {len(d)} windows, {time.time() - t0:.0f}s | tau_0.35 well-mean {d.groupby('id')['tau_0.35'].mean().mean():.4f}")
