"""CPU: per matched pair - precision, recall, F, predicted / annotated length, mask width.
  bash cpu.sh 8 tools/pair_stats.py <pred_dir> <table.parquet> <col> <tau>   -> <pred_dir>/pairs_<col>_<tau>.parquet"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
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
        km = {(int(r.ya), int(r.k)): (float(getattr(r, COL)), float(r.w_mean), float(r.frac_wide), float(r.jitter)) for r in g.itertuples()}
        rows = []
        wins = [(int(ya), zc) for ya, zc in mt.windows(zone)]
        nsc = sum(1 for ya, zc in wins if G_all.window(zc))
        for ya, zc in wins:
            G = G_all.window(zc)
            if not G: continue
            w = ws.get(ya); P = []; meta = []
            if w is not None:
                for k in range(len(w["prob"])):
                    v = km.get((ya, k))
                    if v is None or v[0] < TAU: continue
                    parts = stage2.decode(w, k)
                    arr = mt.to_arrays([parts]) if parts else None
                    if not arr: continue
                    c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                    if c is not None:
                        P.append(c); meta.append((k, v[1], v[2], v[3]))
            if not P: continue
            F, prec, rec = mt.f_matrix(G, P)
            Ft = np.where(F >= 0.5, F, 0.0)
            r, c = linear_sum_assignment(-Ft)
            n_pairs = int((Ft[r, c] >= 0.5).sum()); den = n_pairs + 0.5 * (len(G) - n_pairs) + 0.5 * (len(P) - n_pairs)
            for i, j in zip(r, c):
                if Ft[i, j] < 0.5: continue
                rows.append(dict(id=wid, ya=ya, k=meta[i][0], F=float(F[i, j]), prec=float(prec[i, j]), rec=float(rec[i, j]), plen=len(P[i].pts), glen=len(G[j].pts),
                                 w_mean=meta[i][1], frac_wide=meta[i][2], jitter=meta[i][3], n_g=len(G), den=den, nsc=nsc))
        return rows
    except Exception:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-300:])]


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_parquet(TAB, columns=["id", "ya", "k", COL, "w_mean", "frac_wide", "jitter"])
    jobs = [(wid, g) for wid, g in d.groupby("id")]
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, jobs, chunksize=2)
    p = pd.DataFrame([r for rr in res for r in rr])
    if "err" in p.columns and p.err.notna().any():
        print("errors", int(p.err.notna().sum()), p[p.err.notna()].err.iloc[0]); p = p[p.err.isna()]
    W = data.wells_table().set_index("id"); P_ = data.TEST_MODE_P
    p["mode"] = W.loc[p.id, "mode"].values
    nmode = W[W.part == "b12"]["mode"].value_counts()
    # score weight of one pair's F: (1 / den) of its window, window = 1 / nsc of its well, well by mode
    p["wt"] = p["mode"].map(lambda m_: P_[m_] / nmode[m_]) / p.nsc / p.den
    p["loss"] = (1 - p.F) * p.wt
    p["ratio"] = p.plen / p.glen
    p.to_parquet(f"{PRED}/pairs_{COL}_{TAU}.parquet")
    print(f"pairs {len(p)} | mean F {p.F.mean():.4f} prec {p.prec.mean():.4f} rec {p.rec.mean():.4f} | reweighted geometry loss {p.loss.sum():.4f} | {time.time() - t0:.0f}s")
    def tab(col, bins):
        b = pd.cut(p[col], bins)
        t = p.groupby(b, observed=True).agg(n=("F", "size"), F=("F", "mean"), prec=("prec", "mean"), rec=("rec", "mean"), loss=("loss", "sum"))
        t["loss_share"] = t.loss / p.loss.sum(); t["n_share"] = t.n / len(p)
        print(f"--- by {col}:"); print(t.round(4).to_string())
    tab("ratio", [0, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0, 3.0, 100])
    tab("w_mean", [-1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1000])
    tab("F", [0.49, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.001])
    lowp = p[(p.prec < p.rec - 0.05)]; lowr = p[(p.rec < p.prec - 0.05)]
    print(f"loss share of pairs with precision << recall: {lowp.loss.sum() / p.loss.sum():.3f} (n {len(lowp)}) | recall << precision: {lowr.loss.sum() / p.loss.sum():.3f} (n {len(lowr)}) | balanced: {1 - (lowp.loss.sum() + lowr.loss.sum()) / p.loss.sum():.3f}")
    for mo in ("rgb", "bw", "pal"):
        q = p[p["mode"] == mo]
        print(f"{mo}: pairs {len(q)} F {q.F.mean():.4f} prec {q.prec.mean():.4f} rec {q.rec.mean():.4f} ratio median {q.ratio.median():.2f} | loss {q.loss.sum():.4f} | loss share ratio>1.3: {q.loss[q.ratio > 1.3].sum() / q.loss.sum():.2f}, ratio>2: {q.loss[q.ratio > 2].sum() / q.loss.sum():.2f}")
