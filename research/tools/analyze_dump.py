"""CPU: where is the score lost? Per-window error decomposition of a prediction dump against the annotation.

  bash cpu.sh 8 tools/analyze_dump.py <pred_dir> [tau]

For every scored window the official F matrix is computed between ALL candidates (prob >= 0.05) and the annotated
curves. Reported per image mode:
  actual        score at the given threshold
  oracle_sel    score if exactly the candidates that can be paired (F >= 0.5) were emitted (perfect keep/drop decision,
                same masks) -> the gap to `actual` is the selection / thresholding loss
  oracle_geo    oracle_sel with F := 1 for every pair -> what is left is annotated curves no candidate covers
  annotated curves: paired | selection miss (a candidate with F >= 0.5 exists but was dropped) | no candidate
  emitted candidates: paired | duplicate (F >= 0.5 with an annotated curve that another candidate took) | off-curve
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, infer, imio, data, guard

PRED = sys.argv[1]
TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5


def one(wid):
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz")
        curves, zone = imio.load_ann(wid)
        m = mt.M()
        zone = np.asarray(zone, float)
        G_all = m._Parts(mt.to_arrays(curves))
        wmap = {w["ya"]: w for w in ws}
        rows = []
        for ya, zc in mt.windows(zone):
            G = G_all.window(zc)
            if not G:
                continue
            w = wmap.get(int(ya))
            cands = infer.window_curves(w, tau=0.05, use_mult=False) if w is not None else []
            # multiplicity copies at the operating point
            emit = infer.window_curves(w, tau=TAU, use_mult=True) if w is not None else []
            P_all = m._Parts(mt.to_arrays([p for s, p in cands]))
            P = P_all.window(zc); keep_idx = []
            # map prepared candidates back to their scores: window() keeps order but may drop some -> recompute per candidate
            sc = []
            for (s, parts) in cands:
                c = m._prepare_sampled([m._Sampled(*m._sample_curve(mt.to_arrays([parts])[0]))], zc) if parts else None
                if c is not None:
                    sc.append(s)
            n_g = len(G); n_c = len(P)
            r = dict(id=wid, ya=ya, n_g=n_g, n_c=n_c)
            # actual
            Pe = m._Parts(mt.to_arrays([p for s, p in emit])).window(zc)
            if Pe:
                Fe, _, _ = mt.f_matrix(G, Pe)
                Fe = np.where(Fe >= 0.5, Fe, 0.0)
                a = m._assign(Fe, n_g, len(Pe))
            else:
                a = (0.0, 0, n_g, 0)
            r.update(actual=a[0], pairs=a[1], missed=a[2], spur=a[3], n_e=len(Pe))
            if n_c:
                F, prec, rec = mt.f_matrix(G, P)
                Ft = np.where(F >= 0.5, F, 0.0)
                rr, cc = linear_sum_assignment(-Ft)
                ok = Ft[rr, cc] >= 0.5
                pairs = int(ok.sum()); sumF = float(Ft[rr, cc][ok].sum())
                r.update(oracle_sel=sumF / (pairs + 0.5 * (n_g - pairs)), oracle_geo=pairs / (pairs + 0.5 * (n_g - pairs)),
                         o_pairs=pairs, o_meanF=sumF / max(1, pairs),
                         o_prec=float(prec[rr, cc][ok].sum()), o_rec=float(rec[rr, cc][ok].sum()),
                         o_lowF=int((Ft[rr, cc][ok] < 0.8).sum()))
                sc = np.asarray(sc[:n_c])
                best = Ft.max(0)                                   # per annotated curve: best F over candidates
                kept = sc >= TAU
                bestk = (Ft * kept[:, None]).max(0) if kept.any() else np.zeros(n_g)
                r.update(g_cov=int((best >= 0.5).sum()), g_cov_kept=int((bestk >= 0.5).sum()))
                # emitted, unpaired candidates: duplicate of an annotated curve vs off-curve
                fk = F[kept]
                r.update(e_dup_or_pair=int((fk.max(1) >= 0.5).sum()) if len(fk) else 0, e_off=int((fk.max(1) < 0.5).sum()) if len(fk) else 0,
                         e_off_weak=int(((fk.max(1) < 0.5) & (fk.max(1) >= 0.2)).sum()) if len(fk) else 0)
            else:
                r.update(oracle_sel=0.0, oracle_geo=0.0, o_pairs=0, o_meanF=0.0, o_prec=0.0, o_rec=0.0, o_lowF=0, g_cov=0, g_cov_kept=0, e_dup_or_pair=0, e_off=0, e_off_weak=0)
            rows.append(r)
        return rows
    except Exception as e:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-400:])]


if __name__ == "__main__":
    wells = data.wells_table()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d.columns and d.err.notna().any():
        print("ERRORS:", int(d.err.notna().sum())); print(d[d.err.notna()].err.iloc[0]); d = d[d.err.isna()]
    d = d.merge(wells[["id", "mode"]], on="id")
    d.to_parquet(f"{PRED}/analysis_tau{TAU}.parquet")
    print(f"{d.id.nunique()} wells, {len(d)} scored windows, tau {TAU}, {time.time() - t0:.0f}s")

    def summ(g):
        pw = g.groupby("id")[["actual", "oracle_sel", "oracle_geo"]].mean().mean()
        ng = g.n_g.sum(); ne = max(1, g.n_e.sum())
        return pd.Series(dict(wells=g.id.nunique(), windows=len(g), actual=pw.actual, oracle_sel=pw.oracle_sel, oracle_geo=pw.oracle_geo,
                              gt_paired=g.pairs.sum() / ng, gt_sel_miss=(g.g_cov - g.g_cov_kept).clip(lower=0).sum() / ng,
                              gt_no_cand=(g.n_g - g.g_cov).sum() / ng, meanF_pairs=(g.o_meanF * g.o_pairs).sum() / max(1, g.o_pairs.sum()),
                              prec=g.o_prec.sum() / max(1, g.o_pairs.sum()), rec=g.o_rec.sum() / max(1, g.o_pairs.sum()),
                              lowF=g.o_lowF.sum() / max(1, g.o_pairs.sum()),
                              em_per_gt=g.n_e.sum() / ng, em_spur=g.spur.sum() / ne, em_off=g.e_off.sum() / ne))
    out = pd.concat([d.groupby("mode").apply(summ, include_groups=False), summ(d).to_frame("ALL").T])
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())
    rew = sum(data.TEST_MODE_P[k] * out.loc[k, "actual"] for k in out.index if k in data.TEST_MODE_P) / sum(data.TEST_MODE_P[k] for k in out.index if k in data.TEST_MODE_P)
    print(f"mode-reweighted actual: {rew:.4f}")
    by_ng = d.assign(b=pd.cut(d.n_g, [0, 1, 2, 3, 5, 8, 100], labels=["1", "2", "3", "4-5", "6-8", "9+"])).groupby("b", observed=True)[["actual", "oracle_sel", "oracle_geo"]].mean()
    print("window score by number of annotated curves in the window:"); print(by_ng.round(3).to_string())
