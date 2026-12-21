"""CPU: loss budget of a full pipeline (dump + second-stage scores) on held-out wells, per error class, mode-reweighted.

  bash cpu.sh 8 tools/oracle_ladder.py <pred_dir> [tau] [col]

For every scored window: official F between all counted candidates and the annotated curves. Starting from the emitted
set (score >= tau) one class of error at a time is repaired by an oracle and the official window score recomputed:
  -xleak     drop unpaired emitted candidates that sit beside the true zone (>= 10 % of their in-zone-row length outside in x)
  -off       drop unpaired emitted candidates that trace no annotated curve (best F < 0.2) and lie inside the zone
  -dup       drop unpaired emitted candidates that trace an annotated curve another candidate took (best F >= 0.5)
  -partial   drop unpaired emitted candidates with best F in [0.2, 0.5)
  +dropped   emit the best non-emitted candidate (F >= 0.5) of every annotated curve left unmatched
  selection  all five
  geometry   F := 1 for every pair of the actual selection      (y-extent / lateral split printed separately)
  cover      annotated curves that no candidate reaches (F < 0.5 for all) get a perfect prediction
Also per pair: where the unmatched length sits (prediction beyond the annotated rows, prediction beside the curve,
annotated rows without prediction, annotated beside the prediction).
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2

PRED = sys.argv[1]
TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
COL = sys.argv[3] if len(sys.argv) > 3 else "s2"
TABLE = None
VARS = ["base", "-xleak", "-off", "-dup", "-partial", "+dropped", "selection", "bestdup", "geometry", "sel+geo", "sel+geo+cover"]


def wscore(F, n_g, perfect=False, extra_pairs=0):
    """Official window score for emitted candidates with F matrix (n_e, n_g)."""
    n_e = F.shape[0]
    if n_e == 0:
        pairs, sumF = 0, 0.0
    else:
        Ft = np.where(F >= 0.5, F, 0.0)
        r, c = linear_sum_assignment(-Ft)
        ok = Ft[r, c] >= 0.5
        pairs = int(ok.sum()); sumF = float(pairs) if perfect else float(Ft[r, c][ok].sum())
    pairs2 = pairs + extra_pairs; sumF += extra_pairs
    missed = n_g - pairs2; spur = n_e - pairs
    den = pairs2 + 0.5 * missed + 0.5 * spur
    return sumF / den if den > 0 else 0.0


def xleak(pts, zone):
    if len(pts) == 0 or len(zone) == 0:
        return 0.0
    ins = np.zeros(len(pts), bool); rowz = np.zeros(len(pts), bool)
    for x0, y0, x1, y1 in zone:
        iy = (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        rowz |= iy; ins |= iy & (pts[:, 0] >= x0) & (pts[:, 0] <= x1)
    n = int(rowz.sum())
    return float((rowz & ~ins).sum() / n) if n else 0.0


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
        rows = []; geo = np.zeros(6)          # pred len, pred beyond rows, pred beside, gt len, gt rows without pred, gt beside
        for ya, zc in mt.windows(zone):
            G = G_all.window(zc)
            if not G:
                continue
            n_g = len(G)
            w = wmap.get(int(ya))
            P = []; sc = []; xl = []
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
                    P.append(pr); sc.append(km.get((int(ya), k), 0.0)); xl.append(xleak(sp.pts, zone))
            r = dict(id=wid, ya=int(ya), n_g=n_g)
            if not P:
                for v in VARS: r[v] = 0.0
                r["sel+geo+cover"] = 1.0; r["dF_bestdup"] = 0.0
                r.update(n_e=0, fp_xleak=0, fp_off=0, fp_dup=0, fp_partial=0, fn_dropped=0, fn_nocand=n_g)
                rows.append(r); continue
            sc = np.asarray(sc); xl = np.asarray(xl)
            F, prec, rec = mt.f_matrix(G, P)
            em = sc >= TAU
            Fe = F[em]
            Ft = np.where(Fe >= 0.5, Fe, 0.0)
            paired_e = np.zeros(int(em.sum()), bool); g_taken = np.zeros(n_g, bool); pair_of = {}
            if em.any():
                rr, cc = linear_sum_assignment(-Ft)
                ok = Ft[rr, cc] >= 0.5
                paired_e[rr[ok]] = True; g_taken[cc[ok]] = True
                pair_of = dict(zip(rr[ok].tolist(), cc[ok].tolist()))
            ie = np.flatnonzero(em)
            best = F.max(1)
            fp = ~paired_e
            t_x = fp & (xl[ie] >= 0.10)
            t_off = fp & ~t_x & (best[ie] < 0.2)
            t_dup = fp & ~t_x & (best[ie] >= 0.5)
            t_par = fp & ~t_x & (best[ie] >= 0.2) & (best[ie] < 0.5)
            # dropped pairables: best non-emitted candidate for every unmatched annotated curve (one-to-one, greedy by F)
            add = []
            Fn = np.where(~em[:, None], np.where(F >= 0.5, F, 0.0), 0.0)
            free_c = ~em.copy()
            for gi in np.flatnonzero(~g_taken):
                col = np.where(free_c, Fn[:, gi], 0.0)
                j = int(col.argmax())
                if col[j] >= 0.5:
                    add.append(j); free_c[j] = False
            nocand = int(((F.max(0) < 0.5)).sum())
            def sub(drop=None, add_idx=(), perfect=False, cover=False):
                keep = np.ones(len(ie), bool) if drop is None else ~drop
                idx = np.concatenate([ie[keep], np.asarray(add_idx, int)]) if len(add_idx) else ie[keep]
                return wscore(F[idx], n_g, perfect=perfect, extra_pairs=nocand if cover else 0)
            r["base"] = sub(); r["-xleak"] = sub(t_x); r["-off"] = sub(t_off); r["-dup"] = sub(t_dup); r["-partial"] = sub(t_par)
            r["+dropped"] = sub(None, add)
            allfp = t_x | t_off | t_dup | t_par
            r["selection"] = sub(allfp, add); r["geometry"] = sub(perfect=True); r["sel+geo"] = sub(allfp, add, perfect=True)
            # bestdup: every paired annotated curve is served by the candidate (emitted or not) that traces it best
            idx = list(ie)
            for e_i, g_i in pair_of.items():
                j = int(F[:, g_i].argmax())
                if F[j, g_i] > F[int(ie[e_i]), g_i] + 1e-6 and j not in idx:
                    idx[e_i] = j
            r["bestdup"] = wscore(F[np.asarray(idx, int)], n_g) if len(idx) else 0.0
            r["dF_bestdup"] = float(np.mean([F[:, g_i].max() - F[int(ie[e_i]), g_i] for e_i, g_i in pair_of.items()])) if pair_of else 0.0
            r["sel+geo+cover"] = sub(allfp, add, perfect=True, cover=True)
            r.update(n_e=int(em.sum()), fp_xleak=int(t_x.sum()), fp_off=int(t_off.sum()), fp_dup=int(t_dup.sum()), fp_partial=int(t_par.sum()),
                     fn_dropped=len(add), fn_nocand=nocand)
            rows.append(r)
            # geometry of the pairs: unmatched length by cause (rows compared at 4-px tolerance in y)
            for e_i, g_i in pair_of.items():
                pp = P[int(ie[e_i])].pts; gp = G[g_i].pts
                py = np.rint(pp[:, 1]).astype(np.int64); gy = np.rint(gp[:, 1]).astype(np.int64)
                y0 = min(py.min(), gy.min()); n = max(py.max(), gy.max()) - y0 + 1
                hp = np.zeros(n + 9, bool); hg = np.zeros(n + 9, bool)
                for d in range(-4, 5):
                    hp[py - y0 + 4 + d] = True; hg[gy - y0 + 4 + d] = True
                p_un = 1.0 - prec[int(ie[e_i]), g_i]; g_un = 1.0 - rec[int(ie[e_i]), g_i]
                p_bey = float((~hg[py - y0 + 4]).mean()); g_wo = float((~hp[gy - y0 + 4]).mean())
                geo += np.array([len(pp), len(pp) * min(p_un, p_bey), len(pp) * max(0.0, p_un - p_bey), len(gp), len(gp) * min(g_un, g_wo), len(gp) * max(0.0, g_un - g_wo)])
        return rows, geo
    except Exception:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-500:])], np.zeros(6)


if __name__ == "__main__":
    t0 = time.time()
    t = pd.read_parquet(f"{PRED}/cands_s2.parquet") if COL != "prob" else pd.read_parquet(f"{PRED}/cands.parquet")
    TABLE = {wid: g[["ya", "k", COL]] for wid, g in t.groupby("id")}
    wells = data.wells_table().set_index("id")
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr, _ in res for r in rr]); geo = sum(g for _, g in res)
    if "err" in d.columns and d.err.notna().any():
        print("errors", int(d.err.notna().sum())); print(d[d.err.notna()].err.iloc[0]); d = d[d.err.isna()]
    d["mode"] = d.id.map(wells["mode"])
    d.to_parquet(f"{PRED}/ladder_{COL}_{TAU}.parquet")
    pw = d.groupby("id")[VARS].mean(); pw["mode"] = wells.loc[pw.index, "mode"]
    bym = pw.groupby("mode")[VARS].mean()
    P_ = data.TEST_MODE_P
    rew = (bym.mul(pd.Series({k: P_[k] for k in bym.index}), axis=0)).sum() / sum(P_[k] for k in bym.index)
    out = bym.copy(); out.loc["ALL plain"] = pw[VARS].mean(); out.loc["REWEIGHTED"] = rew
    pd.set_option("display.width", 250)
    print(f"{d.id.nunique()} wells, {len(d)} windows, {COL} >= {TAU}, {time.time() - t0:.0f}s")
    print(out.round(4).to_string())
    print("\ngain of repairing one class alone (mode-reweighted | plain):")
    for v in VARS[1:]:
        print(f"  {v:14s} {rew[v] - rew['base']:+.4f} | {pw[v].mean() - pw['base'].mean():+.4f}")
    ng = d.n_g.sum(); ne = d.n_e.sum()
    print(f"\nper annotated curve: emitted {ne / ng:.3f} | FP beside zone {d.fp_xleak.sum() / ng:.4f} | FP off-curve in zone {d.fp_off.sum() / ng:.4f} | FP duplicate {d.fp_dup.sum() / ng:.4f}"
          f" | FP partial {d.fp_partial.sum() / ng:.4f} | dropped pairable {d.fn_dropped.sum() / ng:.4f} | no candidate {d.fn_nocand.sum() / ng:.4f}")
    cnt = d.groupby("mode")[["fp_xleak", "fp_off", "fp_dup", "fp_partial", "fn_dropped", "fn_nocand"]].sum().div(d.groupby("mode").n_g.sum(), axis=0)
    print(cnt.round(4).to_string())
    print(f"\npairs, share of length: prediction beyond the annotated rows {geo[1] / geo[0]:.4f} | prediction beside the annotation {geo[2] / geo[0]:.4f}"
          f" | annotated rows without prediction {geo[4] / geo[3]:.4f} | annotation beside the prediction {geo[5] / geo[3]:.4f}")
