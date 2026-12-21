"""long sideways jumps (> 256 px between consecutive rows) of the kept curves on wells the tracing model never saw; like join_tab2.py but with the annotation partner matched here and without the inputs that need other models (src, src_any, q* = NaN).
  join_tab9.py <out dir> <number of scored wells> [i/n]     (frame by env SOL_PATH, G1_PRED, G1_TABLE, G1_COL)"""
import sys, os, time, math
OUT, NW = sys.argv[1], float(sys.argv[2]); SH = sys.argv[3] if len(sys.argv) > 3 else "0/1"; K = float(os.environ.get("ALTK", 8.5)); sys.argv = ["x"]
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import variants_g1 as V
from lib import store
L = V.L; M = L.official(); MODE = {"bw": 0, "pal": 1, "rgb": 2, "rgba": 3, "gray": 4}; DEC = dict(max_jump=4000.0, max_gap=8); SOL = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
def one(wid):
    try:
        ws = L.windows_of(wid, V.KM[wid]); nw = len(ws); st = store.open_store(wid); H, W = st.shape[:2]; from lib import data; mo = MODE.get(MD.get(wid, "rgb"), 2); X, m = [], []; G_all = M._Parts(M._parse_curves(SOL[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(SOL[wid][1]), float)
        for w in ws:
            ya = int(w["ya"]); LO = w["lo"].astype(np.float32); HI = w["hi"].astype(np.float32); R = LO.shape[1]; cands = L.wc_ident(w, **DEC); kept = [c["k"] for c in cands]; JJ = {}
            for c in cands:
                k = c["k"]; rr = np.flatnonzero(LO[k] >= 0); l_ = 2.0 * LO[k][rr] + 1.0; h_ = 2.0 * HI[k][rr] + 1.0; dist = np.maximum(0.0, np.maximum(l_[1:] - h_[:-1], l_[:-1] - h_[1:])); t = np.flatnonzero((dist > 256.0) & (np.diff(rr) <= DEC["max_gap"] + 1))
                if len(t): JJ[k] = (rr, l_, h_, t)
            if not JJ: continue
            zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc) if len(zc) else []
            if not G: continue
            c25 = L.wc_ident(w, max_jump=256.0, max_gap=8); P = {q["k"]: M._prepare_sampled([M._Sampled(*M._sample_curve([np.asarray(a, float) for a in q["parts"] if len(a) >= 2]))], zc) for q in c25 if any(len(a) >= 2 for a in q["parts"])}; ks = [k for k, p in P.items() if p is not None]; F = np.array([[M._pair_f(P[k], g) for g in G] for k in ks]) if ks else np.zeros((0, len(G))); r, q = lsa(-F) if len(ks) else ([], []); pr = {ks[a]: b for a, b in zip(r, q) if F[a, b] >= .5}; ink = st.rows(ya, min(H, ya + 2 * R)).min(2) < 170; wt = 100.0 / (NW * nw * len(G))
            for c in cands:
                k = c["k"]
                if k not in JJ: continue
                rr, l_, h_, T = JJ[k]; lo, hi = LO[k], HI[k]; ok = lo >= 0; xmn = 2.0 * lo[ok].min() + 0.5; xmx = 2.0 * hi[ok].max() + 1.5; xr = max(1.0, xmx - xmn); tot = sum(float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) for p in c["parts"]); cl = np.r_[0.0, np.cumsum(np.maximum(2.0, h_ - l_))]; J = []
                for t in T: right = l_[t + 1] > h_[t]; xa = (h_[t] if right else l_[t]) - 0.5; xb = (l_[t + 1] if right else h_[t + 1]) - 0.5; J.append((int(rr[t]), int(rr[t + 1]), xa, ya + 0.9 + 2.0 * rr[t], xb, ya + 0.9 + 2.0 * rr[t + 1], float(cl[t + 1]), float(cl[-1] - cl[t + 1])))
                Ls = np.array([abs(b[4] - b[2]) for b in J]); sg = np.array([np.sign(b[4] - b[2]) for b in J]); ry = np.array([b[3] for b in J]); g = G[pr[k]] if k in pr else None
                for jn, (r0, r1, x0, y0, x1, y1, be, af) in enumerate(J):
                    Lj = abs(x1 - x0); lx, hx = min(x0, x1), max(x0, x1); nc = sum(1 for kk in kept if kk != k and LO[kk, r0] >= 0 and lx + 4 < LO[kk, r0] + HI[kk, r0] + 0.5 < hx - 4); oth = np.arange(len(J)) != jn; nb = np.flatnonzero(oth & (sg != sg[jn])); back = float(np.min(np.abs(ry[nb] - y0))) if len(nb) else 2000.0; yy = np.clip([int(y0) - ya, int(y0) - ya + 1, int(y1) - ya], 0, len(ink) - 1); a_, b_ = int(np.clip(lx + 3, 0, W - 1)), int(np.clip(hx - 3, 1, W)); band = ink[yy, a_:b_] if b_ > a_ else np.zeros((3, 1), bool); hit = net = np.nan
                    if g is not None: n = max(2, int(Lj // 2)); t = np.linspace(0, 1, n); hit = float(np.isfinite(g.tree.query(np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]), distance_upper_bound=4.0 + 1e-9)[0]).mean()); net = wt * 0.5 * (Lj * hit / len(g.pts) - Lj * (1 - hit) / (max(50.0, tot) * (1 + K)))
                    X.append([Lj, Lj / xr, min(x0 - xmn, xmx - x0) / xr, min(x1 - xmn, xmx - x1) / xr, xr, be, af, tot, nc, (y0 - ya) / 1600.0, float(w["prob"][k]), np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, int((np.abs(Ls[oth] - Lj) < 8).sum()), 0, back, len(J), float(band.mean(1).max()), float(band.any(0).mean()), mo, lx - xmn, xmx - hx, 2 * (hi[r0] - lo[r0]), 2 * (hi[r1] - lo[r1]), W]); m.append((ya, int(k), r0, r1, Lj, hit, net))
        st.close()
        if X: X = np.array(X, np.float32); l = X[:, 0]; X[:, 19] = [(np.abs(l - v) < 8).mean() for v in l] if len(l) < 4000 else np.minimum(1, np.searchsorted(np.sort(l), l + 8) - np.searchsorted(np.sort(l), l - 8)) / len(l); np.savez(f"{OUT}/{wid}.npz", X=X, m=np.array(m, np.float64))
        return wid, len(X), ""
    except Exception: import traceback; return wid, -1, traceback.format_exc()[-600:]
if __name__ == "__main__":
    from lib import data
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); MD = data.wells_table().set_index("id")["mode"].to_dict(); i, n = map(int, SH.split("/")); ids = [w for w in sorted(V.KM) if w in SOL][i::n]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=2)
    e = [x for x in r if x[1] < 0]; print(f"shard {SH}: {len(r)} wells | joins {sum(x[1] for x in r if x[1] > 0)} in {sum(x[1] > 0 for x in r)} wells | errors {len(e)} {e[0][2] if e else ''} | {time.time() - t0:.0f}s", flush=True)
