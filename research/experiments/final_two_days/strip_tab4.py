"""12-20: track-edge strips.  For every kept curve and side: the part of its path within DEL px of its own x-extreme, features, and on held-out wells the true first-order
effect (plain pt) of leaving that strip out: a curve of an unannotated track stops counting (+0.465 curve), an annotated curve loses recall.
  strip_tab.py <val|test> <out dir> [i/n]   -> <out>/<wid>.npz: m (ya, k, side 0 left / 1 right, cut x, net), X"""
import sys, os, math, time
KIND, OUT = sys.argv[1:3]; SH = sys.argv[3] if len(sys.argv) > 3 else "0/1"; DEL = float(os.environ.get("STRIP", 26))
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
if KIND == "test": sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else: import variants_g1 as V
from lib import store
L = V.L; M = L.official(); MODE = {"bw": 0, "pal": 1, "rgb": 2, "rgba": 3, "gray": 4}
if KIND == "val":
    _p = pd.read_parquet(os.environ.get("RD_DIR", "/workspace/scratch/fx/rd") + "/pairs.parquet", columns=["id", "ya", "k", "gi", "n_g"]); PAIR = {w: {(int(a), int(b)): int(c) for a, b, c in zip(g.ya, g.k, g.gi)} for w, g in _p.groupby("id")}; SOL = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
    _w = pd.read_parquet(os.environ["RD_DIR"] + "/win.parquet").assign(missed=lambda t: t.n_g - t.pairs, spurious=lambda t: t.n_p - t.pairs) if os.environ.get("RD_DIR") else pd.read_parquet("/workspace/scratch/fx/dc_k35_win.parquet"); WIN = {(a, int(b)): (float(c), max(0.5, float(d) + 0.5 * float(e) + 0.5 * float(f))) for a, b, c, d, e, f in zip(_w.id, _w.ya, _w.S, _w.pairs, _w.missed, _w.spurious)}
COLS = ["e", "slen", "visits", "maxrun", "srows", "f", "qual", "msc", "zfrac", "range", "spread", "nrow", "tot", "z_home", "z_strip", "z_bey", "z_in", "z_max", "dz", "n_bey", "d_bey", "f_bey", "n_same", "n_edge", "line", "mode", "W", "room", "xrel", "side", "nkept", "opp", "dark", "pile", "beyond", "pile_own", "thick",
        "fw_own", "fw_kept", "fw_same", "fw_bey", "nw_bey", "nw_hi", "nw_same", "zw_home", "zw_strip", "zw_bey", "zw_in", "zw_dz", "zw_rel", "nwin"]


def cov(lo, hi, r, x, tol=4.0):
    out = np.zeros(len(r), bool); R = len(lo)
    for d in (-2, -1, 0, 1, 2): q = np.clip(r + d, 0, R - 1); out |= (lo[q] >= 0) & (x >= 2 * lo[q] - tol) & (x <= 2 * hi[q] + 1 + tol)
    return out


def one(wid):
    try:
        ws = L.windows_of(wid, V.KM[wid]); nw = len(ws); mo = MODE.get(V.MODE_OF.get(wid, "rgb"), 2); st = store.open_store(wid); H, W = st.shape[:2]; X, m = [], []
        if KIND == "val": pr = PAIR.get(wid, {}); G_all = M._Parts(M._parse_curves(SOL[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(SOL[wid][1]), float)
        EW, EM, EL, ER, EF = [], [], [], [], []                  # extremes of every kept curve of the well: window, median x, left, right, score
        CW, CM, CF = [], [], []                                  # every candidate with score >= .05: window, median x, score
        for wi_, w in enumerate(ws):
            for k in np.flatnonzero((w["prob"] >= 0.05) & (w["prob"] < 0.35)):
                l_ = w["lo"][k].astype(np.float64); h_ = w["hi"][k].astype(np.float64); q = np.flatnonzero(l_ >= 0)
                if len(q) >= 25: CW.append(wi_); CM.append(float(np.median(l_[q] + h_[q] + 0.5))); CF.append(float(w["prob"][k]))
            for k in np.flatnonzero(w["prob"] >= 0.35):
                l_ = w["lo"][k].astype(np.float64); h_ = w["hi"][k].astype(np.float64); q = np.flatnonzero(l_ >= 0)
                if len(q) >= 25: EW.append(wi_); EM.append(float(np.median(l_[q] + h_[q] + 0.5))); EL.append(2 * l_[q].min()); ER.append(2 * h_[q].max() + 1); EF.append(float(w["prob"][k])); CW.append(wi_); CM.append(EM[-1]); CF.append(EF[-1])
        EW, EM, EL, ER, EF = np.array(EW), np.array(EM), np.array(EL), np.array(ER), np.array(EF); CW, CM, CF = np.array(CW), np.array(CM), np.array(CF); zs_ = [np.asarray(w["zcol"], float) for w in ws if "zcol" in w and np.size(w["zcol"]) > 1]; ZW = np.mean(zs_, 0) if zs_ and len({len(z_) for z_ in zs_}) == 1 else np.zeros(1); share = lambda m_: len(np.unique(EW[m_])) / max(1, nw)
        for w in ws:
            ya = int(w["ya"]); ks = np.flatnonzero(w["prob"] >= 0.35)
            if len(ks) == 0: continue
            LO = w["lo"][ks].astype(np.float64); HI = w["hi"][ks].astype(np.float64); R = LO.shape[1]; zcol = np.asarray(w["zcol"], float) if "zcol" in w and np.size(w["zcol"]) else np.zeros(1); col = None; G = None; S = []
            for ci in range(len(ks)):
                r = np.flatnonzero(LO[ci] >= 0); c = LO[ci][r] + HI[ci][r] + 0.5; S.append(None if len(r) < 25 else (r, 2 * LO[ci][r], 2 * HI[ci][r] + 1, float(np.median(c)), *np.quantile(c, [.1, .9])))
            zv = lambda a, b: float(zcol[max(0, min(len(zcol) - 1, int(a // 8))):max(1, min(len(zcol), int(b // 8) + 1))].mean()) if len(zcol) > 1 and b >= a and a < 8 * len(zcol) and b >= 0 else 0.0
            zw = lambda a, b: float(ZW[max(0, min(len(ZW) - 1, int(a // 8))):max(1, min(len(ZW), int(b // 8) + 1))].mean()) if len(ZW) > 1 and b >= a and a < 8 * len(ZW) and b >= 0 else 0.0
            def wide(med, xl, xr, edge, side, q1, q9):
                a = np.abs(CM - med) < 40; best = np.zeros(nw); np.maximum.at(best, CW[a], CF[a]); kb = np.abs(EM - med) < 40; sm = (EM >= xl - 8) & (EM <= xr + 8) & ~kb; by = ((EM < xl) & (EM > xl - 800)) if side == 0 else ((EM > xr) & (EM < xr + 800))
                h, t, b, i = zw(med - 8, med + 8), (zw(edge - 12, edge + 4) if side else zw(edge - 4, edge + 12)), (zw(edge + 8, edge + 120) if side else zw(edge - 120, edge - 8)), zw(q1, q9)
                return [best.mean(), EF[kb].mean() if kb.any() else 0.0, EF[sm].mean() if sm.any() else -1.0, EF[by].mean() if by.any() else -1.0, by.sum() / nw, (by & (EF > .9)).sum() / nw, sm.sum() / nw, h, t, b, i, b - i, b / max(1e-3, ZW.max()), nw]
            for ci, k in enumerate(ks):
                if S[ci] is None: continue
                r, a, b, med, q1, q9 = S[ci]; ln = np.maximum(2.0, b - a); tot = float(ln.sum()); xl, xr = float(a.min()), float(b.max())
                if xr - xl < 4 * DEL: continue
                for side in (0, 1):
                    cut = xl + DEL if side == 0 else xr - DEL; part = np.clip((cut - a) if side == 0 else (b - cut), 0, None); ins = part > 0; pl = np.where(ins, np.maximum(2.0, np.minimum(part, b - a)), 0.0); sl = float(pl.sum()); room = xl if side == 0 else W - xr
                    if sl < 40 or room < 30: continue
                    if col is None: im = st.rows(ya, min(H, ya + 2 * R)); mn = im.min(2); col = (mn < 170).mean(0); dk = mn.mean(0)
                    d = np.flatnonzero(np.diff(np.r_[0, ins.astype(np.int8), 0])); runs = d[1::2] - d[::2]; edge = xl if side == 0 else xr; e0, e1 = int(max(0, edge - 7)), int(min(W, edge + 8))
                    bey = [j for j in range(len(ks)) if j != ci and S[j] is not None and ((S[j][3] < xl) if side == 0 else (S[j][3] > xr))]; same = [j for j in range(len(ks)) if j != ci and S[j] is not None and xl - 8 <= S[j][3] <= xr + 8]
                    db = min((abs(S[j][3] - edge) for j in bey), default=3000.0); fb = max((float(w["prob"][ks[j]]) for j in bey if abs(S[j][3] - edge) < 800), default=0.0); ne = sum(1 for j in same if abs((S[j][1].min() if side == 0 else S[j][2].max()) - edge) <= 6)
                    zh = zv(med - 8, med + 8); zs = zv(edge - 12, edge + 4) if side else zv(edge - 4, edge + 12); zb = zv(edge + 8, edge + 120) if side else zv(edge - 120, edge - 8); zi = zv(q1, q9)
                    X.append([sl / tot, sl, len(runs), runs.max(), ins.sum(), w["prob"][k], w["qual"][k], w["msc"][k], w["zfrac"][k], xr - xl, q9 - q1, len(r), tot, zh, zs, zb, zi, zcol.max(), zb - zi, len(bey), db, fb, len(same), ne, col[e0:e1].max() if e1 > e0 else 0, mo, W, room, (edge - med) / max(1.0, xr - xl), side, len(ks), 0, dk[e0:e1].min() if e1 > e0 else 255,
                              share(np.abs((EL if side == 0 else ER) - edge) <= 4), share(((EL < edge - 8) & (EM > edge) & (EM < xr + 10)) if side == 0 else ((ER > edge + 8) & (EM < edge) & (EM > xl - 10))),
                              share((np.abs((EL if side == 0 else ER) - edge) <= 4) & (np.abs(EM - med) < 40)), int((col[e0:e1] > 0.9).sum()) if e1 > e0 else 0, *wide(med, xl, xr, edge, side, q1, q9)]); net = np.nan
                    if KIND == "val":
                        if G is None: zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc) if len(zc) else []
                        if len(G):
                            S_w, D_w = WIN.get((wid, ya), (0.9, float(len(G)))); wt = 100.0 / (415 * nw * D_w); gi = pr.get((ya, int(k))); lo1, hi1 = LO[ci].copy(), HI[ci].copy()
                            if side == 0: out_ = 2 * hi1 + 1 < cut; lo1 = np.where(lo1 >= 0, np.maximum(lo1, cut / 2), -1)
                            else: out_ = 2 * lo1 > cut; hi1 = np.minimum(hi1, (cut - 1) / 2)
                            lo1 = np.where(out_, -1, lo1)
                            if gi is not None:
                                P = G[gi].pts; gr = np.clip(((P[:, 1] - ya) / 2).astype(int), 0, R - 1); lost = (cov(LO[ci], HI[ci], gr, P[:, 0]) & ~cov(lo1, hi1, gr, P[:, 0])).mean(); net = -wt * 0.5 * float(lost)
                            else:
                                y = ya + 0.9 + 2.0 * np.arange(R)
                                def inz(l_, h_):
                                    ok = l_ >= 0; t = 0.0
                                    for x0, y0, x1, y1 in zc: q = ok & (y >= y0) & (y <= y1); t += np.where(q, np.clip(np.minimum(2 * h_ + 1, x1) - np.maximum(2 * l_, x0), 0, None) + 2.0 * ((l_ + h_ + 0.5 >= x0) & (l_ + h_ + 0.5 <= x1)), 0).sum()
                                    return t
                                i0, i1 = inz(LO[ci], HI[ci]), inz(lo1, hi1); net = 0.5 * S_w * wt * ((i0 >= 50) * 1.0 - (i1 >= 50) * 1.0)
                    m.append((ya, int(k), side, cut, net))
        st.close()
        if X:
            X = np.array(X, np.float32); m = np.array(m, np.float64); key = {(int(q[0]), int(q[1]), int(q[2])): i for i, q in enumerate(m)}
            for i, q in enumerate(m): j = key.get((int(q[0]), int(q[1]), 1 - int(q[2]))); X[i, COLS.index("opp")] = X[j, 0] if j is not None else 0
            np.savez(f"{OUT}/{wid}.npz", X=X, m=m)
        return wid, len(X), float(np.nansum(np.maximum(0, [q[4] for q in m]))) if len(m) else 0.0, float(np.nansum([q[4] for q in m])) if len(m) else 0.0
    except Exception:
        import traceback
        return wid, -1, traceback.format_exc()[-500:], 0


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); i, n = map(int, SH.split("/")); ids = sorted(V.KM, key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i::n]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    bad = [x for x in r if x[1] < 0]; ok = [x for x in r if x[1] >= 0]; print(f"shard {SH}: {len(ok)} wells | strips {sum(x[1] for x in ok)} | all left out {sum(x[3] for x in ok):+.3f} pt | perfect choice {sum(x[2] for x in ok):+.3f} pt | errors {len(bad)} | {time.time() - t0:.0f}s", flush=True)
    if bad: print(bad[0][2])
