"""12-19: table of ALTERNATIVE RUNS (stretches where a source model traces a kept curve differently, or where the kept curve has no row), with features and,
on held-out wells, the true first-order effect of adding the run to the curve.   alt_tab.py <val|test> <out dir> <alt sidecar> <conf dir> [i/n]
net = annotated points recovered / (2 N_g) - wrong added points / (2 N_c (1 + K)), in plain points of the final score (K from env, default 6.5)"""
import sys, os, time
KIND, OUT, ALT, CONF = sys.argv[1:5]; SH = sys.argv[5] if len(sys.argv) > 5 else "0/1"; K = float(os.environ.get("ALTK", 6.5))
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
if KIND == "test": sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else: import variants_g1 as V
import alt_var as A
from lib import store
L = V.L; M = L.official(); MODE = {"bw": 0, "pal": 1, "rgb": 2, "rgba": 3, "gray": 4}
if KIND == "val":
    _p = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet", columns=["id", "ya", "k", "gi", "n_g", "plen"]); PAIR = {w: {(int(a), int(b)): (int(c), int(d)) for a, b, c, d in zip(g.ya, g.k, g.gi, g.n_g)} for w, g in _p.groupby("id")}
    SOL = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
COLS = ["cls", "len", "plen", "frac", "s_mean", "s_min", "s_t", "s_24", "s_i", "pres", "jp", "q_run", "q_min", "q_edge", "agree", "dx", "jump", "pos", "gap", "border", "ink_a", "ink_c", "col_a", "col_c", "kept_on", "kept_f", "f", "nrows", "Nc", "mode", "wa", "wc", "row"]


def cov(lo, hi, r, x, tol=4.0):
    out = np.zeros(len(r), bool); R = len(lo)
    for d in (-2, -1, 0, 1, 2): q = np.clip(r + d, 0, R - 1); out |= (lo[q] >= 0) & (x >= 2 * lo[q] - tol) & (x <= 2 * hi[q] + 1 + tol)
    return out


def one(wid):
    try:
        C = A.alt_load(wid)
        if not C["idx"]: return None
        ws = L.windows_of(wid, V.KM[wid]); nw = len(ws); QM = A.conf_of(wid, CONF); mo = MODE.get(V.MODE_OF.get(wid, "rgb"), 2); st = store.open_store(wid); H, W = st.shape[:2]; rows_, meta = [], []
        if KIND == "val":
            pr = PAIR.get(wid, {}); G_all = M._Parts(M._parse_curves(SOL[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(SOL[wid][1]), float)
        ZW = {}
        for w in ws:
            ya = int(w["ya"]); ks = np.flatnonzero(w["prob"] >= 0.35); R = w["lo"].shape[1]; img = None; G = None
            if len(ks) == 0: continue
            LO = w["lo"][ks].astype(np.int32); HI = w["hi"][ks].astype(np.int32)
            for ci, k in enumerate(ks):
                i = C["idx"].get((ya, int(k)))
                if i is None: continue
                lo0, hi0 = LO[ci], HI[ci]; p0 = lo0 >= 0; rr = np.flatnonzero(p0); AL = C["lo"][i][:, :R].astype(np.int32); AH = C["hi"][i][:, :R].astype(np.int32); runs = []
                for cl, nm in ((0, "abs"), (1, "dev")): runs += [(cl,) + t for t in A.alt_runs(lo0, hi0, AL, AH, {"smin": 1, "dmin": 3, "Lmin": 4, "cls": nm})]
                if not runs: continue
                if img is None: img = st.rows(ya, min(H, ya + 2 * R)); ink = img.min(2) < 170
                q = QM.get((ya, int(k))); q = (q[:R].astype(np.float32) / 255.0) if q is not None else np.zeros(R, np.float32); c0 = (lo0 + hi0) / 2.0; jp = C["jp"][i]; Nc = float(np.maximum(2, 2 * (hi0[rr] - lo0[rr])).sum())
                def look(lo_, hi_, r_):
                    x = np.clip(np.rint(lo_ + hi_ + 0.5).astype(int)[:, None] + np.arange(-2, 3)[None], 0, W - 1); y = np.minimum(2 * r_, len(ink) - 1)[:, None]; m_ = img[y, x].min(2); j_ = m_.argmin(1); t = np.arange(len(r_)); return ink[y, x].any(1).mean(), img[y[:, 0], x[t, j_]].astype(np.float32)
                sel = rr[:: max(1, len(rr) // 200)]; med = np.median(look(lo0[sel], hi0[sel], sel)[1], 0)
                gi = pr.get((ya, int(k))) if KIND == "val" else None
                if gi is not None:
                    if G is None: zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc)
                    P = G[gi[0]].pts; gr = np.clip(((P[:, 1] - ya) / 2).astype(int), 0, R - 1); miss = ~cov(lo0, hi0, gr, P[:, 0]); tree = G[gi[0]].tree; wt = 100.0 / (415 * nw * max(1, gi[1]))
                dJ = np.maximum(0, np.maximum(AL[:, None] - AH[None], AL[None] - AH[:, None])); PJ = AL >= 0
                for cl, j, x, y, sm in runs:
                    r = np.arange(x, y); r = r[PJ[j][r]]
                    if len(r) < 3: continue
                    near = (dJ[j][:, r] <= 1) & PJ[:, r]; sup = near.sum(0); ms = near.mean(1) >= 0.5; la, ha = AL[j][r], AH[j][r]; ca = (la + ha) / 2.0; wa = np.maximum(2, 2 * (ha - la)); pres = PJ[:, r].any(1).sum()
                    up = rr[rr < x]; dn = rr[rr >= y]; ju = abs(ca[0] - c0[up[-1]]) if len(up) else -1.0; jd = abs(ca[-1] - c0[dn[0]]) if len(dn) else -1.0; pos = 0 if not len(up) else (2 if not len(dn) else 1)
                    ed = np.r_[up[-10:], dn[:10]]; agree = ((np.maximum(0, np.maximum(AL[:, r] - hi0[r][None], lo0[r][None] - AH[:, r])) <= 1) & PJ[:, r] & p0[r][None]).sum(0).mean() if cl else 0.0
                    ia, cola = look(la, ha, r); ka = np.abs(cola - med[None]).sum(1).mean() / 255.0; rc = r[p0[r]]
                    ic, kc = (0.0, 0.0)
                    if len(rc) >= 3: ic, colc = look(lo0[rc], hi0[rc], rc); kc = np.abs(colc - med[None]).sum(1).mean() / 255.0
                    ko, kf = 0.0, 0.0
                    for c2 in range(len(ks)):
                        if c2 != ci:
                            o_ = ((LO[c2][r] >= 0) & (np.maximum(0, np.maximum(LO[c2][r] - ha, la - HI[c2][r])) <= 1)).mean()
                            if o_ > ko: ko, kf = float(o_), float(w["prob"][ks[c2]])
                    X = [cl, len(r), float(wa.sum()), len(r) / max(1, len(rr)), sup.mean(), sup.min(), ms[:6].sum(), ms[7:12].sum(), ms[6], pres, float(jp[ms].mean()) if ms.any() else 0.0, float(q[rc].mean()) if len(rc) else 0.0, float(q[rc].min()) if len(rc) else 0.0,
                         float(q[ed].mean()) if len(ed) else 0.0, agree, float(np.abs(ca[p0[r]] - c0[rc]).mean()) if len(rc) else -1.0, max(ju, jd), pos, (dn[0] - up[-1]) if (len(up) and len(dn)) else (x - 0 if pos == 0 else R - y), min(x, R - y), ia, ic, ka, kc, ko, kf,
                         float(w["prob"][k]), len(rr), Nc, mo, float(wa.mean()), float(np.maximum(2, 2 * (hi0[rc] - lo0[rc])).mean()) if len(rc) else 0.0, x]
                    net = rec = bad = np.nan
                    if gi is not None:
                        s = miss & (gr >= x - 2) & (gr < y + 2); lf = np.full(R, -1); hf = np.full(R, -1); lf[r] = la; hf[r] = ha; rec = float(cov(lf, hf, gr[s], P[s, 0]).sum()) if s.any() else 0.0
                        pts = np.concatenate([np.column_stack([2 * la + 0.5 + f_ * 2 * (ha - la), ya + 0.9 + 2.0 * r]) for f_ in (0.0, 0.25, 0.5, 0.75, 1.0)]); hit = np.isfinite(tree.query(pts, distance_upper_bound=4.0 + 1e-9)[0]).reshape(5, -1).mean(0); inz = np.zeros(len(pts), bool)
                        for x0, y0, x1, y1 in zc: inz |= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
                        bad = float(((1 - hit) * inz.reshape(5, -1).mean(0) * wa).sum()); net = wt * 0.5 * (rec / len(P) - bad / (Nc * (1 + K)))
                    if KIND == "val" and gi is None:             # a curve that plays no part in this window must not be pulled into the annotated zone (a new spurious curve costs half a curve)
                        if ya not in ZW:
                            z_ = zone.copy(); z_[:, 1] = np.maximum(z_[:, 1], ya); z_[:, 3] = np.minimum(z_[:, 3], ya + 1600); z_ = z_[z_[:, 3] > z_[:, 1]]; gw = G_all.window(z_) if len(z_) else []; ZW[ya] = (z_, len(gw), [g_ for q_, g_ in enumerate(gw) if q_ not in {v_[0] for k_, v_ in pr.items() if k_[0] == ya}])
                        z_, ng, free = ZW[ya]
                        if ng:
                            ln = lambda l_, h_, r_: float(sum(((l_ + h_ + 0.5 >= x0) & (l_ + h_ + 0.5 <= x1) & (ya + 0.9 + 2.0 * r_ >= y0) & (ya + 0.9 + 2.0 * r_ <= y1)) * np.maximum(2, 2 * (h_ - l_)) for x0, y0, x1, y1 in z_).sum())
                            if ln(lo0[rr], hi0[rr], rr) < 50 and ln(la, ha, r) >= 40: net = -100.0 / (415 * nw * max(1, ng)) * 0.465; rec = 0.0; bad = -1.0
                            if free:                             # ... unless the stretch makes the curve cover an annotated curve nobody else covers
                                lf = lo0.copy(); hf = hi0.copy(); lf[r] = la; hf[r] = ha
                                for g_ in free:
                                    q_ = g_.pts; gq = np.clip(((q_[:, 1] - ya) / 2).astype(int), 0, R - 1); c1 = cov(lf, hf, gq, q_[:, 0]).mean()
                                    if c1 < 0.4 or c1 - cov(lo0, hi0, gq, q_[:, 0]).mean() < 0.2: continue
                                    h_ = np.isfinite(g_.tree.query(np.column_stack([la + ha + 0.5, ya + 0.9 + 2.0 * r]), distance_upper_bound=4.0 + 1e-9)[0]).mean()
                                    if h_ >= 0.5: net = 100.0 / (415 * nw * max(1, ng)) * 0.435; rec = -1.0; bad = 0.0
                    rows_.append(X); meta.append((ya, int(k), j, x, y, net, rec, bad))
        st.close()
        if rows_: np.savez(f"{OUT}/{wid}.npz", X=np.array(rows_, np.float32), m=np.array(meta, np.float64))
        return (wid, len(rows_), float(np.nansum(np.maximum(0, [t[5] for t in meta]))), float(np.nansum([t[5] for t in meta])))
    except Exception:
        import traceback
        return (wid, -1, traceback.format_exc()[-500:], 0)


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); A.ALTDIR = ALT; i, n = map(int, SH.split("/")); ids = sorted((w for w in V.KM), key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i::n]
    with get_context("fork").Pool(9) as pool: r = [x for x in pool.map(one, ids, chunksize=1) if x]
    bad = [x for x in r if x[1] < 0]; ok = [x for x in r if x[1] >= 0]; print(f"shard {SH}: {len(ok)} wells | runs {sum(x[1] for x in ok)} | all runs added {sum(x[3] for x in ok):+.3f} pt | perfect choice {sum(x[2] for x in ok):+.3f} pt | errors {len(bad)} | {time.time() - t0:.0f}s", flush=True)
    if bad: print(bad[0][2])
