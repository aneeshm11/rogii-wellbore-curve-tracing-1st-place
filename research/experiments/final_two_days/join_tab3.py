"""12-19: every sideways jump > 64 px between consecutive rows of the kept curves when the decode joins all of them (max_jump 4000), current per-mode frame.
  join_tab.py <val|test> <out dir> <alt sidecar> <conf dir> [i/n]   -> <out>/<wid>.npz: m (ya, k, part, seg, L, hit share on the paired annotation, net pt), X"""
import sys, os, time
KIND, OUT, ALT, CONF = sys.argv[1:5]; SH = sys.argv[5] if len(sys.argv) > 5 else "0/1"; K = float(os.environ.get("ALTK", 6.5))
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
if KIND == "test": sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else: import variants_g1 as V
import alt_var as A
from lib import store
L = V.L; M = L.official(); MODE = {"bw": 0, "pal": 1, "rgb": 2, "rgba": 3, "gray": 4}; DEC = dict(max_jump=4000.0, max_gap=8)
if KIND == "val":
    _p = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet", columns=["id", "ya", "k", "gi", "n_g"]); PAIR = {w: {(int(a), int(b)): (int(c), int(d)) for a, b, c, d in zip(g.ya, g.k, g.gi, g.n_g)} for w, g in _p.groupby("id")}
    SOL = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
COLS = ["L", "Lrel", "e0", "e1", "xr", "before", "after", "plen", "ncross", "ypos", "f", "q0", "q1", "q0m", "q1m", "qmean", "src", "src_any", "same_w", "same_well", "back", "njump", "ink", "ink_any", "mode", "xlo", "xhi", "w0", "w1", "W"]


def one(wid):
    try:
        C = A.alt_load(wid); ws = L.windows_of(wid, V.KM[wid]); nw = len(ws); QM = A.conf_of(wid, CONF); mo = MODE.get(V.MODE_OF.get(wid, "rgb"), 2); st = store.open_store(wid); H, W = st.shape[:2]; X, m = [], []
        if KIND == "val": pr = PAIR.get(wid, {}); G_all = M._Parts(M._parse_curves(SOL[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(SOL[wid][1]), float)
        for w in ws:
            ya = int(w["ya"]); cands = L.wc_ident(w, **DEC); LO = w["lo"].astype(np.float32); HI = w["hi"].astype(np.float32); R = LO.shape[1]; ink = None; G = None; kept = [c["k"] for c in cands]; new = []
            for c in cands:
                k = c["k"]; lo, hi = LO[k], HI[k]; ok = lo >= 0; xmn = 2.0 * lo[ok].min() + 0.5; xmx = 2.0 * hi[ok].max() + 1.5; xr = max(1.0, xmx - xmn); q = QM.get((ya, int(k))); q = q[:R].astype(np.float32) / 255.0 if q is not None else np.zeros(R, np.float32); i = C["idx"].get((ya, int(k)))
                cen = lo + hi + 0.5; gi = pr.get((ya, int(k))) if KIND == "val" else None; J = []; tot = sum(float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) for p in c["parts"])
                rr = np.flatnonzero(ok); l_ = 2.0 * lo[rr] + 1.0; h_ = 2.0 * hi[rr] + 1.0; dist = np.maximum(0.0, np.maximum(l_[1:] - h_[:-1], l_[:-1] - h_[1:])); cl = np.r_[0.0, np.cumsum(np.maximum(2.0, h_ - l_))]
                for t in np.flatnonzero((dist > float(os.environ.get("JMIN", 256))) & (dist <= float(os.environ.get("JMAX", 1e9))) & (np.diff(rr) <= DEC["max_gap"] + 1)):          # exactly the gaps at which the j256 decode starts a new part
                    right = l_[t + 1] > h_[t]; xa = (h_[t] if right else l_[t]) - 0.5; xb = (l_[t + 1] if right else h_[t + 1]) - 0.5
                    J.append((int(rr[t]), int(rr[t + 1]), np.array([xa, ya + 0.9 + 2.0 * rr[t]]), np.array([xb, ya + 0.9 + 2.0 * rr[t + 1]]), float(cl[t + 1]), float(cl[-1] - cl[t + 1])))
                if not J: continue
                if ink is None: ink = st.rows(ya, min(H, ya + 2 * R)).min(2) < 170
                Ls = np.array([abs(b[0] - a[0]) for _, _, a, b, _, _ in J]); sg = np.array([np.sign(b[0] - a[0]) for _, _, a, b, _, _ in J]); ry = np.array([a[1] for _, _, a, b, _, _ in J])
                if gi is not None:
                    if G is None: zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc)
                    g = G[gi[0]]; wt = 100.0 / (415 * nw * max(1, gi[1]))
                for jn, (pi, si, a, b, be, af) in enumerate(J):
                    x0, y0 = a; x1, y1 = b; Lj = abs(x1 - x0); r0, r1 = pi, si; lx, hx = min(x0, x1), max(x0, x1)
                    nc = sum(1 for kk in kept if kk != k and LO[kk, r0] >= 0 and lx + 4 < LO[kk, r0] + HI[kk, r0] + 0.5 < hx - 4); s_ok = s_any = 0
                    if i is not None:
                        al = C["lo"][i][:, max(0, r0 - 2):r1 + 3].astype(np.float32); ah = C["hi"][i][:, max(0, r0 - 2):r1 + 3].astype(np.float32)
                        for t in range(len(al)):
                            o = al[t] >= 0
                            if o.any(): mn, mxx = 2 * al[t][o].min(), 2 * ah[t][o].max() + 1; s_ok += int(abs(mn - lx) < 0.1 * Lj + 6 and abs(mxx - hx) < 0.1 * Lj + 6); s_any += int(mxx - mn > 0.5 * Lj)
                    oth = np.arange(len(J)) != jn; nb = np.flatnonzero(oth & (sg != sg[jn])); back = float(np.min(np.abs(ry[nb] - y0))) if len(nb) else 2000.0
                    yy = np.clip([int(y0) - ya, int(y0) - ya + 1, int(y1) - ya], 0, len(ink) - 1); xa, xb = int(np.clip(lx + 3, 0, W - 1)), int(np.clip(hx - 3, 1, W)); band = ink[yy, xa:xb] if xb > xa else np.zeros((3, 1), bool); iy = float(band.mean(1).max()); ia = float(band.any(0).mean())
                    w0 = 2 * (hi[r0] - lo[r0]) if ok[r0] else 0; w1 = 2 * (hi[r1] - lo[r1]) if ok[r1] else 0; hit = net = np.nan
                    if gi is not None:
                        n = max(2, int(Lj // 2)); t = np.linspace(0, 1, n); hit = float(np.isfinite(g.tree.query(np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]), distance_upper_bound=4.0 + 1e-9)[0]).mean()); net = wt * 0.5 * (Lj * hit / len(g.pts) - Lj * (1 - hit) / (max(50.0, tot) * (1 + K)))
                    qp = q[max(0, r0 - 10):r0 + 1]; qn = q[r1:r1 + 11]
                    new.append([Lj, Lj / xr, min(x0 - xmn, xmx - x0) / xr, min(x1 - xmn, xmx - x1) / xr, xr, be, af, tot, nc, (y0 - ya) / 1600.0, float(w["prob"][k]), q[r0], q[r1], qp.mean(), qn.mean(), q[ok].mean(), s_ok, s_any, int((np.abs(Ls[oth] - Lj) < 8).sum()), 0, back, len(J), iy, ia, mo, lx - xmn, xmx - hx, w0, w1, W]); m.append((ya, int(k), pi, si, Lj, hit, net))
            X += new
        st.close()
        if X:
            X = np.array(X, np.float32); l = X[:, 0]; X[:, COLS.index("same_well")] = [(np.abs(l - v) < 8).mean() for v in l] if len(l) < 4000 else np.minimum(1, np.searchsorted(np.sort(l), l + 8) - np.searchsorted(np.sort(l), l - 8)) / len(l); np.savez(f"{OUT}/{wid}.npz", X=X, m=np.array(m, np.float64))
        return wid, len(X), ""
    except Exception:
        import traceback
        return wid, -1, traceback.format_exc()[-500:]


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); A.ALTDIR = ALT; i, n = map(int, SH.split("/")); ids = sorted(V.KM, key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i::n]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    bad = [x for x in r if x[1] < 0]; print(f"shard {SH}: {len(r)} wells | jumps {sum(max(0, x[1]) for x in r)} | errors {len(bad)} | {time.time() - t0:.0f}s", flush=True)
    if bad: print(bad[0][2])
