"""nearly straight candidates (residual <= RES px over >= 300 px) of every window with image features; held-out: target and value.   cand.py <val|test> <out> [i/n]"""
import sys, os, math; KIND, OUT = sys.argv[1:3]; i_, n_ = map(int, (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/")); RES = float(os.environ.get("RES", 9)); sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
if KIND == "test": sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else: import variants_g1 as V
from lib import store
L = V.L; M = L.official(); MODE = {"bw": 0, "pal": 1, "rgb": 2, "rgba": 3, "gray": 4}; DEC = dict(max_jump=256.0, max_gap=8, tau=0.01); S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)} if KIND == "val" else {}
COLS = ["f", "res", "xr", "slope", "yr", "cov", "ink", "sat", "r", "g", "b", "dark", "width", "side", "gap_n", "hue_cols", "same_x", "same_f", "n_kept", "near", "near_f", "zc", "zmax", "xrel", "mode", "W", "nw", "qual", "zfrac", "msc", "rank", "wig", "dl", "dr"]
def one(wid):
    try:
        ws = L.windows_of(wid, V.KM[wid]); nw = len(ws); st = store.open_store(wid); H, W = st.shape[:2]; mo = MODE.get(V.MODE_OF.get(wid, "rgb"), 2); rows, meta = [], []
        if KIND == "val": G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float)
        for wi, w in enumerate(ws):
            ya = int(w["ya"]); ks = np.flatnonzero(w["prob"] >= .01)
            if len(ks) == 0: continue
            LO, HI = w["lo"][ks].astype(float), w["hi"][ks].astype(float); sc = w["prob"][ks].astype(float); med = np.array([np.median((LO[c] + HI[c] + .5)[LO[c] >= 0]) if (LO[c] >= 0).any() else -1e4 for c in range(len(ks))]); im = None; T = {}
            for c, k in enumerate(ks):
                r = np.flatnonzero(LO[c] >= 0)
                if len(r) < int(os.environ.get("MINR", 150)): continue
                x = LO[c][r] + HI[c][r] + .5; y = 2. * r + .9; kf = np.polyfit(y, x, 1); rs = x - np.polyval(kf, y); qa, qb = np.quantile(rs, [.03, .97]); res = qb - qa
                if res > RES: continue
                if im is None:
                    im = st.rows(ya, min(H, ya + 1600)); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3]; mn = im.min(2).astype(np.int16); mxx = im.max(2).astype(np.int16)
                yy = np.clip(np.rint(y).astype(int), 0, im.shape[0] - 1); xx = np.clip(np.rint(x).astype(int), 0, W - 1); best = np.full(len(yy), 255.); col = np.zeros((len(yy), 3)); wd = np.zeros(len(yy))
                for dx in range(-3, 4):
                    v = im[yy, np.clip(xx + dx, 0, W - 1)].astype(float); m = v.min(1); t = m < best; best[t] = m[t]; col[t] = v[t]; wd += m < 190
                ink = best < 200; far = np.mean([(mn[yy, np.clip(xx + dx, 0, W - 1)] < 190).mean() for dx in (-9, 9)]); md = np.median(col[ink], 0) if ink.sum() > 10 else np.full(3, 255.); sat = float(md.max() - md.min()); gaps = np.diff(np.r_[0, (~ink).astype(int), 0]); ng = int((gaps == 1).sum())
                if sat >= 60:                                                                      # columns of the window with mostly the same colour: a coloured grid has many
                    sub = im[::8]; d_ = np.abs(sub.astype(np.int16) - md.astype(np.int16)).max(2) < 50; hc = int((d_.mean(0) > .5).sum())
                else: sub = mn[::8] < 110; hc = int((sub.mean(0) > .8).sum())
                o = [j for j in range(len(ks)) if j != c and abs(med[j] - med[c]) < 12]; zc = np.asarray(w["zcol"], float) if "zcol" in w and np.size(w["zcol"]) > 1 else np.zeros(1); z_ = zc[min(len(zc) - 1, max(0, int(med[c] // 8)))]
                oth = med[(sc >= .35) & (np.arange(len(ks)) != c)]; dl = min([med[c] - a for a in oth if a < med[c]], default=999.); dr = min([a - med[c] for a in oth if a > med[c]], default=999.)
                rows.append([sc[c], res, np.ptp(x), abs(kf[0]) * 1000, np.ptp(y), len(r) / max(1., np.ptp(y) / 2 + 1), ink.mean(), sat, *md, float(np.median(best[ink])) if ink.any() else 255., float(np.median(wd)), far, ng, hc, 0, 0, int((sc >= .35).sum()), len(o), max([sc[j] for j in o], default=0.), z_, zc.max(), med[c] / W, mo, W, nw, w["qual"][k], w["zfrac"][k], w["msc"][k], int((sc > sc[c]).sum()), float(np.abs(np.diff(x)).mean()), dl, dr]); T[c] = len(rows) - 1; meta.append([ya, int(k), med[c], -1, 0., 0., 0.])
            if KIND == "val" and T:
                zc_ = zone.copy(); zc_[:, 1] = np.maximum(zc_[:, 1], ya); zc_[:, 3] = np.minimum(zc_[:, 3], ya + 1600); zc_ = zc_[zc_[:, 3] > zc_[:, 1]]; G = G_all.window(zc_) if len(zc_) else []
                if G:
                    C = {q["k"]: q["parts"] for q in L.wc_ident(w, **DEC)}; P = {}
                    for c, k in enumerate(ks):
                        if int(k) in C: p_ = M._prepare_sampled([M._Sampled(*M._sample_curve([np.asarray(a, float) for a in C[int(k)] if len(a) >= 2]))], zc_); P.update({c: p_} if p_ is not None else {})
                    cs = list(P); F = np.array([[M._pair_f(P[c], g) for g in G] for c in cs]) if cs else np.zeros((0, len(G))); kp = [a for a, c in enumerate(cs) if sc[c] >= .35]; Fk = F[kp] if kp else np.zeros((0, len(G))); r_, q_ = lsa(-Fk) if kp else (np.zeros(0, int), np.zeros(0, int)); ok = Fk[r_, q_] >= .5 if kp else np.zeros(0, bool); mt = {kp[a]: int(b) for a, b in zip(r_[ok], q_[ok])}; pg = set(mt.values()); D_ = max(.5, len(pg) + .5 * (len(G) - len(pg)) + .5 * (len(kp) - len(pg))); Sw = Fk[r_, q_][ok].sum() / D_ if kp else 0.
                    for a, c in enumerate(cs):
                        if c not in T: continue
                        if a in kp: y_, ff = int(a in mt), (F[a, mt[a]] if a in mt else 0.)
                        else: free = [j for j in range(len(G)) if j not in pg and F[a, j] >= .5]; y_, ff = int(bool(free)), (max(F[a, j] for j in free) if free else 0.)
                        meta[T[c]][3:] = [y_, ff, Sw, 100 / (D_ * nw * 415)]
        st.close()
        if not rows: return 0
        X = np.array(rows, np.float32); m = np.array(meta, float)
        for a in range(len(X)): s_ = np.abs(m[:, 2] - m[a, 2]) < 5; X[a, COLS.index("same_x")] = len(np.unique(m[s_, 0])) / nw; X[a, COLS.index("same_f")] = X[s_, 0].mean()
        np.savez(f"{OUT}/{wid}.npz", X=X, m=m); return len(X)
    except Exception:
        import traceback; print(wid, traceback.format_exc()[-400:], flush=True); return -1
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); ids = sorted(V.KM, key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i_::n_]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    print(f"shard {i_}/{n_}: {len(r)} wells, straight candidates {sum(x for x in r if x > 0)}, errors {sum(x < 0 for x in r)}")
