"""12-19: row features for ranking stroke rows inside every kept curve (production per-mode frame).
  rk_feat.py <val|test> <out dir> <alt sidecar dir> '<json list of confidence dirs>' [shard i/n]
Eligible rows as in dots_for (width > 3 px, >= 16 rows from the curve's ends, >= 16 px inside its x-range), at most the 400 widest per curve.
<out>/<wid>.npz: ya, k, row (int32), w (px), X [n, F] float32, y (hit share of the production stroke; nan = unknown)."""
import sys, os, json, time
KIND, OUT, ALT, CONF = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]); SH = sys.argv[5] if len(sys.argv) > 5 else "0/1"
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np
from multiprocessing import get_context
if KIND == "test":
    sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else:
    import variants_g1 as V
from lib import store
L = V.L; MODE = {"bw": 0, "pal": 1, "rgb": 2, "rgba": 3, "gray": 4}
RD = "/workspace/scratch/fx/rd/rows"; CAP = 400; NSW = int(os.environ.get("NSW", 10))
NAMES = ["lw", "q", "q_rank", "q_mean", "q_min3", "n_agree", "n_pres", "dc_mean", "dc_max", "swp", "lw_prev", "lw_next", "run", "dend", "xm", "near", "n12", "f", "nrows", "wshare",
         "tort", "ink_seg", "ink_full", "ink_c", "col_d", "col_s", "col_sd", "mode", "q_sd", "n_alt", "q_smooth",
         "na_s10", "na_s40", "q_s40", "dash_s", "dash_rel", "thick_s", "thick_rel", "contact", "pos", "col_s40", "w_s20", "q_min40"]


def smooth(v, r=15):
    c = np.r_[0.0, np.cumsum(v)]; n = len(v); a = np.maximum(0, np.arange(n) - r); b = np.minimum(n, np.arange(n) + r + 1); return (c[b] - c[a]) / (b - a)


def one(wid):
    try:
        ws = L.windows_of(wid, V.KM[wid]); p = f"{ALT}/{wid}.npz"
        if not os.path.exists(p): return wid, 0
        z = np.load(p); idx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["ya"], z["k"]))}; AL_, AH_ = z["lo"], z["hi"]
        qs = []
        for d in CONF:
            pq = f"{d}/{wid}.npz"
            if os.path.exists(pq):
                zq = np.load(pq); qs.append(({(int(a), int(b)): i for i, (a, b) in enumerate(zip(zq["ya"], zq["k"]))}, zq["q"]))
        lab = np.load(f"{RD}/{wid}.npz") if (KIND == "val" and os.path.exists(f"{RD}/{wid}.npz")) else None; lk = set(lab.files) if lab is not None else set()
        st = store.open_store(wid); H = st.shape[0]; W = st.shape[1]; mo = MODE.get(V.MODE_OF.get(wid, "rgb"), 2)
        YA, K, RW, WD, XX, YY = [], [], [], [], [], []
        for w in ws:
            ks = np.flatnonzero(w["prob"] >= 0.35)
            if len(ks) == 0: continue
            ya = int(w["ya"]); LO = w["lo"][ks].astype(np.float32); HI = w["hi"][ks].astype(np.float32); PR = LO >= 0; R = LO.shape[1]
            img = st.rows(ya, min(H, ya + 2 * R)); mn = img.min(2); ink = mn < 170; cs = np.concatenate([np.zeros((len(ink), 1), np.int32), np.cumsum(ink, 1, dtype=np.int32)], 1)
            jj = np.arange(ink.shape[1], dtype=np.int32)[None]; last0 = np.maximum.accumulate(np.where(~ink, jj, -1), 1); next0 = np.minimum.accumulate(np.where(~ink, jj, ink.shape[1])[:, ::-1], 1)[:, ::-1]
            for ci, k in enumerate(ks):
                lo, hi, pres = LO[ci], HI[ci], PR[ci]; rows = np.flatnonzero(pres)
                if len(rows) < 40: continue
                wd = (hi - lo) * 2.0; dend = np.minimum(np.arange(R) - rows[0], rows[-1] - np.arange(R)); cxr = lo + hi + 0.5
                xmn = 2.0 * lo[rows].min() + 0.5; xmx = 2.0 * hi[rows].max() + 1.5; xm = np.minimum(cxr - xmn, xmx - cxr)
                e = np.flatnonzero(pres & (wd > 3.0) & (dend >= 16) & (xm >= 16))
                if len(e) >= NSW: continue                       # curves with enough sideways rows are handled by the sweep ranker
                e = np.flatnonzero(pres & (wd <= 3.0) & (dend >= 8)); e = e[e % 3 == 0]
                if len(e) < 24: continue
                i = idx.get((ya, int(k)))
                c0 = (lo + hi) / 2
                if i is not None:
                    AL = AL_[i][:, :R].astype(np.float32); AH = AH_[i][:, :R].astype(np.float32); P = AL >= 0; dc = np.abs((AL + AH) / 2 - c0[None]); dc = np.where(P, dc, np.nan)
                    na = (P & (dc <= np.maximum(1.0, 0.1 * (hi - lo))[None])).sum(0); npz = P.sum(0)
                    with np.errstate(all="ignore"):
                        rel = np.minimum(dc / np.maximum(1.0, (hi - lo))[None], 20.0); dm = np.nan_to_num(np.nanmean(rel[:, e], 0), nan=20.0); dx = np.nan_to_num(np.nanmax(rel[:, e], 0), nan=20.0)
                    nalt = (P & (dc > np.maximum(3.0, 0.6 * (hi - lo))[None])).sum(0)
                else:
                    na = npz = nalt = np.zeros(R); dm = dx = np.full(len(e), 20.0)
                qq = [q_[ix[(ya, int(k))]][:R].astype(np.float32) / 255.0 for ix, q_ in qs if (ya, int(k)) in ix]
                q = np.mean(qq, 0) if qq else np.zeros(R, np.float32); qsd = np.std(qq, 0) if len(qq) > 1 else np.zeros(R, np.float32)
                qr = np.zeros(R, np.float32); o = np.argsort(q[rows], kind="stable"); qr[rows[o]] = np.arange(len(rows)) / max(1, len(rows) - 1)
                q3 = np.minimum(q, np.minimum(np.r_[q[0], q[:-1]], np.r_[q[1:], q[-1]])); qsm = np.zeros(R, np.float32); qsm[rows] = smooth(q[rows], 10)
                pp = np.r_[False, pres[:-1]]; pn = np.r_[pres[1:], False]; cp = np.where(pp, np.r_[c0[0], c0[:-1]], c0); cn = np.where(pn, np.r_[c0[1:], c0[-1]], c0)
                swp = np.minimum(3.0, np.abs(cn - cp) / np.maximum(0.5, hi - lo)); wp = np.where(pp, np.r_[wd[0], wd[:-1]], 0); wn = np.where(pn, np.r_[wd[1:], wd[-1]], 0)
                wide = pres & (wd > 3.0); dd = np.diff(np.r_[0, wide.astype(np.int8), 0]); run = np.zeros(R)
                for a, b in zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)): run[a:b] = b - a
                oth = [j for j in range(len(ks)) if j != ci]
                if oth:
                    lo_o = LO[oth][:, e]; hi_o = HI[oth][:, e]; d = np.where(lo_o >= 0, 2.0 * np.maximum(0.0, np.maximum(lo_o - hi[e][None], lo[e][None] - hi_o)), 1e3); near = np.minimum(64.0, d.min(0)); n12 = (d <= 12).sum(0)
                else:
                    near = np.full(len(e), 64.0); n12 = np.zeros(len(e))
                a_ = np.maximum(1.0, np.minimum(16.0, wd / 4.0)); cx = lo + hi + 0.5
                y0 = np.minimum(2 * e, len(ink) - 1); y1 = np.minimum(2 * e + 1, len(ink) - 1)
                def seg(x0, x1):
                    x0 = np.clip(np.rint(x0).astype(int), 0, W - 1); x1 = np.clip(np.rint(x1).astype(int) + 1, 1, W); n = np.maximum(1, x1 - x0)
                    return np.maximum((cs[y0, x1] - cs[y0, x0]) / n, (cs[y1, x1] - cs[y1, x0]) / n)
                s1 = seg(cx[e] - a_[e], cx[e] + a_[e]); s2 = seg(2 * lo[e], 2 * hi[e] + 1); s3 = seg(cx[e] - 1, cx[e] + 1)
                yy = np.minimum(2 * rows, len(mn) - 1); xc = np.clip(np.rint(cx[rows]).astype(int)[:, None] + np.arange(-2, 3)[None], 0, W - 1); v = mn[yy[:, None], xc]; jb = v.argmin(1)
                col = img[yy, xc[np.arange(len(rows)), jb]].astype(np.float32); med = np.median(col, 0); cd = np.abs(col - med[None]).sum(1) / 255.0; cdr = np.zeros(R, np.float32); cdr[rows] = cd
                cds = np.zeros(R, np.float32); cds[rows] = smooth(cd, 15); plen = float(np.maximum(2.0, wd[rows]).sum())
                # style and identity along the path, over the curve's present rows
                y2 = np.minimum(2 * rows, len(ink) - 1); xi = np.clip(np.rint(cx[rows]).astype(int), 1, W - 2); onp = ink[y2, xi] | ink[y2, xi - 1] | ink[y2, xi + 1]; xk = np.where(ink[y2, xi], xi, np.where(ink[y2, xi - 1], xi - 1, xi + 1))
                th = np.where(onp, np.minimum(40, next0[y2, xk] - last0[y2, xk] - 1), 0).astype(np.float32); nar = (wd[rows] <= 6) & onp; tm = float(np.median(th[nar])) if nar.sum() >= 5 else 0.0
                tn = smooth(np.where(nar, th, 0.0), 20) / np.maximum(1e-3, smooth(nar.astype(np.float32), 20)); ds = smooth(onp.astype(np.float32), 20)
                cont = np.zeros(len(rows), np.float32)
                if oth: lo_a = LO[oth][:, rows]; hi_a = HI[oth][:, rows]; cont = (((lo_a >= 0) & (np.maximum(lo_a - hi[rows][None], lo[rows][None] - hi_a) <= 2)).any(0)).astype(np.float32)
                fr = (na[rows] / np.maximum(1, npz[rows])).astype(np.float32); ex = np.zeros((R, 12), np.float32); q40 = smooth(q[rows], 40); cq = np.r_[q[rows]]; nb = max(1, len(rows) // 40)
                mq = np.array([cq[max(0, t - 20):t + 21].min() for t in range(0, len(rows), 10)], np.float32); mq = mq[np.minimum(np.arange(len(rows)) // 10, len(mq) - 1)]
                ex[rows] = np.column_stack([smooth(fr, 10), smooth(fr, 40), q40, ds, ds - onp.mean(), tn, tn - tm, smooth(cont, 40), np.arange(len(rows)) / len(rows), smooth(cd, 40), smooth(np.minimum(wd[rows], 100), 20), mq])
                X = np.column_stack([np.log2(wd[e]), q[e], qr[e], np.full(len(e), q[rows].mean()), q3[e], na[e], npz[e], dm, dx, swp[e], np.log2(1 + wp[e]), np.log2(1 + wn[e]), np.minimum(run[e], 50), np.minimum(dend[e], 400),
                                     np.minimum(xm[e], 300), near, np.minimum(n12, 10), np.full(len(e), float(w["prob"][k])), np.full(len(e), len(rows)), np.full(len(e), wide[rows].mean()), np.full(len(e), plen / (2.0 * len(rows))),
                                     s1, s2, s3, cdr[e], cds[e], np.full(len(e), float(cd.std())), np.full(len(e), mo), qsd[e], nalt[e], qsm[e], ex[e]]).astype(np.float32)
                y = np.full(len(e), np.nan, np.float32); key = f"{ya}_{int(k)}"
                if key + "_r" in lk:
                    rr = lab[key + "_r"]; hz = lab[key + "_hz"]; v_ = np.full(R, np.nan, np.float32); v_[rr] = np.where(hz > 0, lab[key + "_hs"] / np.maximum(hz, 1), np.nan); y = v_[e]
                YA.append(np.full(len(e), ya, np.int32)); K.append(np.full(len(e), int(k), np.int32)); RW.append(e.astype(np.int32)); WD.append(wd[e].astype(np.float32)); XX.append(X); YY.append(y)
        st.close()
        if not YA: return wid, 0
        np.savez(f"{OUT}/{wid}.part.npz", ya=np.concatenate(YA), k=np.concatenate(K), row=np.concatenate(RW), w=np.concatenate(WD), X=np.concatenate(XX), y=np.concatenate(YY)); os.replace(f"{OUT}/{wid}.part.npz", f"{OUT}/{wid}.npz")
        return wid, sum(len(a) for a in YA)
    except Exception:
        import traceback
        return wid, traceback.format_exc()[-600:]


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); i, n = map(int, SH.split("/")); ids = sorted(V.KM, key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i::n]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    bad = [x for x in r if isinstance(x[1], str)]; print(f"shard {SH}: {len(r)} wells | rows {sum(x[1] for x in r if not isinstance(x[1], str))} | errors {len(bad)} | {time.time() - t0:.0f}s", flush=True)
    if bad: print(bad[0][1])
