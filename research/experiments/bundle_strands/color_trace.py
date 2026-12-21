"""Feasibility: can the strands of an annotated bundle be followed by INK COLOUR at full resolution?
For held-out wells, windows with >= 6 annotated curves: strands are grouped into ribbons (median distance <= 24 px);
each strand's colour signature is taken under its annotation; then the strand is re-traced WITHOUT its annotated
position: per row the median x of the pixels of that colour inside the ribbon (all strands' extent +- 6 px).
Reported per strand: colour purity, distinctness from the other strands of its ribbon, and the row-wise agreement
(within 4 px) of the colour trace with the annotation."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, mt, store
NWIN = int(os.environ.get("NWIN", 6))

def sig_of(px):                      # px (n, 3) in [0, 1] -> unit colour signature of the ink, ink strength
    d = 1.0 - px; a = d.max(1); n = np.linalg.norm(d, axis=1) + 1e-6
    return d / n[:, None], a

def one(wid):
    out = []
    try:
        ann = data.Ann(wid); zone = np.asarray(ann.zone, float); st = store.open_store(wid)
        wins = [int(ya) for ya, zc in mt.windows(zone)]
        rng = np.random.default_rng(1); order = rng.permutation(len(wins)); done = 0
        for wi in order:
            ya = wins[wi]
            lohi, z, ids = ann.crop(ya, ya + 1600, 0, st.W, min_rows=4)
            K = len(lohi)
            if K < 6: continue
            img = st.crop(ya, min(st.H, ya + 1600), 0, st.W).astype(np.float32) / 255.0
            H, Wd = img.shape[:2]
            lo = lohi[:, :H, 0].astype(np.float32); hi = lohi[:, :H, 1].astype(np.float32); pres = hi >= lo; c = (lo + hi) / 2
            n = pres.sum(1)
            # ribbons: strands whose median distance over common rows is <= 24 px
            lab = np.arange(K)
            for i in range(K):
                for j in range(i + 1, K):
                    both = pres[i] & pres[j]
                    if both.sum() >= 100 and np.median(np.abs(c[i, both] - c[j, both])) <= 24:
                        a, b = lab[i], lab[j]; lab[lab == b] = a
            for g in np.unique(lab):
                mem = np.flatnonzero(lab == g)
                if len(mem) < 3: continue
                anyp = pres[mem].any(0)
                L = np.where(pres[mem], lo[mem], 1e9).min(0) - 6; R = np.where(pres[mem], hi[mem], -1e9).max(0) + 6
                rows = np.flatnonzero(anyp)
                if len(rows) < 200: continue
                x0 = int(max(0, np.floor(L[rows].min()))); x1 = int(min(Wd, np.ceil(R[rows].max()) + 1))
                sub = img[:, x0:x1]                                   # (H, w, 3)
                sg, st_ = sig_of(sub.reshape(-1, 3)); sg = sg.reshape(H, x1 - x0, 3); st_ = st_.reshape(H, x1 - x0)
                xs = np.arange(x0, x1)[None, :]
                inrib = (xs >= L[:, None]) & (xs <= R[:, None]) & anyp[:, None]
                sigs = {}
                for i in mem:
                    rr = np.flatnonzero(pres[i]); xi = np.clip(np.rint(c[i, rr]).astype(int) - x0, 1, x1 - x0 - 2)
                    # strongest ink among the 3 pixels around the annotated position
                    cand_s = np.stack([st_[rr, xi + dx] for dx in (-1, 0, 1)], 1); j = cand_s.argmax(1)
                    s = sg[rr, xi + j - 1]; a = cand_s[np.arange(len(rr)), j]
                    ok = a >= 0.3
                    if ok.sum() < 50: sigs[i] = None; continue
                    m = (s[ok] * a[ok, None]).sum(0); m = m / (np.linalg.norm(m) + 1e-6)
                    sigs[i] = (m, float((s[ok] @ m >= 0.985).mean()), float(ok.mean()), float(np.median(a[ok])))
                for i in mem:
                    if sigs[i] is None:
                        out.append(dict(id=wid, ya=ya, K=K, ribbon=len(mem), n=int(n[i]), gx=float(np.median(c[i, pres[i]])), ok=0)); continue
                    m, pur, inkshare, strength = sigs[i]
                    others = [float(sigs[j][0] @ m) for j in mem if j != i and sigs[j] is not None]
                    near = max(others) if others else 0.0
                    match = inrib & (sg @ m >= 0.985) & (st_ >= 0.25)          # pixels of this colour inside the ribbon
                    cnt = match.sum(1)
                    # median x of the matching pixels per row
                    xm = np.full(H, np.nan, np.float32)
                    rr = np.flatnonzero(cnt > 0)
                    for r in rr:
                        xm[r] = np.median(np.flatnonzero(match[r])) + x0
                    # interpolate gaps of <= 40 rows inside the strand's annotated depth span
                    span = np.flatnonzero(pres[i]); r0, r1 = span[0], span[-1]
                    idx = np.arange(H); have = np.isfinite(xm)
                    tr = xm.copy()
                    if have.sum() >= 2:
                        hv = np.flatnonzero(have); fill = np.interp(idx, hv, xm[hv])
                        prev = np.maximum.accumulate(np.where(have, idx, -10**6)); nxt = np.minimum.accumulate(np.where(have, idx, 10**6)[::-1])[::-1]
                        gapok = (nxt - prev) <= 40
                        tr = np.where(have, xm, np.where(gapok, fill, np.nan))
                    inspan = (idx >= r0) & (idx <= r1)
                    g_rows = pres[i]; t_rows = np.isfinite(tr) & inspan
                    rec = float((np.abs(tr[g_rows] - c[i, g_rows]) <= 4).mean()) if g_rows.any() else 0.0       # nan compares False
                    both = t_rows & g_rows
                    prec = float(((np.abs(tr[both] - c[i, both]) <= 4).sum() + 0.0) / max(1, t_rows.sum()))
                    f = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
                    out.append(dict(id=wid, ya=ya, K=K, ribbon=len(mem), n=int(n[i]), gx=float(np.median(c[i, pres[i]])), ok=1, purity=pur, inkshare=inkshare, strength=strength,
                                    nearest_other=near, visible=float((cnt[g_rows] > 0).mean()), rec=rec, prec=prec, F=f, sat=float(1 - m.min() / (m.max() + 1e-6))))
            done += 1
            if done >= NWIN: break
        st.close()
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:160]))
    return out

if __name__ == "__main__":
    w = data.wells_table(); ids = w[(w.part == "b12") & (w["mode"].isin(["rgb", "rgba", "pal"]))].id.tolist()
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet("/workspace/scratch/bundle/color_trace.parquet")
    if "err" in d.columns: print("errors:", int(d.err.notna().sum()), d.err.dropna().head(3).tolist())
    print(f"{d.id.nunique()} wells, {len(d)} strands | {time.time() - t0:.0f}s")
