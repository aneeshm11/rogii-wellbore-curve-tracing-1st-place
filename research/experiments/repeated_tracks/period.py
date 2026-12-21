"""12-19: horizontal self-repetition of scans ('the same track printed side by side'), fast version.
Per scan: 3 bands of 1,024 rows (25 / 50 / 75 % of the height), dark-ink map (min channel < 128) without columns / rows that are
ink in > 60 % (frames, grid), row-wise autocorrelation along x by FFT (one factor dilated by 1 px). rep(P) = share of ink pixels
that have ink P px to the right. Reports the best P in [120, W - 120] and its share."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from multiprocessing import get_context
from lib import store, data


def one(a):
    wid, H, W = a
    try:
        st = store.open_store(wid)
        bands = []
        for fr in (0.25, 0.5, 0.75):
            y0 = int(max(0, min(H - 1024, fr * H - 512))); img = st.rows(y0, min(H, y0 + 1024))
            bands.append(img.min(2) < 128)
        st.close()
    except Exception as e:
        return dict(id=wid, W=W, H=H, best_p=0, rep=0.0, n_ink=0, err=repr(e)[:80])
    ink = np.concatenate(bands, 0)
    ink = ink & (ink.mean(0) < 0.6)[None, :]
    ink = ink & (ink.mean(1) < 0.6)[:, None]
    n = int(ink.sum())
    if n < 500 or W < 400:
        return dict(id=wid, W=W, H=H, best_p=0, rep=0.0, n_ink=n)
    a_ = ink.astype(np.float32); b_ = (ink | np.roll(ink, 1, 1) | np.roll(ink, -1, 1)).astype(np.float32)
    L = 1 << int(np.ceil(np.log2(2 * W)))
    fa = np.fft.rfft(a_, L, axis=1); fb = np.fft.rfft(b_, L, axis=1)
    ac = np.fft.irfft(np.conj(fa) * fb, L, axis=1).sum(0)[:W]          # ac[P] = sum_x a(x) b(x + P)
    lo, hi = 120, W - 120
    if hi <= lo:
        return dict(id=wid, W=W, H=H, best_p=0, rep=0.0, n_ink=n)
    # ink that still has a partner column inside the image at shift P
    cs = np.concatenate([[0.0], np.cumsum(a_.sum(0))])
    P = np.arange(lo, hi); denom = np.maximum(cs[W - P], 1.0)             # ink of a in columns [0, W - P)
    rep = ac[lo:hi] / denom
    i = int(np.argmax(rep)); br = float(rep[i])
    cand = np.flatnonzero(rep >= 0.93 * br)                          # fundamental period: the smallest shift that repeats (almost) as well
    i0 = int(cand[0]); j = i0
    while j + 1 < len(rep) and rep[j + 1] >= rep[j]:                 # climb to the local maximum
        j += 1
    bp = int(P[j]); bf = float(rep[j])
    far = np.ones(len(P), bool)
    for m in range(1, 13):                                           # every multiple of the period belongs to the same repetition
        far &= np.abs(P - m * bp) > 40
    other = float(rep[far].max()) if far.any() else 0.0
    # frame lines: columns that are dark in most rows of the bands (before the grid columns were removed)
    full = np.concatenate(bands, 0); colfrac = full.mean(0)
    lines = np.flatnonzero(colfrac > 0.5)
    groups = []
    for x in lines:
        if groups and x - groups[-1][-1] <= 3:
            groups[-1].append(int(x))
        else:
            groups.append([int(x)])
    lx = [int(round(np.mean(g))) for g in groups]
    # left edge of the first copy: the leftmost frame line that has partners at +P (and +2P ... while inside the image)
    x_off = -1; ncop = 0
    for x in lx:
        k = 1
        while any(abs(y - (x + k * bp)) <= 4 for y in lx):
            k += 1
        if k >= 2:
            x_off = x; ncop = k - 1 if x + (k - 1) * bp <= W - 20 else k - 2
            ncop = max(ncop, 1); break
    ncop_geo = int((W - max(x_off, 0)) // bp) if bp else 0
    return dict(id=wid, W=W, H=H, best_p=bp, rep=bf, rep_max=br, other=other, med=float(np.median(rep)), n_ink=n, x_off=int(x_off), n_lines=len(lx), ncop=int(ncop), ncop_geo=ncop_geo,
                lines=",".join(str(v) for v in lx[:40]))


if __name__ == "__main__":
    which = sys.argv[1]
    t = data.test_table() if which == "test" else data.wells_table()
    if which not in ("test", "train"):
        t = t[t.part == which]
    jobs = [(r.id, int(r.H), int(r.W)) for r in t.itertuples()]
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, jobs, chunksize=8)
    T = pd.DataFrame(res).merge(t[["id", "mode"] + (["part"] if "part" in t.columns else [])], on="id", how="left")
    T.to_parquet(f"/workspace/scratch/dup/period_{which}.parquet")
    pd.set_option("display.width", 220)
    print(which, "scans", len(T), "| errors", int(T["err"].notna().sum()) if "err" in T else 0)
    print("repetition share of the best shift: quantiles", T.rep.quantile([0.5, 0.9, 0.95, 0.98, 0.99]).round(3).to_dict())
    print("scans with share >= 0.8:", int((T.rep >= 0.8).sum()), "| >= 0.6:", int((T.rep >= 0.6).sum()), "| >= 0.5:", int((T.rep >= 0.5).sum()), "| >= 0.4:", int((T.rep >= 0.4).sum()))
    print(T.sort_values("rep", ascending=False).head(36)[[c for c in ("id", "part", "mode", "W", "H", "best_p", "rep", "other", "x_off", "ncop", "ncop_geo", "n_lines") if c in T.columns]].round(3).to_string(index=False))
