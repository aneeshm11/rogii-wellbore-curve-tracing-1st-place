"""Family prior from the ANNOTATIONS of the training wells (no model involved): per (width, mode) family, along x:
  ctr  = mean number of annotated curves per well centred there (smoothed), cov = share of wells with an annotated curve
  passing there, zone = share of wells whose zone covers x; plus the typical sideways spread of the curves annotated there.
Step 1 (this file as script): per-well statistics of every annotated curve -> gtstats.parquet
Step 2 (functions): maps per family from a set of wells; features for a candidate table."""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
OUT = "/workspace/scratch/pkg/gtstats.parquet"; BIN = 4

def well_stats(wid):
    from lib import imio
    try: curves, zone = imio.load_ann(wid)
    except Exception: return []
    z = np.asarray(zone, float).reshape(-1, 4); zy0, zy1 = (z[:, 1].min(), z[:, 3].max()) if len(z) else (0.0, 1.0)
    rows = []
    for ci, parts in enumerate(curves):
        pp = [np.asarray(p, float) for p in parts if len(p) >= 2]
        if not pp: continue
        xs, ws = [], []; y0 = min(p[0, 1] for p in pp); y1 = max(p[-1, 1] for p in pp)
        for p in pp:                                         # length-weighted x statistics along the path
            seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])) + 1e-6; xs.append((p[:-1, 0] + p[1:, 0]) / 2); ws.append(seg)
        xs = np.concatenate(xs); ws = np.concatenate(ws); o = np.argsort(xs); cw = np.cumsum(ws[o]) / ws.sum()
        q = lambda f: float(xs[o][min(len(xs) - 1, np.searchsorted(cw, f))])
        xm = float((xs * ws).sum() / ws.sum()); xsd = float(np.sqrt(((xs - xm) ** 2 * ws).sum() / ws.sum()))
        rows.append(dict(id=wid, ci=ci, x_mean=xm, x_std=xsd, x05=q(0.05), x50=q(0.5), x95=q(0.95), y0=y0, y1=y1, span=(y1 - y0) / max(1.0, zy1 - zy0), plen=float(ws.sum())))
    rows.append(dict(id=wid, ci=-1, x_mean=np.nan, x_std=np.nan, x05=np.nan, x50=np.nan, x95=np.nan, y0=zy0, y1=zy1, span=1.0, plen=0.0,
                     zx=";".join(f"{a:.0f},{b:.0f}" for a, b in sorted(set((float(r[0]), float(r[2])) for r in z)))))
    return rows

def build_maps(st, wells, ids):
    """st: gtstats table; wells: table indexed by id with W, mode; ids: wells that may be used. -> {(W, mode): dict of arrays, n}"""
    st = st[st.id.isin(set(ids))]; out = {}
    fam = wells.loc[st.id.unique(), ["W", "mode"]]
    for (Wd, mo), g in fam.groupby(["W", "mode"]):
        nb = int(Wd) // BIN + 2; n = len(g); s = st[st.id.isin(g.index)]
        ctr = np.zeros(nb); cov = np.zeros(nb); zone = np.zeros(nb); sdsum = np.zeros(nb); sdn = np.zeros(nb)
        c = s[s.ci >= 0]
        for wid, cc in c.groupby("id"):
            cv = np.zeros(nb, bool)
            for r in cc.itertuples():
                b = int(np.clip(r.x_mean / BIN, 0, nb - 1)); ctr[b] += 1.0; sdsum[b] += r.x_std; sdn[b] += 1
                cv[int(np.clip(r.x05 / BIN, 0, nb - 1)): int(np.clip(r.x95 / BIN, 0, nb - 1)) + 1] = True
            cov += cv
        for r in s[s.ci < 0].itertuples():
            zv = np.zeros(nb, bool)
            for ab in str(r.zx).split(";"):
                if "," in ab:
                    a, b_ = ab.split(","); zv[int(np.clip(float(a) / BIN, 0, nb - 1)): int(np.clip(float(b_) / BIN, 0, nb - 1)) + 1] = True
            zone += zv
        k = np.exp(-0.5 * (np.arange(-12, 13) * BIN / 12.0) ** 2); k /= k.sum()                # sigma 12 px
        sm = lambda a: np.convolve(a, k, mode="same")
        out[(int(Wd), mo)] = dict(n=n, ctr=sm(ctr) / n * (25 * BIN / (12.0 * np.sqrt(2 * np.pi)) / BIN), ctr_raw=np.convolve(ctr, np.ones(13), mode="same") / n, cov=cov / n, zone=zone / n,
                                  sd=np.where(sm(sdn) > 1e-6, sm(sdsum) / np.maximum(sm(sdn), 1e-6), np.nan))
    return out

FP = ["fp_n", "fp_ctr", "fp_ctr_tot", "fp_cov", "fp_zone", "fp_sdr", "fp_cov_max", "fp_rank"]

def add_features(d, maps, wells):
    """d: candidate table (id, x_mean, x_min, x_max (fractions of W), x_std (px), Wimg, ya, k). Adds FP columns."""
    d = d.copy(); n = len(d); vals = {f: np.full(n, np.nan) for f in FP}
    Wd = wells.loc[d.id, "W"].values.astype(int); mo = wells.loc[d.id, "mode"].values
    xm = d.x_mean.values * Wd; xa = d.x_min.values * Wd; xb = d.x_max.values * Wd; sd = d.x_std.values
    for key in set(zip(Wd, mo)):
        m = maps.get((int(key[0]), key[1])); ix = np.flatnonzero((Wd == key[0]) & (mo == key[1]))
        if m is None:
            vals["fp_n"][ix] = 0.0; continue
        nb = len(m["ctr"]); b = np.clip((xm[ix] / BIN).astype(int), 0, nb - 1); a0 = np.clip((xa[ix] / BIN).astype(int), 0, nb - 1); a1 = np.clip((xb[ix] / BIN).astype(int), 0, nb - 1)
        cs_cov = np.r_[0, np.cumsum(m["cov"])]; cs_zone = np.r_[0, np.cumsum(m["zone"])]; cs_ctr = np.r_[0, np.cumsum(m["ctr_raw"]) / 13.0]
        w_ = np.maximum(a1 - a0 + 1, 1)
        vals["fp_n"][ix] = m["n"]; vals["fp_ctr"][ix] = m["ctr_raw"][b]
        vals["fp_ctr_tot"][ix] = (cs_ctr[a1 + 1] - cs_ctr[a0]); vals["fp_cov"][ix] = (cs_cov[a1 + 1] - cs_cov[a0]) / w_; vals["fp_zone"][ix] = (cs_zone[a1 + 1] - cs_zone[a0]) / w_
        vals["fp_sdr"][ix] = sd[ix] / np.maximum(m["sd"][b], 1.0); vals["fp_cov_max"][ix] = m["cov"][b]
    for f in FP: d[f] = vals[f]
    d["fp_rank"] = d.groupby(["id", "ya"]).fp_ctr.rank(ascending=False, method="first") - 1
    return d

if __name__ == "__main__":
    from multiprocessing import get_context
    from lib import data
    t0 = time.time(); W = data.wells_table()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(well_stats, list(W.id), chunksize=16)
    st = pd.DataFrame([r for rr in res for r in rr]); st.to_parquet(OUT)
    print(f"{st.id.nunique()} wells, {int((st.ci >= 0).sum())} annotated curves | {time.time() - t0:.0f}s")
