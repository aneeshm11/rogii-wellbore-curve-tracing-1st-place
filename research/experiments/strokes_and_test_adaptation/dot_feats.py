"""G1 learned re-drawing, step 1: one row per candidate sweep row ('dot' site) on the 415 held-out wells, with features
and a hit label. Sites = the rows the dot rule may use for a kept candidate (fused score >= 0.35, production decode):
interval width > 3 px, >= 16 rows from the candidate's first/last row, centre >= 16 px inside its own x-range.
Label: the stroke centre and both stroke ends (cx -+ a, a = aw rule, a_max 8) lie within 4 px of an annotated curve
point inside the zone (annotation resampled every 0.5 px).  Out: g1/dots_b12.parquet
  LOG=... bash cpu.sh 8 dot_feats.py"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/scratch/diag/L1_metric")
import l1lib as L
from lib import data

TEST = len(sys.argv) > 1 and sys.argv[1] == "test"     # test wells: features only (no labels), scores with the fill rule
if TEST:
    L.PRED = "/workspace/scratch/diag/shared/best_test"
    KM = L.load_scores("/workspace/scratch/diag/shared/best_test/fused_fill.parquet", "f")
    SOL = None
    W = pd.concat([data.wells_table(), data.test_table()]).drop_duplicates("id").set_index("id")
else:
    KM = L.load_scores()
    SOL = L.sol_b12().set_index("id")
    W = data.wells_table().set_index("id")
TR = W[W.part != "b12"]; FAM = TR.groupby(["W", "mode"]).size()
MODES = ["bw", "gray", "pal", "rgb", "rgba"]


def gt_points(wid):
    zone = np.asarray(L.official()._parse_zone(SOL.loc[wid, "zone"]), float)
    pts = []
    for c in L.gt_curves(SOL.loc[wid, "curves"]):
        for p in c:
            p = np.asarray(p, float)
            if len(p) < 2:
                continue
            seg = np.diff(p, axis=0); n = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / 0.5).astype(int))
            for (x0, y0), (dx, dy), m in zip(p[:-1], seg, n):
                t = np.arange(m) / m
                pts.append(np.column_stack([x0 + t * dx, y0 + t * dy]))
            pts.append(p[-1:])
    if not pts:
        return None
    P = np.concatenate(pts)
    inz = np.zeros(len(P), bool)
    for x0, y0, x1, y1 in zone:
        inz |= (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
    P = P[inz]
    return cKDTree(P) if len(P) else None


def job(wid):
    tree = None if TEST else gt_points(wid)
    mode = W.loc[wid, "mode"]; fam = int(FAM.get((W.loc[wid, "W"], mode), 0))
    rows_out = []
    for w in L.windows_of(wid, KM[wid]):
        kept = [c["k"] for c in L.wc_ident(w, max_jump=256.0, max_gap=8)]
        if not kept:
            continue
        LO = w["lo"].astype(np.float32); HI = w["hi"].astype(np.float32)
        R = LO.shape[1]
        for k in kept:
            lo, hi = LO[k], HI[k]; ok = lo >= 0
            rows = np.flatnonzero(ok)
            if len(rows) < 10:
                continue
            r0, r1 = rows[0], rows[-1]
            width = (hi[rows] - lo[rows]) * 2.0
            dend = np.minimum(rows - r0, r1 - rows)
            cxr = lo[rows] + hi[rows] + 0.5
            xmn = 2.0 * lo[rows].min() + 0.5; xmx = 2.0 * hi[rows].max() + 1.5
            xm = np.minimum(cxr - xmn, xmx - cxr)
            sw = width > 3.0
            sel = sw & (dend >= 16) & (xm >= 16)
            if not sel.any():
                continue
            # consecutive sweep run length and centre slope around each row
            run = np.zeros(len(rows), np.int32); i = 0
            while i < len(rows):
                if sw[i]:
                    j = i
                    while j + 1 < len(rows) and sw[j + 1] and rows[j + 1] == rows[j] + 1:
                        j += 1
                    run[i:j + 1] = j - i + 1; i = j + 1
                else:
                    i += 1
            cen = lo[rows] + hi[rows]
            dprev = np.abs(np.diff(cen, prepend=cen[0])); dnext = np.abs(np.diff(cen, append=cen[-1]))
            # isolation: horizontal gap to the nearest other kept candidate's interval in the same row
            oth = [kk for kk in kept if kk != k]
            if oth:
                lo_o = LO[oth][:, rows]; hi_o = HI[oth][:, rows]; pres = lo_o >= 0
                gap = np.maximum(0.0, np.maximum(lo_o - hi[rows][None], lo[rows][None] - hi_o)) * 2.0
                iso = np.where(pres, gap, 999.0).min(0)
            else:
                iso = np.full(len(rows), 999.0)
            ep = w["ens_p"][k].astype(np.float32)
            s_idx = np.flatnonzero(sel)
            cx = (lo[rows] + hi[rows] + 1.0 - 0.5)[s_idx]
            cy = w["ya"] + 0.5 + 2.0 * rows[s_idx] + 0.4
            a = np.maximum(1.0, np.minimum(8.0, width[s_idx] / 4.0))
            if tree is not None:
                d0 = tree.query(np.column_stack([cx, cy]), distance_upper_bound=50)[0]
                d1 = tree.query(np.column_stack([cx - a, cy]), distance_upper_bound=50)[0]
                d2 = tree.query(np.column_stack([cx + a, cy]), distance_upper_bound=50)[0]
                dmax = np.maximum(np.maximum(d0, d1), d2)
            else:
                d0 = dmax = np.full(len(s_idx), np.inf)
            df = pd.DataFrame(dict(
                id=wid, ya=int(w["ya"]), k=int(k), row=rows[s_idx].astype(np.int32),
                wd=width[s_idx], a=a, dend=dend[s_idx].astype(np.float32), dend_rel=(dend[s_idx] / max(1, len(rows))).astype(np.float32),
                xm=xm[s_idx].astype(np.float32), rowpos=(rows[s_idx] / R).astype(np.float32), run=run[s_idx], dprev=dprev[s_idx], dnext=dnext[s_idx],
                iso=np.minimum(iso[s_idx], 999.0).astype(np.float32), n_sel=int(sel.sum()), n_rows=len(rows), xrange=float(xmx - xmn),
                f=float(w["prob"][k]), ep_mean=float(ep.mean()), ep_min=float(ep.min()), ep_max=float(ep.max()), ep_n=int((ep >= 0.35).sum()),
                qual=float(w["qual"][k]), msc=float(w["msc"][k]), zfrac=float(w["zfrac"][k]), n_kept=len(kept),
                fam=np.log1p(fam), d0=np.minimum(d0, 50.0).astype(np.float32), dmax=np.minimum(dmax, 50.0).astype(np.float32)))
            for m in MODES:
                df["m_" + m] = int(mode == m)
            rows_out.append(df)
    return pd.concat(rows_out) if rows_out else None


if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(KM)
    with get_context("fork").Pool(8) as pool:
        parts = [p for p in pool.imap_unordered(job, ids, chunksize=2) if p is not None]
    d = pd.concat(parts, ignore_index=True)
    d["hit"] = (d.dmax <= 4.0).astype(np.int8)
    d.to_parquet("/workspace/scratch/g1/dots_test.parquet" if TEST else "/workspace/scratch/g1/dots_b12.parquet")
    print(f"sites {len(d)} | wells {d.id.nunique()} | hit rate {d.hit.mean():.4f} | centre-hit {float((d.d0 <= 4).mean()):.4f} | "
          + " ".join(f"{m}:{d[d['m_' + m] == 1].hit.mean():.3f}" for m in MODES if (d['m_' + m] == 1).any()) + f" | {time.time() - t0:.0f}s", flush=True)
