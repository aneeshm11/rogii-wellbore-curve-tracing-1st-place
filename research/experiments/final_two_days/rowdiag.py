"""12-19 forensics: row-level reliability of every PAIRED kept candidate on b12 (per-mode configuration, j256 / gap 8 decode).
For each pair (candidate <-> annotation, as the metric pairs the stroke-free frame): base points N / good, R, F, path length,
and per present row: interval width, distance to the candidate's ends, crowding by other kept candidates, whether the row
centre lies within 4 px of the PAIRED annotation, the hit share of the production stroke on that row, zone membership.
  G1_ALT_* SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 rowdiag.py <out dir>
"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
import variants_g1 as V

L = V.L
M = L.official()
TAU = M.TAU
GT, ZONE = {}, {}
DEC = dict(L.DEC); DEC.update({"max_jump": 256.0, "max_gap": 8})
OUT = sys.argv[1]


def fmat(P, G):
    n_p, n_g = len(P), len(G)
    F = np.zeros((n_p, n_g)); PR = np.zeros((n_p, n_g)); RC = np.zeros((n_p, n_g))
    if not n_p or not n_g:
        return F, PR, RC
    pb = np.array([c.bbox for c in P]); gb = np.array([c.bbox for c in G])
    near = ((pb[:, None, 0] <= gb[None, :, 2] + TAU) & (pb[:, None, 2] >= gb[None, :, 0] - TAU)
            & (pb[:, None, 1] <= gb[None, :, 3] + TAU) & (pb[:, None, 3] >= gb[None, :, 1] - TAU))
    for i, j in zip(*np.nonzero(near)):
        dp, _ = G[j].tree.query(P[i].pts, distance_upper_bound=TAU + 1e-9)
        pr = float(np.isfinite(dp).mean())
        if pr == 0.0:
            continue
        dg, _ = P[i].tree.query(G[j].pts, distance_upper_bound=TAU + 1e-9)
        rc = float(np.isfinite(dg).mean())
        PR[i, j] = pr; RC[i, j] = rc
        F[i, j] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
    return F, PR, RC


def in_zone(x, y, zc):
    ins = np.zeros(len(x), bool)
    for x0, y0, x1, y1 in zc:
        ins |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return ins


def one(wid):
    ws = L.windows_of(wid, V.KM[wid])
    per = []
    for w in ws:
        cands = L.wc_ident(w, **DEC)
        per.append(cands)
    curves, where = L.pack_ident(per)
    pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
    gt = GT[wid]; zone = ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    by_ya = {int(w["ya"]): wi for wi, w in enumerate(ws)}
    wrows, prow, rowdata = [], [], {}
    ch = M.WINDOW
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        cand_idx = np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())) if len(pred) else []
        P, pj = [], []
        for i in cand_idx:
            c = M._prepare_sampled([P_all.curves[i]], zc)
            if c is not None:
                P.append(c); pj.append(int(i))
        F, PR, RC = fmat(P, G)
        Fm = np.where(F >= M.PAIR_F_MIN, F, 0.0)
        n_p, n_g = len(P), len(G)
        if n_p:
            r, c = linear_sum_assignment(-Fm)
            ok = Fm[r, c] >= M.PAIR_F_MIN
        else:
            r = c = np.zeros(0, int); ok = np.zeros(0, bool)
        npair = int(ok.sum())
        S = float(Fm[r, c][ok].sum() / (npair + 0.5 * (n_g - npair) + 0.5 * (n_p - npair))) if n_p else 0.0
        wrows.append(dict(id=wid, ya=int(ya), n_g=n_g, n_p=n_p, pairs=npair, S=S, sumF=float(Fm[r, c][ok].sum())))
        wi = by_ya.get(int(ya))
        if wi is None:
            continue
        w = ws[wi]; cands = per[wi]
        inv = {j: i for i, j in where[wi].items()}             # curve index -> candidate position in cands
        nc = len(cands)
        if nc:
            LO = np.stack([w["lo"][cd["k"]].astype(np.float32) for cd in cands]); HI = np.stack([w["hi"][cd["k"]].astype(np.float32) for cd in cands])
            PRES = LO >= 0
        paired_g = set(int(x) for x in c[ok])
        for a, b in zip(r[ok], c[ok]):
            key_ = f"{int(ya)}_{cands[inv[pj[a]]]['k']}" if inv.get(pj[a]) is not None else None
            ci = inv.get(pj[a])
            if ci is None:
                continue
            cd = cands[ci]; k = cd["k"]
            lo, hi, pres = LO[ci], HI[ci], PRES[ci]
            rows = np.flatnonzero(pres)
            if len(rows) == 0:
                continue
            width = (hi[rows] - lo[rows]) * 2.0
            dend = np.minimum(rows - rows[0], rows[-1] - rows)
            cx = lo[rows] + hi[rows] + 1.0 - 0.5
            cy = w["ya"] + 0.5 + 2.0 * rows + 0.4
            xmn = 2.0 * lo[rows].min() + 0.5; xmx = 2.0 * hi[rows].max() + 1.5
            xmarg = np.minimum((lo[rows] + hi[rows] + 0.5) - xmn, xmx - (lo[rows] + hi[rows] + 0.5))
            g = G[b]
            dc, _ = g.tree.query(np.column_stack([cx, cy]), distance_upper_bound=TAU + 1e-9)
            hit_c = np.isfinite(dc)
            inz = in_zone(cx, cy, zc)
            # production stroke on this row: x in [cx - a, cx + a], a = max(1, min(16, width / 4))
            a_ = np.maximum(1.0, np.minimum(16.0, width / 4.0))
            hs = np.zeros(len(rows), np.float32); hz = np.zeros(len(rows), np.float32)
            for q in (-1.0, -0.5, 0.5, 1.0):
                xs = cx + q * a_
                dq, _ = g.tree.query(np.column_stack([xs, cy]), distance_upper_bound=TAU + 1e-9)
                zq = in_zone(xs, cy, zc)
                hs += (np.isfinite(dq) & zq).astype(np.float32); hz += zq
            hs = (hs + (hit_c & inz)); hz = hz + inz
            # does the row centre lie on ANOTHER annotated curve of the window (and is that curve paired or missed)?
            ho = np.zeros(len(rows), np.int8)
            for j2, g2 in enumerate(G):
                if j2 == b:
                    continue
                if g2.bbox[1] > cy[-1] + TAU or g2.bbox[3] < cy[0] - TAU:
                    continue
                d2, _ = g2.tree.query(np.column_stack([cx, cy]), distance_upper_bound=TAU + 1e-9)
                h2 = np.isfinite(d2)
                ho = np.where(h2 & (ho == 0), 2 if j2 in paired_g else 1, ho).astype(np.int8)
            rowdata[key_ + "_ho"] = ho; rowdata[key_ + "_hz"] = hz
            # crowding by the other kept candidates of the window at the same row
            others = np.array([j for j in range(nc) if j != ci], int)
            if len(others):
                lo_o = LO[others][:, rows]; hi_o = HI[others][:, rows]; pr_o = PRES[others][:, rows]
                d = 2.0 * np.maximum(0.0, np.maximum(lo_o - hi[rows][None], lo[rows][None] - hi_o))
                nb4 = ((d <= 4) & pr_o).sum(0); nb12 = ((d <= 12) & pr_o).sum(0)
                near = (d <= 12) & pr_o
                ulo = np.minimum(lo[rows], np.where(near, lo_o, np.inf).min(0)); uhi = np.maximum(hi[rows], np.where(near, hi_o, -np.inf).max(0))
                uw = (uhi - ulo) * 2.0
            else:
                nb4 = nb12 = np.zeros(len(rows), int); uw = width.copy()
            key = f"{int(ya)}_{k}"
            rowdata[key + "_r"] = rows.astype(np.int16); rowdata[key + "_w"] = np.minimum(width, 3000).astype(np.float32)
            rowdata[key + "_d"] = np.minimum(dend, 30000).astype(np.int16); rowdata[key + "_xm"] = np.clip(xmarg, -1, 3000).astype(np.float32)
            rowdata[key + "_n4"] = np.minimum(nb4, 100).astype(np.int8); rowdata[key + "_n12"] = np.minimum(nb12, 100).astype(np.int8)
            rowdata[key + "_uw"] = np.minimum(uw, 3000).astype(np.float32)
            rowdata[key + "_hc"] = hit_c; rowdata[key + "_hs"] = hs; rowdata[key + "_z"] = inz
            if "rp" in w:
                rowdata[key + "_rp"] = w["rp"][k][rows].astype(np.uint8)
            rowdata[key + "_cx"] = cx.astype(np.float32)
            prow.append(dict(id=wid, ya=int(ya), k=int(k), s=float(cd["s"]), gi=int(b), P=float(PR[a, b]), R=float(RC[a, b]), F=float(F[a, b]),
                             N=int(len(P[a].pts)), glen=int(len(g.pts)), plen=float(L.infer.piece_len(cd["parts"])), nrows=int(len(rows)),
                             nwin=len(ws), n_g=n_g, n_p=n_p, hit_rows=float(hit_c.mean()), sweep_rows=int((width > 3.0).sum())))
    if rowdata:
        np.savez_compressed(f"{OUT}/rows/{wid}.npz", **rowdata)
    return wrows, prow


if __name__ == "__main__":
    os.makedirs(f"{OUT}/rows", exist_ok=True)
    sol = L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt")
        ZONE[wid] = np.asarray(M._parse_zone(z), float)
    t0 = time.time()
    ids = sorted(w for w in V.KM if w in GT)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=1)
    W = pd.DataFrame([r for wr, _ in res for r in wr]); Pp = pd.DataFrame([p for _, pr in res for p in pr])
    W.to_parquet(f"{OUT}/win.parquet"); Pp.to_parquet(f"{OUT}/pairs.parquet")
    wl = W.groupby("id").S.mean()
    print(f"wells {len(wl)} windows {len(W)} pairs {len(Pp)} | S plain {wl.mean():.4f} | P mean {Pp.P.mean():.4f} R mean {Pp.R.mean():.4f} | "
          f"row hit share mean {Pp.hit_rows.mean():.4f} | {time.time() - t0:.0f}s", flush=True)
