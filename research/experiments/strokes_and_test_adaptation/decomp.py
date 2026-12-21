"""Loss decomposition of a stroke-builder variant on the 415 held-out wells (b12), per window as the metric scores it.
For every window: S, annotated curves G, predicted curves K, pairs, missed, spurious, and P / R / F of every counted pair.
1 - S = [missed + spurious + 2 * sum(1 - F)] / (G + K); the pair part is split into a precision part (F_R - F, where
F_R = 2R / (1 + R) is the F with perfect precision) and a recall part (1 - F_R).
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 decomp.py '<spec json>' <out parquet prefix>
"""
import sys, json, math, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import variants_g1 as V

M = V.L.official()
TAU = M.TAU
GT = {}
ZONE = {}


def pair_pr(p, g):
    m = TAU + 1e-6
    bx0, by0, bx1, by1 = g.bbox
    px, py = p.pts[:, 0], p.pts[:, 1]
    if not ((px >= bx0 - m) & (px <= bx1 + m) & (py >= by0 - m) & (py <= by1 + m)).any():
        return 0.0, 0.0
    dp, _ = g.tree.query(p.pts, distance_upper_bound=TAU + 1e-9)
    prec = float(np.isfinite(dp).mean())
    if prec == 0.0:
        return 0.0, 0.0
    dg, _ = p.tree.query(g.pts, distance_upper_bound=TAU + 1e-9)
    return prec, float(np.isfinite(dg).mean())


def match_detail(G, P):
    n_g, n_p = len(G), len(P)
    out = dict(n_g=n_g, n_p=n_p)
    pairs = []
    if n_p == 0:
        out.update(S=0.0, pairs=0, missed=n_g, spurious=0, sumF=0.0, lossP=0.0, lossR=0.0)
        return out, pairs
    pb = np.array([c.bbox for c in P]); gb = np.array([c.bbox for c in G])
    near = ((pb[:, None, 0] <= gb[None, :, 2] + TAU) & (pb[:, None, 2] >= gb[None, :, 0] - TAU)
            & (pb[:, None, 1] <= gb[None, :, 3] + TAU) & (pb[:, None, 3] >= gb[None, :, 1] - TAU))
    F = np.zeros((n_p, n_g)); PR = np.zeros((n_p, n_g)); RC = np.zeros((n_p, n_g))
    for i, j in zip(*np.nonzero(near)):
        pr, rc = pair_pr(P[i], G[j])
        PR[i, j] = pr; RC[i, j] = rc
        F[i, j] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
    Fm = np.where(F >= M.PAIR_F_MIN, F, 0.0)
    r, c = linear_sum_assignment(-Fm)
    ok = Fm[r, c] >= M.PAIR_F_MIN
    npair = int(ok.sum()); missed = n_g - npair; spurious = n_p - npair
    S = float(Fm[r, c][ok].sum() / (npair + 0.5 * missed + 0.5 * spurious))
    lossP = lossR = 0.0
    for i, j in zip(r[ok], c[ok]):
        pr, rc, f = PR[i, j], RC[i, j], F[i, j]
        fr = 2 * rc / (1 + rc)
        lossP += fr - f; lossR += 1 - fr
        pairs.append((int(i), int(j), pr, rc, f, len(G[j].pts), len(P[i].pts)))
    # near misses: unpaired annotated curves whose best F with any prediction is in (0, 0.5)
    paired_g = set(c[ok].tolist())
    best_un = [float(F[:, j].max()) if n_p else 0.0 for j in range(n_g) if j not in paired_g]
    out.update(S=S, pairs=npair, missed=missed, spurious=spurious, sumF=float(Fm[r, c][ok].sum()), lossP=lossP, lossR=lossR,
               miss_near=int(sum(1 for b in best_un if b >= 0.2)), miss_far=int(sum(1 for b in best_un if b < 0.2)))
    return out, pairs


def one(wid):
    _, js, nv = V.build(wid)
    pred = M._parse_curves(js, ValueError, "pred")
    gt = GT[wid]; zone = ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    rows, prs = [], []
    ch = M.WINDOW
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        P = P_all.window(zc)
        d, pairs = match_detail(G, P)
        d.update(id=wid, ya=int(ya)); rows.append(d)
        for t in pairs:
            prs.append((wid, int(ya)) + t)
    return rows, prs


if __name__ == "__main__":
    spec = json.loads(sys.argv[1]); out = sys.argv[2]
    V.SPEC = spec
    sol = V.L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt")
        ZONE[wid] = np.asarray(M._parse_zone(z), float)
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(V.KM), chunksize=1)
    W = pd.DataFrame([r for rows, _ in res for r in rows])
    Pp = pd.DataFrame([p for _, prs in res for p in prs], columns=["id", "ya", "pi", "gi", "P", "R", "F", "glen", "plen"])
    W.to_parquet(out + "_win.parquet"); Pp.to_parquet(out + "_pairs.parquet")
    den = W.n_g + W.pairs + W.spurious           # G + K
    W["L_miss"] = W.missed / den; W["L_spur"] = W.spurious / den
    W["L_P"] = 2 * W.lossP / den; W["L_R"] = 2 * W.lossR / den
    W["L_tot"] = 1 - W.S
    wl = W.groupby("id")[["S", "L_tot", "L_miss", "L_spur", "L_P", "L_R"]].mean()
    from lib import data
    mode = data.wells_table().set_index("id")["mode"].reindex(wl.index); Pm = data.TEST_MODE_P
    by = wl.groupby(mode).mean()
    rew = {c: sum(Pm[k] * by.loc[k, c] for k in by.index) / sum(Pm[k] for k in by.index) for c in wl.columns}
    print(f"[{spec.get('tag')}] wells {len(wl)} windows {len(W)} | {time.time() - t0:.0f}s")
    print("plain : " + " | ".join(f"{c} {wl[c].mean() * 100:.3f}" for c in wl.columns))
    print("rew   : " + " | ".join(f"{c} {rew[c] * 100:.3f}" for c in wl.columns))
    for k in by.index:
        print(f"  {k:5s} n {int((mode == k).sum()):3d}: " + " | ".join(f"{c} {by.loc[k, c] * 100:.2f}" for c in wl.columns))
    print(f"pairs {len(Pp)}: P mean {Pp.P.mean():.4f} (glen-weighted {np.average(Pp.P, weights=Pp.glen):.4f}) | R mean {Pp.R.mean():.4f}"
          f" (glen-weighted {np.average(Pp.R, weights=Pp.glen):.4f}) | F mean {Pp.F.mean():.4f}")
    print(f"P quantiles: " + " ".join(f"{q}:{Pp.P.quantile(q):.3f}" for q in (0.05, 0.1, 0.25, 0.5)))
    print(f"R quantiles: " + " ".join(f"{q}:{Pp.R.quantile(q):.3f}" for q in (0.05, 0.1, 0.25, 0.5)))
    print(f"missed near (best F 0.2-0.5) {W.miss_near.sum()} / far {W.miss_far.sum()} | spurious {W.spurious.sum()} | pairs {W.pairs.sum()} | G {W.n_g.sum()}")
