"""Diagnostic: annotated curves missed by the kept set - were they proposed at all?
Per window: kept curves (score >= 0.35, production matching) -> missed annotations; for each missed annotation the best F
reached by ANY single candidate of the dump (score >= floor) and that candidate's score.
  classes: dropped (some candidate reaches F >= 0.5; the keep/drop decision lost it), near (best F 0.2-0.5), none (< 0.2)
Loss share of each class = 1 / (G + K) per missed curve (window), averaged as the metric (window -> well -> all, rew).
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 [G1_* env for other well sets] LOG=... bash cpu.sh 8 miss_cov.py <out prefix>"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
import variants_g1 as V

M = V.L.official(); TAU = M.TAU
GT = {}; ZONE = {}
DEC = dict(V.L.DEC); DEC.update({"max_jump": 512.0, "max_gap": 8})


def fmat(P, G):
    F = np.zeros((len(P), len(G)))
    if not P or not G:
        return F
    pb = np.array([c.bbox for c in P]); gb = np.array([c.bbox for c in G])
    near = ((pb[:, None, 0] <= gb[None, :, 2] + TAU) & (pb[:, None, 2] >= gb[None, :, 0] - TAU)
            & (pb[:, None, 1] <= gb[None, :, 3] + TAU) & (pb[:, None, 3] >= gb[None, :, 1] - TAU))
    for i, j in zip(*np.nonzero(near)):
        F[i, j] = M._pair_f(P[i], G[j])
    return F


def one(wid):
    ws = V.L.windows_of(wid, V.KM[wid])
    kept_curves, _ = V.L.pack_ident([V.L.wc_ident(w, **DEC) for w in ws])
    allc = []                                   # every candidate as its own curve, with its score
    for w in ws:
        for c in V.L.wc_ident(w, tau=0.0, **DEC):
            allc.append((c["parts"], c["s"]))
    G_all = M._Parts(GT[wid]); K_all = M._Parts(kept_curves) if kept_curves else None
    A_all = M._Parts([p for p, _ in allc]) if allc else None
    A_s = np.array([s for _, s in allc]) if allc else np.zeros(0)
    zone = ZONE[wid]; out = []; nsc = 0
    ch = M.WINDOW
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        nsc += 1
        P = K_all.window(zc) if K_all is not None else []
        F = fmat(P, G)
        paired = set()
        if len(P):
            r, c = linear_sum_assignment(-np.where(F >= 0.5, F, 0.0)); ok = F[r, c] >= 0.5; paired = set(c[ok].tolist())
        miss = [j for j in range(len(G)) if j not in paired]
        if not miss:
            continue
        # candidates of this window region (any score), each prepared on its own
        cand = []; cs = []
        if A_all is not None:
            yb0, yb1 = zc[:, 1].min(), zc[:, 3].max()
            for i, sp in enumerate(A_all.curves):
                if A_all.ymax[i] < yb0 or A_all.ymin[i] > yb1:
                    continue
                cc = M._prepare_sampled([sp], zc)
                if cc is not None:
                    cand.append(cc); cs.append(A_s[i])
        FA = fmat(cand, [G[j] for j in miss])
        den = len(G) + len(P)
        for jj, j in enumerate(miss):
            if len(cand):
                ib = int(np.argmax(FA[:, jj])); bf = float(FA[ib, jj]); bs = float(cs[ib])
            else:
                bf, bs = 0.0, np.nan
            out.append((wid, int(ya), bf, bs, 1.0 / den))
    return out, (wid, nsc)


if __name__ == "__main__":
    pre = sys.argv[1]
    sol = pd.read_parquet(os.environ["G1_SOL"]) if os.environ.get("G1_SOL") else V.L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    ids = [w for w in sorted(V.KM) if w in GT]
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=1)
    D = pd.DataFrame([r for rr, _ in res for r in rr], columns=["id", "ya", "bestF", "score", "loss"])
    nwin = dict(n for _, n in res)
    D.to_parquet(pre + "_misscov.parquet")
    from lib import data
    wt = data.wells_table().set_index("id")
    D["pt"] = D.loss / D.id.map(nwin) / len(ids) * 100
    D["cls"] = np.where(D.bestF >= 0.5, "dropped", np.where(D.bestF >= 0.2, "near", "none"))
    D["sb"] = pd.cut(D.score, [-0.01, 0.05, 0.1, 0.2, 0.35, 1.01])
    print(f"wells {len(ids)} | missed curve-windows {len(D)} | {time.time() - t0:.0f}s")
    print(D.groupby("cls").agg(n=("pt", "size"), pt=("pt", "sum")).round(3).to_string())
    print("dropped by score of the best candidate:"); print(D[D.cls == "dropped"].groupby("sb", observed=True).agg(n=("pt", "size"), pt=("pt", "sum")).round(3).to_string())
    D["mode"] = wt["mode"].reindex(D.id).values
    print((D.groupby(["mode", "cls"]).pt.sum().unstack().fillna(0) * 1).round(3).to_string())
