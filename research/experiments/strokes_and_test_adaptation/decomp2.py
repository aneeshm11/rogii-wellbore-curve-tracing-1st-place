"""Taxonomy of missed and spurious curves on the 415 held-out wells (b12), per window as the metric scores it.
spurious p:  dup   = lies on a PAIRED annotation (P >= 0.5 against it)      -> a duplicate / fragment of a matched curve
             frag  = lies on an UNPAIRED annotation (P >= 0.5) but F < 0.5  -> a fragment of a missed curve
             off   = lies on no annotation (best P < 0.5)                    -> false positive / unannotated curve / wrong path
missed g:    frag  = unpaired predictions lying on it (P >= 0.5) cover >= 0.1 of it    (fragments that could be merged)
             conf  = the prediction with the best F on it (F >= 0.2) is paired to another annotation
             near  = some prediction reaches F 0.2-0.5 (not paired elsewhere, not fragments)
             none  = no prediction reaches F 0.2 and no fragment                        (coverage miss)
Merge oracles (per window): fragments of one missed g merged into one curve (F of the union), and dup fragments
merged into the curve they duplicate (spurious removed, recall of the union).
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 decomp2.py '<spec json>' <out prefix>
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


def hits(a_pts, tree_b):
    d, _ = tree_b.query(a_pts, distance_upper_bound=TAU + 1e-9)
    return np.isfinite(d)


def window_tax(G, P):
    n_g, n_p = len(G), len(P)
    res = dict(n_g=n_g, n_p=n_p)
    if n_p == 0:
        res.update(S=0.0, pairs=0, missed=n_g, spurious=0, m_none=n_g, m_frag=0, m_conf=0, m_near=0, s_dup=0, s_frag=0, s_off=0,
                   S_mergefrag=0.0, S_mergedup=0.0)
        return res
    pb = np.array([c.bbox for c in P]); gb = np.array([c.bbox for c in G])
    near = ((pb[:, None, 0] <= gb[None, :, 2] + TAU) & (pb[:, None, 2] >= gb[None, :, 0] - TAU)
            & (pb[:, None, 1] <= gb[None, :, 3] + TAU) & (pb[:, None, 3] >= gb[None, :, 1] - TAU))
    PR = np.zeros((n_p, n_g)); RC = np.zeros((n_p, n_g)); GH = {}          # GH[(i, j)]: boolean hits over g_j's points
    for i, j in zip(*np.nonzero(near)):
        hp = hits(P[i].pts, G[j].tree)
        if not hp.any():
            continue
        hg = hits(G[j].pts, P[i].tree)
        PR[i, j] = hp.mean(); RC[i, j] = hg.mean(); GH[(i, j)] = hg
    tot = PR + RC
    F = np.where(tot > 0, 2 * PR * RC / np.where(tot > 0, tot, 1.0), 0.0)
    Fm = np.where(F >= M.PAIR_F_MIN, F, 0.0)
    r, c = linear_sum_assignment(-Fm)
    ok = Fm[r, c] >= M.PAIR_F_MIN
    pair_g = {int(j): int(i) for i, j in zip(r[ok], c[ok])}; pair_p = {i: j for j, i in pair_g.items()}
    npair = len(pair_g); missed = n_g - npair; spurious = n_p - npair
    sumF = float(Fm[r, c][ok].sum())
    S = sumF / (npair + 0.5 * missed + 0.5 * spurious)
    # spurious taxonomy
    s_dup = s_frag = s_off = 0
    dup_of = {}                                   # paired g -> list of spurious p lying on it
    frag_of = {}                                  # unpaired g -> list of spurious p lying on it
    for i in range(n_p):
        if i in pair_p:
            continue
        j = int(np.argmax(PR[i])) if n_g else -1
        if j >= 0 and PR[i, j] >= 0.5:
            if j in pair_g:
                s_dup += 1; dup_of.setdefault(j, []).append(i)
            else:
                s_frag += 1; frag_of.setdefault(j, []).append(i)
        else:
            s_off += 1
    # missed taxonomy
    m_none = m_frag = m_conf = m_near = 0
    for j in range(n_g):
        if j in pair_g:
            continue
        fr = frag_of.get(j, [])
        cov = np.zeros(len(G[j].pts), bool)
        for i in fr:
            if (i, j) in GH:
                cov |= GH[(i, j)]
        if fr and cov.mean() >= 0.1:
            m_frag += 1; continue
        ib = int(np.argmax(F[:, j]))
        if F[ib, j] >= 0.2 and ib in pair_p:
            m_conf += 1
        elif F[ib, j] >= 0.2:
            m_near += 1
        else:
            m_none += 1
    # oracle 1: fragments of each missed g merged into one curve
    Fx = Fm.copy(); extra_pairs = 0; extra_F = 0.0; removed_p = 0
    for j, fr in frag_of.items():
        if not fr:
            continue
        cov = np.zeros(len(G[j].pts), bool); np_tot = 0; np_hit = 0
        for i in fr:
            if (i, j) in GH:
                cov |= GH[(i, j)]
            np_tot += len(P[i].pts); np_hit += PR[i, j] * len(P[i].pts)
        pr = np_hit / max(np_tot, 1); rc = cov.mean(); f = 0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        if f >= 0.5:
            extra_pairs += 1; extra_F += f; removed_p += len(fr) - 1
    p2 = npair + extra_pairs; m2 = missed - extra_pairs; s2 = spurious - extra_pairs - removed_p
    S_mf = (sumF + extra_F) / (p2 + 0.5 * m2 + 0.5 * s2)
    # oracle 2: duplicate fragments merged into the curve they duplicate (recall of the union, precision of the union)
    dF = 0.0; dremoved = 0
    for j, dl in dup_of.items():
        i0 = pair_g[j]
        cov = GH.get((i0, j), np.zeros(len(G[j].pts), bool)).copy(); np_tot = len(P[i0].pts); np_hit = PR[i0, j] * len(P[i0].pts)
        for i in dl:
            if (i, j) in GH:
                cov |= GH[(i, j)]
            np_tot += len(P[i].pts); np_hit += PR[i, j] * len(P[i].pts)
        pr = np_hit / np_tot; rc = cov.mean(); f = 0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        dF += f - F[i0, j]; dremoved += len(dl)
    S_md = (sumF + dF) / (npair + 0.5 * missed + 0.5 * (spurious - dremoved))
    res.update(S=S, pairs=npair, missed=missed, spurious=spurious, m_none=m_none, m_frag=m_frag, m_conf=m_conf, m_near=m_near,
               s_dup=s_dup, s_frag=s_frag, s_off=s_off, S_mergefrag=S_mf, S_mergedup=S_md)
    return res


def one(wid):
    _, js, nv = V.build(wid)
    pred = M._parse_curves(js, ValueError, "pred")
    gt = GT[wid]; zone = ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    rows = []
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
        d = window_tax(G, P); d.update(id=wid, ya=int(ya)); rows.append(d)
    return rows


if __name__ == "__main__":
    spec = json.loads(sys.argv[1]); out = sys.argv[2]
    V.SPEC = spec
    import os
    sol = pd.read_parquet(os.environ["G1_SOL"]) if os.environ.get("G1_SOL") else V.L.sol_b12()      # other well sets (yardstick)
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt")
        ZONE[wid] = np.asarray(M._parse_zone(z), float)
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(V.KM), chunksize=1)
    W = pd.DataFrame([r for rows in res for r in rows])
    W.to_parquet(out + "_tax.parquet")
    den = W.n_g + W.n_p
    cols = []
    for c in ("m_none", "m_frag", "m_conf", "m_near", "s_dup", "s_frag", "s_off"):
        W["L_" + c] = W[c] / den; cols.append("L_" + c)
    W["d_mergefrag"] = W.S_mergefrag - W.S; W["d_mergedup"] = W.S_mergedup - W.S; cols += ["d_mergefrag", "d_mergedup"]
    wl = W.groupby("id")[["S"] + cols].mean()
    from lib import data
    mode = data.wells_table().set_index("id")["mode"].reindex(wl.index); Pm = data.TEST_MODE_P
    if os.environ.get("G1_SOL"):                                   # yardstick: split by scanned / rendered families too
        F_ = pd.read_parquet("/workspace/scratch/plan/hf925_families.parquet"); SC = {(int(a), b): bool(c) for a, b, c in zip(F_.W, F_["mode"], F_.scan)}
        wt_ = data.wells_table().set_index("id"); scan = pd.Series([SC.get((int(wt_.loc[i, "W"]), wt_.loc[i, "mode"]), False) for i in wl.index], index=wl.index)
        for k_, g_ in wl.groupby([mode, scan]):
            print(f"  {k_[0]:5s} scanned={k_[1]!s:5s} n {len(g_):3d}: " + " | ".join(f"{c} {g_[c].mean() * 100:.2f}" for c in wl.columns))
    by = wl.groupby(mode).mean()
    rew = {c: sum(Pm[k] * by.loc[k, c] for k in by.index) / sum(Pm[k] for k in by.index) for c in wl.columns}
    print(f"[{spec.get('tag')}] wells {len(wl)} windows {len(W)} | {time.time() - t0:.0f}s")
    print("counts: " + " | ".join(f"{c} {int(W[c].sum())}" for c in ("pairs", "missed", "spurious", "m_none", "m_frag", "m_conf", "m_near", "s_dup", "s_frag", "s_off")))
    print("plain pt: " + " | ".join(f"{c} {wl[c].mean() * 100:.3f}" for c in wl.columns))
    print("rew   pt: " + " | ".join(f"{c} {rew[c] * 100:.3f}" for c in wl.columns))
    for k in by.index:
        print(f"  {k:5s} n {int((mode == k).sum()):3d}: " + " | ".join(f"{c} {by.loc[k, c] * 100:.2f}" for c in wl.columns))
