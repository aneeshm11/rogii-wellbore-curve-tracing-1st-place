"""12-19 forensics: oracle ladder on the per-mode frame (b12): what would perfect duplication / de-duplication / near-pair repair give?
For every window: full F / P / R matrices between kept predictions and annotations (stroke-free j256 frame), the metric's
assignment, then label-using oracles:
  dup    : every missed annotation that some prediction covers with F >= 0.5 gets a COPY of that prediction (new pair)
  dedup  : every unpaired prediction that lies on an already paired annotation (P >= 0.5) is removed
  near   : every missed annotation whose best prediction (unpaired) has F in [0.2, 0.5) is counted as paired at F = 0.75
Also records, for each dup case, features of the prediction to copy (for a later classifier).
  G1_ALT_* SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 oracles.py <out prefix>"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/scratch/fx")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
import variants_g1 as V
L = V.L; M = L.official(); TAU = M.TAU
GT, ZONE = {}, {}
NEAR = []
DEC = dict(L.DEC); DEC.update({"max_jump": 256.0, "max_gap": 8})


def mats(P, G):
    n_p, n_g = len(P), len(G)
    F = np.zeros((n_p, n_g)); PR = np.zeros((n_p, n_g)); RC = np.zeros((n_p, n_g))
    if not n_p:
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
        PR[i, j] = pr; RC[i, j] = rc; F[i, j] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return F, PR, RC


def one(wid):
    ws = L.windows_of(wid, V.KM[wid])
    per = [L.wc_ident(w, **DEC) for w in ws]
    curves, where = L.pack_ident(per)
    pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
    gt = GT[wid]; zone = ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    by_ya = {int(w["ya"]): wi for wi, w in enumerate(ws)}
    rows, dups = [], []
    ch = M.WINDOW
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        P, pj = [], []
        if len(pred):
            for i in np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())):
                c = M._prepare_sampled([P_all.curves[i]], zc)
                if c is not None:
                    P.append(c); pj.append(int(i))
        n_p, n_g = len(P), len(G)
        F, PR, RC = mats(P, G)
        Fm = np.where(F >= 0.5, F, 0.0)
        if n_p:
            r, c = linear_sum_assignment(-Fm); ok = Fm[r, c] >= 0.5
        else:
            r = c = np.zeros(0, int); ok = np.zeros(0, bool)
        k = int(ok.sum()); sumF = float(Fm[r, c][ok].sum())
        den = k + 0.5 * (n_g - k) + 0.5 * (n_p - k)
        S = sumF / den if n_p else 0.0
        paired_g = {int(j): int(i) for i, j in zip(r[ok], c[ok])}; paired_p = set(int(i) for i in r[ok])
        missed = [j for j in range(n_g) if j not in paired_g]
        # dup oracle
        add_n = 0; add_F = 0.0
        wi = by_ya.get(int(ya)); inv = {j: i for i, j in where[wi].items()} if wi is not None else {}
        for j in missed:
            if n_p == 0:
                break
            i = int(np.argmax(F[:, j]))
            if F[i, j] >= 0.5:
                add_n += 1; add_F += float(F[i, j])
                ci = inv.get(pj[i]); cd = per[wi][ci] if (wi is not None and ci is not None) else None
                dups.append(dict(id=wid, ya=int(ya), k=int(cd["k"]) if cd else -1, s=float(cd["s"]) if cd else -1.0, F_dup=float(F[i, j]), P_dup=float(PR[i, j]), R_dup=float(RC[i, j]),
                                 was_paired=int(i in paired_p), F_own=float(Fm[i, paired_g_inv] if False else (max(Fm[i]) if i in paired_p else 0.0)), n_g=n_g, n_p=n_p))
        S_dup = (sumF + add_F) / (den + 0.5 * add_n) if (n_p or add_n) else 0.0
        # dedup oracle: unpaired predictions lying on a paired annotation
        rm = 0
        for i in range(n_p):
            if i in paired_p:
                continue
            if any(PR[i, j] >= 0.5 for j in paired_g):
                rm += 1
        S_dedup = sumF / (den - 0.5 * rm) if den - 0.5 * rm > 0 else S
        # near oracle
        nn = 0
        for j in missed:
            if n_p == 0:
                break
            cand = [(F[i, j], i) for i in range(n_p) if i not in paired_p]
            if cand and 0.2 <= max(cand)[0] < 0.5:
                nn += 1
                fb, ib = max(cand)
                ci = inv.get(pj[ib]); cd = per[wi][ci] if (wi is not None and ci is not None) else None
                # what would the F be if this prediction were merged with the other unpaired predictions that lie on the same annotation?
                frag = [i for i in range(n_p) if i not in paired_p and PR[i, j] >= 0.5]
                NEAR.append(dict(id=wid, ya=int(ya), k=int(cd["k"]) if cd else -1, s=float(cd["s"]) if cd else -1.0, F=float(fb), P=float(PR[ib, j]), R=float(RC[ib, j]),
                                 glen=int(len(G[j].pts)), plen=int(len(P[ib].pts)), n_frag=len(frag), n_g=n_g, n_p=n_p,
                                 bestF_paired=float(max([F[i, j] for i in paired_p], default=0.0))))
        S_near = (sumF + 0.75 * nn) / den if den else S          # the pair replaces one missed + one spurious: den unchanged
        S_all = (sumF + add_F + 0.75 * nn) / (den + 0.5 * add_n - 0.5 * rm) if (den + 0.5 * add_n - 0.5 * rm) > 0 else S
        rows.append(dict(id=wid, ya=int(ya), n_g=n_g, n_p=n_p, pairs=k, S=S, S_dup=S_dup, S_dedup=S_dedup, S_near=S_near, S_all=S_all, n_dup=add_n, n_rm=rm, n_near=nn,
                         n_missed=len(missed)))
    nr = list(NEAR); NEAR.clear()
    return rows, dups, nr


if __name__ == "__main__":
    out = sys.argv[1]
    sol = L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(w for w in V.KM if w in GT), chunksize=1)
    W = pd.DataFrame([r for rr, _, _ in res for r in rr]); Dp = pd.DataFrame([d for _, dd, _ in res for d in dd]); Nr = pd.DataFrame([d for _, _, nn_ in res for d in nn_]); Nr.to_parquet(out + '_near.parquet')
    W.to_parquet(out + "_win.parquet"); Dp.to_parquet(out + "_dups.parquet")
    from lib import data
    mode = data.wells_table().set_index("id")["mode"]; PM = data.TEST_MODE_P
    wl = W.groupby("id")[["S", "S_dup", "S_dedup", "S_near", "S_all"]].mean()
    by = wl.groupby(mode.reindex(wl.index)).mean()
    rew = {c: sum(PM[k] * by.loc[k, c] for k in by.index) / sum(PM[k] for k in by.index) for c in wl.columns}
    print(f"windows {len(W)} | missed {int(W.n_missed.sum())} | dup-fixable {int(W.n_dup.sum())} | removable duplicates {int(W.n_rm.sum())} | near {int(W.n_near.sum())} | {time.time() - t0:.0f}s")
    for c in wl.columns:
        print(f"  {c:8s} plain {wl[c].mean() * 100:.3f} ({(wl[c] - wl.S).mean() * 100:+.3f}) | rew {rew[c] * 100:.3f} ({(rew[c] - rew['S']) * 100:+.3f}) | " + " ".join(f"{k}:{(by.loc[k, c] - by.loc[k, 'S']) * 100:+.2f}" for k in by.index))
    if len(Dp):
        print("dup cases:", len(Dp), "| the copied prediction was already paired:", int(Dp.was_paired.sum()), "| F_dup mean %.3f | wells %d" % (Dp.F_dup.mean(), Dp.id.nunique()))
        print("  top wells:", Dp.id.value_counts().head(12).to_dict())
