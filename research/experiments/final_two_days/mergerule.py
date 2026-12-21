"""12-19: merge rule for coincident curves (label-free). At every boundary between two consecutive dump windows, kept
candidates that reach the bottom edge of the upper window ('enders') are matched one-to-one to kept candidates that
start at the top edge of the lower window ('starters') by their row intervals. An ender left without a starter of its
own, whose interval coincides with a starter that another ender took, has MERGED into that curve: the starter is emitted
a second time (a copy) in the lower window. Symmetric for splits (two starters, one ender -> copy the ender).
Copies propagate: a copy is an ender / starter itself. Scored with the official metric on b12 (stroke-free j256 frame).
Variants: X tolerance (px), 'distinct' (the merging candidates must be apart somewhere in their window), max propagation."""
import sys, os, math, json, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
import variants_g1 as V
L = V.L; M = L.official()
GT, ZONE = {}, {}
DEC = dict(L.DEC); DEC.update({"max_jump": 256.0, "max_gap": 8})
E = 6            # rows (stride 2) from the window edge that still count as 'reaches the edge'
VARIANTS = [dict(tag="x6_any", xtol=3, distinct=False, prop=99), dict(tag="x6_dist", xtol=3, distinct=True, prop=99), dict(tag="x12_dist", xtol=6, distinct=True, prop=99),
            dict(tag="x6_dist_p1", xtol=3, distinct=True, prop=1), dict(tag="x6_dist_p3", xtol=3, distinct=True, prop=3), dict(tag="x6_down", xtol=3, distinct=True, prop=99, down_only=True)]


def ends_of(w, k):
    lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32); r = np.flatnonzero(lo >= 0)
    return r, lo, hi


def apart(wa, ka, kb, d_cells=4, need=40):
    """rows where both are present and their intervals are more than d_cells apart (distinct curves somewhere in the window)"""
    la, ha = wa["lo"][ka].astype(np.float32), wa["hi"][ka].astype(np.float32); lb, hb = wa["lo"][kb].astype(np.float32), wa["hi"][kb].astype(np.float32)
    both = (la >= 0) & (lb >= 0)
    gap = np.maximum(lb - ha, la - hb)
    only = ((la >= 0) ^ (lb >= 0)).sum()
    return int((both & (gap > d_cells)).sum()) + int(only) >= need


def boundary_copies(ws, per, var):
    """returns per window a list of (k, n_copies) to add"""
    nwin = len(ws); n_rows = [len(w["lo"][0]) if len(w["lo"]) else 0 for w in ws]
    kept = [[c["k"] for c in per[i]] for i in range(nwin)]
    extra = [dict() for _ in range(nwin)]          # window -> {k: copies}
    gen = [dict() for _ in range(nwin)]            # propagation depth of the copies of k
    def link(i, direction):
        """direction +1: enders of window i -> starters of window i+1 (copies go to i+1); -1: starters of i -> enders of i-1 (copies go to i-1)"""
        j = i + direction
        if j < 0 or j >= nwin or ws[j]["ya"] - ws[i]["ya"] != direction * 1600 or not n_rows[i] or not n_rows[j]:
            return
        A, B = [], []                      # (k, lo, hi, multiplicity) at the shared edge
        for k in kept[i]:
            r, lo, hi = ends_of(ws[i], k)
            if len(r) == 0:
                continue
            e = r[-1] if direction > 0 else r[0]
            if (direction > 0 and e >= n_rows[i] - 1 - E) or (direction < 0 and e <= E):
                A.append((k, lo[e], hi[e], 1 + extra[i].get(k, 0)))
        for k in kept[j]:
            r, lo, hi = ends_of(ws[j], k)
            if len(r) == 0:
                continue
            e = r[0] if direction > 0 else r[-1]
            if (direction > 0 and e <= E) or (direction < 0 and e >= n_rows[j] - 1 - E):
                B.append((k, lo[e], hi[e]))
        if not A or not B:
            return
        xt = var["xtol"]
        gapm = np.array([[max(0.0, max(b[1] - a[2], a[1] - b[2])) for b in B] for a in A])          # interval gap in cells
        # how many curves arrive at every starter
        arrive = np.zeros(len(B)); src = [[] for _ in B]
        for ai, a in enumerate(A):
            bi = int(np.argmin(gapm[ai]))
            if gapm[ai, bi] <= xt:
                arrive[bi] += a[3]; src[bi].append(ai)
        for bi, b in enumerate(B):
            # starters competing for the same enders: count the starters that sit at this place
            here = [b2 for b2 in range(len(B)) if max(0.0, max(B[b2][1] - b[2], b[1] - B[b2][2])) <= xt]
            n_here = len(here) + sum(extra[j].get(B[b2][0], 0) for b2 in here)
            n_arr = sum(arrive[b2] for b2 in here)
            if bi != min(here):
                continue
            need = int(round(n_arr - n_here))
            if need <= 0:
                continue
            srcs = [a for b2 in here for a in src[b2]]
            if var["distinct"]:
                # at least one pair of the arriving candidates must be apart somewhere in their own window (or be a propagated copy)
                ks = [A[a][0] for a in srcs]
                ok = any(extra[i].get(k_, 0) > 0 for k_ in ks) or any(apart(ws[i], ks[u], ks[v]) for u in range(len(ks)) for v in range(u + 1, len(ks)))
                if not ok:
                    continue
            depth = 1 + max([gen[i].get(A[a][0], 0) for a in srcs] + [0])
            if depth > var["prop"]:
                continue
            kb = b[0]
            extra[j][kb] = extra[j].get(kb, 0) + min(need, 2); gen[j][kb] = depth
    for i in range(nwin - 1):
        link(i, +1)
    if not var.get("down_only"):
        for i in range(nwin - 1, 0, -1):
            link(i, -1)
    return extra


def one(wid):
    ws = L.windows_of(wid, V.KM[wid])
    per = [L.wc_ident(w, **DEC) for w in ws]
    gt = GT[wid]; zone = ZONE[wid]
    def score(per_):
        curves, where = L.pack_ident(per_)
        pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
        return M.score_well(gt, pred, zone, chunk=M.WINDOW)
    base = score(per); out = dict(id=wid, base=base)
    for var in VARIANTS:
        extra = boundary_copies(ws, per, var)
        n = sum(sum(d.values()) for d in extra)
        if n == 0:
            out[var["tag"]] = base; out["n_" + var["tag"]] = 0; continue
        per2 = []
        for i, lst in enumerate(per):
            l2 = list(lst)
            for c in lst:
                for q in range(extra[i].get(c["k"], 0)):
                    l2.append(dict(k=c["k"], s=c["s"] - 1e-4 * (q + 1), parts=c["parts"]))
            per2.append(l2)
        out[var["tag"]] = score(per2); out["n_" + var["tag"]] = n
    return out


if __name__ == "__main__":
    sol = L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    wids = sorted(GT); t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, wids, chunksize=2)
    T = pd.DataFrame(res); T = T[T.base.notna()]; T.to_parquet("/workspace/scratch/fx/mergerule.parquet")
    from lib import data
    mode = data.wells_table().set_index("id")["mode"]; T["mode"] = T.id.map(mode)
    te = data.test_table()["mode"].value_counts(normalize=True); vb = T["mode"].value_counts(normalize=True); wgt = T["mode"].map(lambda m: te.get(m, 0) / vb[m])
    rew = lambda c: float(np.average(T[c], weights=wgt))
    print(f"wells {len(T)} | base plain {T.base.mean():.4f} rew {rew('base'):.4f} | {time.time() - t0:.0f}s")
    for var in VARIANTS:
        t = var["tag"]; d = T[t] - T.base; ch = d != 0
        print(f"{t:12} copies {int(T['n_' + t].sum()):5d} in {int((T['n_' + t] > 0).sum()):3d} wells | plain {T[t].mean():.4f} ({100 * d.mean():+.3f} pt, se {100 * d.std() / np.sqrt(len(T)):.3f}) rew {rew(t):.4f} ({100 * (rew(t) - rew('base')):+.3f}) | "
              f"wells better {int((d > 1e-9).sum())} worse {int((d < -1e-9).sum())} | by mode " + " ".join(f"{m}:{100 * d[T['mode'] == m].mean():+.2f}" for m in ("bw", "pal", "rgb", "rgba")))
