"""12-19: 'empty x-range fill'. A dropped candidate whose x-extent overlaps no kept candidate is either in an unannotated
track (outside the zone: ignored by the metric) or the curve of an annotated track we left empty (a gain if it pairs).
Emit the best dropped candidates of every empty x-range. Scored with the official metric on b12 (stroke-free j256 frame).
Variants: score floor, margin around kept extents, window-level vs well-level emptiness, minimum rows, fills per window."""
import sys, os, math, json, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V
L = V.L; M = L.official()
GT, ZONE = {}, {}
DEC = dict(L.DEC); DEC.update({"max_jump": 256.0, "max_gap": 8})
FLOOR = 0.003
VARIANTS = [dict(tag="win_f005_m0", fmin=0.05, margin=0, well=False, minrows=400, nmax=9), dict(tag="win_f02_m30", fmin=0.02, margin=30, well=False, minrows=400, nmax=9),
            dict(tag="win_f005_m30", fmin=0.005, margin=30, well=False, minrows=400, nmax=9), dict(tag="well_f02_m30", fmin=0.02, margin=30, well=True, minrows=400, nmax=9),
            dict(tag="well_f005_m30", fmin=0.005, margin=30, well=True, minrows=400, nmax=9), dict(tag="well_f005_m60_1", fmin=0.005, margin=60, well=True, minrows=600, nmax=1),
            dict(tag="well_f005_m30_pers", fmin=0.005, margin=30, well=True, minrows=400, nmax=9, persist=0.5)]


def extent(w, k):
    lo = w["lo"][k]; hi = w["hi"][k]; r = np.flatnonzero(lo >= 0)
    if len(r) == 0:
        return None
    return 2.0 * lo[r].min(), 2.0 * hi[r].max() + 1.0, len(r)


def overlaps(a0, a1, occ, margin):
    return any((a1 >= b0 - margin) and (a0 <= b1 + margin) for b0, b1 in occ)


def one(wid):
    ws = L.windows_of(wid, V.KM[wid])
    low = [L.wc_ident(w, **dict(DEC, tau=FLOOR)) for w in ws]                 # every candidate >= FLOOR, decoded as production does
    per = [[c for c in lst if c["s"] >= L.TAU] for lst in low]
    gt = GT[wid]; zone = ZONE[wid]
    def score(per_):
        curves, where = L.pack_ident(per_)
        pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
        return M.score_well(gt, pred, zone, chunk=M.WINDOW)
    base = score(per); out = dict(id=wid, base=base)
    ext = [{c["k"]: extent(w, c["k"]) for c in lst} for w, lst in zip(ws, low)]
    kept_ext = [[ext[i][c["k"]][:2] for c in per[i] if ext[i][c["k"]] is not None] for i in range(len(ws))]
    well_occ = [e for lst in kept_ext for e in lst]
    for var in VARIANTS:
        adds = []
        for i, lst in enumerate(low):
            occ = list(well_occ) if var["well"] else list(kept_ext[i])
            pool = sorted([c for c in lst if var["fmin"] <= c["s"] < L.TAU], key=lambda c: -c["s"])
            got = []
            for c in pool:
                e = ext[i][c["k"]]
                if e is None or e[2] < var["minrows"]:
                    continue
                if overlaps(e[0], e[1], occ, var["margin"]) or overlaps(e[0], e[1], [g[1] for g in got], var["margin"]):
                    continue
                got.append((c, (e[0], e[1])))
                if len(got) >= var["nmax"]:
                    break
            adds.append(got)
        if var.get("persist"):                                   # keep a fill only if its x-range is filled in >= persist of the well's windows
            centres = [0.5 * (e[0] + e[1]) for got in adds for _, e in got]
            ok = lambda e: np.mean([any(abs(0.5 * (e2[0] + e2[1]) - 0.5 * (e[0] + e[1])) <= 40 for _, e2 in got) for got in adds]) >= var["persist"]
            adds = [[(c, e) for c, e in got if ok(e)] for got in adds]
        n = sum(len(g) for g in adds)
        if n == 0:
            out[var["tag"]] = base; out["n_" + var["tag"]] = 0; continue
        per2 = [list(per[i]) + [c for c, _ in adds[i]] for i in range(len(ws))]
        out[var["tag"]] = score(per2); out["n_" + var["tag"]] = n
    return out


if __name__ == "__main__":
    sol = L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(GT), chunksize=2)
    T = pd.DataFrame(res); T = T[T.base.notna()]; T.to_parquet("/workspace/scratch/fx/trackfill.parquet")
    from lib import data
    mode = data.wells_table().set_index("id")["mode"]; T["mode"] = T.id.map(mode)
    te = data.test_table()["mode"].value_counts(normalize=True); vb = T["mode"].value_counts(normalize=True); wgt = T["mode"].map(lambda m: te.get(m, 0) / vb[m])
    rew = lambda c: float(np.average(T[c], weights=wgt))
    print(f"wells {len(T)} | base plain {T.base.mean():.4f} rew {rew('base'):.4f} | {time.time() - t0:.0f}s")
    for var in VARIANTS:
        t = var["tag"]; d = T[t] - T.base
        top = T.assign(d=d).sort_values("d")
        print(f"{t:20} fills {int(T['n_' + t].sum()):6d} in {int((T['n_' + t] > 0).sum()):3d} wells | plain {T[t].mean():.4f} ({100 * d.mean():+.3f} pt, se {100 * d.std() / np.sqrt(len(T)):.3f}) rew {rew(t):.4f} ({100 * (rew(t) - rew('base')):+.3f}) | "
              f"better {int((d > 1e-9).sum())} worse {int((d < -1e-9).sum())} | best " + " ".join(f"{i}:{100 * v:+.1f}" for i, v in zip(top.id.tail(3), top.d.tail(3))) + " | worst " + " ".join(f"{i}:{100 * v:+.1f}" for i, v in zip(top.id.head(3), top.d.head(3))))
