"""At a persistent jump of a kept candidate (>= 150 px between consecutive rows): does the annotation contain a JOIN (a near-
horizontal stretch covering the jump span at that row)?  Oracle: add the join to the candidate at exactly those events.
Also 'join all persistent jumps' (label-free upper/lower reference).  Official metric, held-out wells."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools"); sys.path.insert(0, "/workspace/scratch/lift")
from lib import data, imio, infer, mt
import stage2, shiftcopy as sc
PRED = "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", "s2"]); GS = {i: g for i, g in T.groupby("id")}
DKW = {k: v for k, v in stage2.DEC.items() if k not in ("recolor", "ribbon", "cut_file", "cut_min", "cut_x")}

def events(w, k):
    lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32); pr = np.flatnonzero(lo >= 0); ev = []
    if len(pr) < 40: return ev
    mid = (lo[pr] + hi[pr]) + 0.5; wd = (hi[pr] - lo[pr]) * 2 + 1
    for e in np.flatnonzero((np.abs(np.diff(mid)) >= 150) & (np.diff(pr) <= 3) & (wd[:-1] <= 40) & (wd[1:] <= 40)):
        a0 = max(0, e - 15); b1 = min(len(pr), e + 17)
        if e + 1 - a0 < 12 or b1 - e - 1 < 12: continue
        xa = float(np.median(mid[max(a0, e - 5):e + 1])); xb = float(np.median(mid[e + 1:min(b1, e + 7)]))
        if abs(xb - xa) < 150: continue
        ev.append((int(pr[e]), int(pr[e + 1]), xa, xb))
    return ev

def one(wid):
    curves, zone = imio.load_ann(wid); ws = infer.load_dump(f"{PRED}/{wid}.npz"); g = GS.get(wid)
    km = {(int(r.ya), int(r.k)): float(r.s2) for r in g.itertuples()} if g is not None else {}
    outs = {"base": [], "join_gt": [], "join_all": []}; st = dict(ev=0, gtjoin=0)
    for w in ws:
        p = np.array([km.get((w["ya"], k), 0.0) for k in range(len(w["prob"]))], np.float32); ya = int(w["ya"])
        w0 = dict(w); w0["prob"] = p; outs["base"].append(infer.window_curves(w0, tau=0.35, use_mult=False, **DKW))
        L = {"join_gt": None, "join_all": None}; G = None
        for k in np.flatnonzero(p >= 0.35):
            for (r0, r1, xa, xb) in events(w, int(k)):
                if G is None:
                    G = sc.gt_rows(curves, ya, ya + 1600)
                    for n_ in L: L[n_] = (w["lo"].astype(np.float32).copy(), w["hi"].astype(np.float32).copy())
                st["ev"] += 1
                # annotation join: some annotated curve whose row interval covers >= 70 % of the span in a row near the jump
                x0, x1 = min(xa, xb), max(xa, xb); rr = np.arange(max(0, 2 * r0 - 2), min(1600, 2 * r1 + 4)); has = False
                for lo_g, hi_g in G:
                    ov = np.minimum(hi_g[rr], x1) - np.maximum(lo_g[rr], x0)
                    if np.nanmax(np.where(np.isnan(ov), -1, ov)) >= 0.7 * (x1 - x0): has = True; break
                st["gtjoin"] += int(has)
                for n_ in ("join_all",) + (("join_gt",) if has else ()):
                    lo_, hi_ = L[n_]; lo_[k][r1] = min(lo_[k][r1], x0 / 2.0); hi_[k][r1] = max(hi_[k][r1], x1 / 2.0)      # a wide row: the decoder sweeps it
        for n_ in L:
            if L[n_] is None: outs[n_].append(outs["base"][-1]); continue
            w2 = {k_: v_ for k_, v_ in w.items() if k_ in ("ya", "yb")}; w2["lo"], w2["hi"] = L[n_]; w2["prob"] = p
            outs[n_].append(infer.window_curves(w2, tau=0.35, use_mult=False, **DKW))
    res = {}
    for n_ in outs:
        pc = json.loads(mt.curves_to_json(infer.pack(outs[n_])[:300])); pc = [[np.asarray(q, float) for q in _split(c)] for c in pc]
        res[n_] = mt.well_score(curves, pc, zone)
    return wid, res, st

def _split(c):
    parts, cur = [], []
    for q in c:
        if q is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else: cur.append(q)
    if len(cur) >= 2: parts.append(cur)
    return parts

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(GS)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    W = data.wells_table().set_index("id"); d = pd.DataFrame([dict(id=i, **r, **s) for i, r, s in res]).set_index("id"); d["mode"] = W.loc[d.index, "mode"]
    d.to_parquet("/workspace/scratch/lift/join_oracle.parquet"); P = data.TEST_MODE_P
    print(f"persistent jumps of kept candidates: {int(d.ev.sum())} in {int((d.ev > 0).sum())} wells | annotation has a join there: {int(d.gtjoin.sum())} ({d.gtjoin.sum() / max(1, d.ev.sum()):.1%}) in {int((d.gtjoin > 0).sum())} wells | {time.time() - t0:.0f}s")
    for c in ("base", "join_gt", "join_all"):
        s = d[c].dropna(); by = s.groupby(d.loc[s.index, "mode"]).mean(); rew = sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
        print(f"[{c:8s}] plain {s.mean():.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index))
    for c in ("join_gt", "join_all"):
        dd = (d[c] - d.base).dropna(); print(f"{c} - base: {dd.mean():+.5f} +- {dd.std() / np.sqrt(len(dd)):.5f} | better {int((dd > 0.002).sum())} worse {int((dd < -0.002).sum())}")
    m = d.assign(g=d.join_gt - d.base).sort_values("g", ascending=False); pd.set_option("display.width", 200); print(m[["mode", "ev", "gtjoin", "base", "join_gt", "join_all", "g"]].head(14).round(3).to_string())
