"""Per-window loss decomposition of the current pipeline on b12: where is the loss, by number of annotated curves in
the window and by error type (missed / spurious / geometry)."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, mt, imio
import stage2
PRED = "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"; COL = "s2"; TAU = 0.35
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", COL])
GS = {i: g for i, g in T.groupby("id")}

def one(wid):
    try:
        gt, zone = imio.load_ann(wid)
        pc = stage2.well_curves(PRED, wid, GS[wid], COL, TAU)
        pc = json.loads(mt.curves_to_json(pc)); pc = [[np.asarray(p, float) for p in _split(c)] for c in pc]
        det = mt.well_detail(gt, pc, zone)
    except Exception as e:
        return [dict(id=wid, err=repr(e))]
    rows = []
    for d in det:
        Fp = [float(d["F"][r, c]) for r, c in zip(d["r"], d["c"])] if d["pairs"] else []
        rows.append(dict(id=wid, ya=d["ya"], n_g=d["n_g"], n_p=d["n_p"], pairs=d["pairs"], missed=d["missed"], spurious=d["spurious"], sumF=d["sumF"], score=d["score"],
                         glen=d["glen"], fmin=min(Fp) if Fp else np.nan, f_lt9=int(sum(f < 0.9 for f in Fp))))
    return rows

def _split(c):
    parts, cur = [], []
    for p in c:
        if p is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else: cur.append(p)
    if len(cur) >= 2: parts.append(cur)
    return parts

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(GS)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d: print("errors:", d[d.err.notna()].err.head(5).tolist() if d.err.notna().any() else 0); d = d[d.score.notna()]
    d.to_parquet("/workspace/scratch/lift/win.parquet")
    print(f"{d.id.nunique()} wells, {len(d)} windows, well-mean score {d.groupby('id').score.mean().mean():.4f} | {time.time() - t0:.0f}s")
