"""What does the annotation do where a traced curve WRAPS (jumps by >= 150 px between consecutive rows)?
For every kept candidate of the held-out wells: jump events; the annotated curve it follows on one side of the jump is
looked up on the other side:  A = annotation follows the ink on both sides (joined across the track),
B = annotation continues at the unwrapped position (ink position +- jump),  C = annotation stops / pauses at the jump,
D = each side follows a DIFFERENT annotated curve,  N = no annotated curve followed on either side."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools"); sys.path.insert(0, "/workspace/scratch/lift")
from lib import data, imio, infer
import shiftcopy as sc
PRED = "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", "s2"]); GS = {i: g for i, g in T.groupby("id")}
R = 48          # rows examined on each side

def follow(G, rows, x, tol=6.0):
    """index of the annotated curve whose interval is within tol of x in most of the rows (>= 60 %), else -1."""
    best, bi = 0.0, -1
    for gi, (lo, hi) in enumerate(G):
        ok = (~np.isnan(lo[rows])) & (np.maximum(np.maximum(lo[rows] - x, x - hi[rows]), 0) <= tol)
        f = ok.mean() if len(rows) else 0.0
        if f > best: best, bi = f, gi
    return (bi if best >= 0.6 else -1), best

def one(wid):
    try: curves, zone = imio.load_ann(wid)
    except Exception: return []
    km = {(int(r.ya), int(r.k)): float(r.s2) for r in GS[wid].itertuples()} if wid in GS else {}
    out = []
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        ya = int(w["ya"]); n = len(w["prob"]); keep = [k for k in range(n) if km.get((ya, k), 0.0) >= 0.35]
        if not keep: continue
        G = None
        for k in keep:
            lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32); pr = np.flatnonzero(lo >= 0)
            if len(pr) < 40: continue
            mid = (lo[pr] + hi[pr]) + 0.5; wid_ = (hi[pr] - lo[pr]) * 2 + 1          # px
            j = np.flatnonzero((np.abs(np.diff(mid)) >= 150) & (np.diff(pr) <= 3) & (wid_[:-1] <= 40) & (wid_[1:] <= 40))
            for e in j:
                a0 = max(0, e - R // 2 + 1); b1 = min(len(pr), e + 1 + R // 2)
                ra = pr[a0:e + 1]; rb = pr[e + 1:b1]
                if len(ra) < 8 or len(rb) < 8: continue
                if G is None: G = sc.gt_rows(curves, ya, ya + 1600)
                xa = mid[a0:e + 1]; xb = mid[e + 1:b1]; jump = float(np.median(xb[:6]) - np.median(xa[-6:]))
                rows_a = np.clip(2 * ra, 0, 1599); rows_b = np.clip(2 * rb, 0, 1599)
                ga, fa_ = follow_rows(G, rows_a, xa); gb, fb_ = follow_rows(G, rows_b, xb)
                cls = "N"
                if ga >= 0 and gb >= 0: cls = "A" if ga == gb else "D"
                elif ga >= 0 or gb >= 0:
                    g = ga if ga >= 0 else gb
                    # is the annotated curve, on the side where the candidate does NOT follow it, at the unwrapped position?
                    rows_o, x_o, sgn = (rows_b, xb - jump, 1) if ga >= 0 else (rows_a, xa + jump, -1)
                    lo_g, hi_g = G[g]; ok = (~np.isnan(lo_g[rows_o])); 
                    if ok.mean() < 0.3: cls = "C"
                    else:
                        near = np.maximum(np.maximum(lo_g[rows_o] - x_o, x_o - hi_g[rows_o]), 0) <= 12.0
                        cls = "B" if (near & ok).sum() >= 0.6 * ok.sum() else "O"
                out.append((wid, ya, k, int(2 * pr[e]), jump, cls, int(e + 1 - a0), int(b1 - e - 1)))
    return out

def follow_rows(G, rows, x):
    best, bi = 0.0, -1
    for gi, (lo, hi) in enumerate(G):
        ok = (~np.isnan(lo[rows])) & (np.maximum(np.maximum(lo[rows] - x, x - hi[rows]), 0) <= 6.0)
        f = float(ok.mean())
        if f > best: best, bi = f, gi
    return (bi if best >= 0.6 else -1), best

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "k", "y", "jump", "cls", "na", "nb"]); d.to_parquet("/workspace/scratch/lift/wrap_events.parquet")
    W = data.wells_table().set_index("id"); d["mode"] = W.loc[d.id, "mode"].values
    print(f"jump events (>= 150 px between consecutive rows of a kept candidate): {len(d)} in {d.id.nunique()} wells | {time.time() - t0:.0f}s")
    names = {"A": "annotation follows the ink on both sides", "B": "annotation continues UNWRAPPED", "C": "annotation stops / pauses", "D": "two different annotated curves", "O": "annotation elsewhere on the other side", "N": "no annotation followed"}
    for c, g in d.groupby("cls"): print(f"   {c} ({names[c]}): {len(g)} events in {g.id.nunique()} wells | |jump| median {g.jump.abs().median():.0f}")
    pw = d.pivot_table(index="id", columns="cls", values="y", aggfunc="count", fill_value=0)
    for c in "ABCDON":
        if c not in pw: pw[c] = 0
    both = pw[(pw.A > 0) & (pw.B > 0)]; print(f"wells with A events: {int((pw.A > 0).sum())} | with B events: {int((pw.B > 0).sum())} | with both: {len(both)} | wells where B >= 3 and A == 0: {int(((pw.B >= 3) & (pw.A == 0)).sum())} | A >= 3 and B == 0: {int(((pw.A >= 3) & (pw.B == 0)).sum())}")
    pd.set_option("display.width", 200); print(pw.assign(tot=pw.sum(1)).sort_values("B", ascending=False).head(25).to_string())
