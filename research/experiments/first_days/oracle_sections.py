"""Oracle: what if every predicted curve were cut along the annotated depth sections (zone rectangles)?
For each kept candidate and each zone rectangle that contains it horizontally: emit the candidate's rows inside the
rectangle's depth range as its own curve. Upper bound of what perfect page / section handling can add."""
import os, sys, numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, data, imio
import stage2
PRED = sys.argv[1]; TAU = 0.5

GROUPS = {}

def groups_of(zone):
    """Zone rectangles that are the same track continued in depth (same x-range within 30 px)."""
    n = len(zone); used = [False] * n; out = []
    for i in range(n):
        if used[i]: continue
        g = [j for j in range(n) if not used[j] and abs(zone[j, 0] - zone[i, 0]) < 30 and abs(zone[j, 2] - zone[i, 2]) < 30]
        for j in g: used[j] = True
        out.append(sorted(g, key=lambda j: zone[j, 1]))
    return out

def job(a):
    wid, split = a
    curves, zone = imio.load_ann(wid)
    zone = np.asarray(zone, float)
    GROUPS[wid] = groups_of(zone)
    out = []; nsplit = 0
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        if not split:
            out.append(infer.window_curves(w, tau=TAU, use_mult=False, **stage2.DEC)); continue
        R = w["lo"].shape[1] if len(w["prob"]) else 0
        ys = w["ya"] + 2 * np.arange(R) + 0.5
        lo_n, hi_n, pr = [], [], []
        for k in np.flatnonzero(w["prob"] >= TAU):
            ok = w["lo"][k] >= 0
            if ok.sum() < 6: continue
            xc = (w["lo"][k][ok] + w["hi"][k][ok]) + 1.0          # pixel x of the interval centre
            # depth sections of the track this candidate lives in: rectangles with (nearly) the same x-range, stacked in depth
            best = None
            for g in GROUPS[wid]:
                x0, x1 = zone[g[0], 0], zone[g[0], 2]
                if len(g) > 1 and ((xc >= x0) & (xc <= x1)).mean() >= 0.5:
                    if best is None or len(g) > len(best): best = g
            pieces = []
            if best is not None:
                for i in best:
                    rows = ok & (ys >= zone[i, 1]) & (ys <= zone[i, 3])
                    if rows.sum() >= 6: pieces.append(rows)
                cov = np.zeros(len(ok), bool)
                for r_ in pieces: cov |= r_
                rest = ok & ~cov
                if rest.sum() >= 6: pieces.append(rest)
            if len(pieces) <= 1:
                pieces = [ok]
            else:
                nsplit += len(pieces) - 1
            for rows in pieces:
                l = np.where(rows, w["lo"][k], -1); h = np.where(rows, w["hi"][k], -1)
                lo_n.append(l); hi_n.append(h); pr.append(w["prob"][k])
        if not pr:
            out.append([]); continue
        w2 = dict(w); n = len(pr)
        w2["lo"] = np.stack(lo_n).astype(np.int16); w2["hi"] = np.stack(hi_n).astype(np.int16); w2["prob"] = np.array(pr, np.float32)
        w2["msc"] = np.ones(n, np.float32); w2["qual"] = np.ones(n, np.float32); w2["zfrac"] = np.ones(n, np.float32); w2["mult"] = np.ones((n, 1), np.float32)
        out.append(infer.window_curves(w2, tau=TAU, use_mult=False, **stage2.DEC))
    return wid, mt.curves_to_json(infer.pack(out)[:300]), nsplit

if __name__ == "__main__":
    wells = data.wells_table(); mode = wells.set_index("id")["mode"]
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz"))
    sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)]
    base = None
    with get_context("fork").Pool(8) as pool:
        for name, split in (("as predicted", False), ("cut along annotated sections", True)):
            res = pool.map(job, [(i, split) for i in ids], chunksize=4)
            sub = pd.DataFrame([(r[0], r[1]) for r in res], columns=["id", "curves"])
            mean, pw = mt.score_frames(sol, sub, n_jobs=8); s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
            if base is None: base = s
            d = s - base
            print(f"[{name}] extra pieces {sum(r[2] for r in res)} | mean {mean:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index)
                  + f" | vs base {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} (better {int((d > 0.002).sum())}, worse {int((d < -0.002).sum())})", flush=True)
            if split:
                top = d.sort_values(ascending=False).head(8); print("   largest gains:", {k: round(float(v), 3) for k, v in top.items()})
