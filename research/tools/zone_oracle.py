"""CPU: upper bound of zone-aware filtering. Emitted candidates are dropped (or clipped) using the TRUE zone.

  bash cpu.sh 8 tools/zone_oracle.py <pred_dir> [tau]
variants:
  base          nothing
  drop<f>       drop a candidate when less than f of its length lies inside the true zone
  core<p>       drop a candidate when less than half of its length lies inside the zone shrunk by p px on the left/right
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, infer, imio, data

PRED = sys.argv[1]
TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
VARIANTS = [("base", None), ("xleak0.5", ("x", 0.5)), ("xleak0.35", ("x", 0.35)), ("xleak0.2", ("x", 0.2)), ("xleak0.1", ("x", 0.1)), ("xleak0.05", ("x", 0.05)),
            ("xleak0.2_pad10", ("xp", 0.2, 10.0)), ("xleak0.1_pad10", ("xp", 0.1, 10.0))]


def xleak(pts, zone, grow=0.0):
    """Share of the candidate's points that sit beside the zone: at a row that a zone rectangle covers, but outside every
    rectangle in x (rectangles grown by `grow` px sideways). Rows without any zone are ignored (the metric ignores them)."""
    if len(pts) == 0 or len(zone) == 0:
        return 0.0
    ins = np.zeros(len(pts), bool); rowz = np.zeros(len(pts), bool)
    for x0, y0, x1, y1 in zone:
        iy = (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        rowz |= iy
        ins |= iy & (pts[:, 0] >= x0 - grow) & (pts[:, 0] <= x1 + grow)
    n = int(rowz.sum())
    return float((rowz & ~ins).sum() / n) if n else 0.0


def dense(parts):
    out = []
    for p in parts:
        p = np.asarray(p, np.float64)
        if len(p) < 2:
            out.append(p); continue
        seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        n = np.maximum(1, np.ceil(seg).astype(int))
        t = np.concatenate([np.arange(k) / k for k in n] + [[1.0]])
        idx = np.concatenate([np.full(k, i) for i, k in enumerate(n)] + [[len(n) - 1]])
        tt = t.copy(); tt[-1] = 1.0
        a = p[idx]; b = p[np.minimum(idx + 1, len(p) - 1)]
        out.append(a + (b - a) * tt[:, None])
    return np.concatenate(out) if out else np.zeros((0, 2))


def frac_in(pts, zone, shrink=0.0):
    if len(pts) == 0:
        return 0.0
    ins = np.zeros(len(pts), bool)
    for x0, y0, x1, y1 in zone:
        ins |= (pts[:, 0] >= x0 + shrink) & (pts[:, 0] <= x1 - shrink) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    return float(ins.mean())


def build(wid):
    try:
        curves, zone = imio.load_ann(wid)
        zone = np.asarray(zone, float)
        ws = infer.load_dump(f"{PRED}/{wid}.npz")
        per = {v: [] for v, _ in VARIANTS}
        stats = dict(n=0, leak50=0)
        for w in ws:
            lst = infer.window_curves(w, tau=TAU)
            fr = []; fc = {}
            for s, parts in lst:
                d = dense(parts)
                fr.append(frac_in(d, zone)); fc[len(fr) - 1] = d
            stats["n"] += len(lst); stats["leak50"] += sum(1 for f, (s, p) in zip(fr, lst) if 0 < f < 0.5)
            xl = {i: xleak(fc[i], zone) for i in fc}; xl10 = {i: xleak(fc[i], zone, 10.0) for i in fc}
            for v, th in VARIANTS:
                if th is None:
                    per[v].append(lst)
                elif th[0] == "x":
                    per[v].append([it for i, it in enumerate(lst) if xl[i] < th[1] or fr[i] == 0.0])
                else:
                    per[v].append([it for i, it in enumerate(lst) if xl10[i] < th[1] or fr[i] == 0.0])
        return wid, {v: mt.curves_to_json(infer.pack(per[v])[:300]) for v, _ in VARIANTS}, stats
    except Exception as e:
        import traceback
        return wid, "ERR " + traceback.format_exc()[-300:], None


if __name__ == "__main__":
    wells = data.wells_table()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    parts = wells.set_index("id").loc[ids, "part"].unique()
    sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
    sol = sol[sol.id.isin(ids)].reset_index(drop=True)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(build, ids, chunksize=2)
    bad = [r for r in res if isinstance(r[1], str)]
    if bad: print("errors", len(bad), bad[0][1])
    res = [r for r in res if not isinstance(r[1], str)]
    n = sum(r[2]["n"] for r in res); leak = sum(r[2]["leak50"] for r in res)
    print(f"{len(res)} wells | emitted {n} | partly inside the true zone but < 50%: {leak} ({leak / max(1, n):.3%})", flush=True)
    mode = wells.set_index("id")["mode"]
    base = None
    for v, _ in VARIANTS:
        sub = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1][v] for r in res]})
        mean, pw = mt.score_frames(sol[sol.id.isin(sub.id)], sub, n_jobs=8)
        s = pd.Series(pw)
        if base is None: base = s
        d = (s - base)
        by = s.groupby(mode.loc[s.index]).mean()
        print(f"[{v}] mean {s.mean():.4f} | vs base {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} (wells better {int((d > 1e-4).sum())}, worse {int((d < -1e-4).sum())}) | "
              + " ".join(f"{k}:{by[k]:.3f}" for k in by.index), flush=True)
