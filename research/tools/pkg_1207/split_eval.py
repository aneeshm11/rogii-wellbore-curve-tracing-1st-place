"""Official metric when the parts of a kept candidate that are separated by a vertical gap become SEPARATE curve objects
under a rule (gap >= G rows and horizontal offset across the gap >= J px), instead of parts of one object (null gap).
  SPLIT_RULES='16:0,32:8,...' bash cpu.sh 8 split_eval.py <pred_dir> [table] [col]"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, infer
import stage2
pred = sys.argv[1]; tab = sys.argv[2] if len(sys.argv) > 2 else f"{pred}/cands_s2.parquet"; col = sys.argv[3] if len(sys.argv) > 3 else "s2"
RULES = [tuple(float(v) for v in r.split(":")) for r in os.environ.get("SPLIT_RULES", "0:0").split(",")]
_orig = infer.window_curves
G = J = 0.0; STAT = None

def patched(w, **kw):
    out = _orig(w, **kw)
    if G <= 0: return out
    res = []
    for s, parts in out:
        groups = [[parts[0]]]
        for p in parts[1:]:
            prev = groups[-1][-1]
            gap = float(p[0, 1] - prev[-1, 1]); dx = abs(float(p[0, 0] - prev[-1, 0]))
            if gap >= G and dx >= J: groups.append([p])
            else: groups[-1].append(p)
        for gi, g in enumerate(groups):
            res.append((s - 1e-6 * gi, g))
    return res
infer.window_curves = patched

if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_parquet(tab, columns=["id", "ya", "k", col])
    wells = data.wells_table(); mode = wells.set_index("id")["mode"]
    parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
    sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
    for (g, j) in RULES:
        G, J = g, j                                     # module globals are read by the forked workers
        pool = get_context("fork").Pool(8)
        mean, pw = stage2.score_with(pred, d, col, 0.35, sol, pool=pool)
        pool.close(); pool.join()
        s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
        rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
        s.to_frame("s").to_parquet(f"/workspace/scratch/dec/split_g{int(g)}_j{int(j)}_0.35.parquet")
        print(f"[gap>={g:g} rows, offset>={j:g} px] mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index) + f" | {time.time() - t0:.0f}s", flush=True)
