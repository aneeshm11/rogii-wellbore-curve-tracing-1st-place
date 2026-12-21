"""CPU: is the annotation offset from the ink? Official score of the pipeline's curves after a rigid shift (dx, dy).

  bash cpu.sh 8 tools/shift_scan.py <pred_dir> [tau] [col]
Reports (a) the mean score for every global shift (a systematic bias would show as an optimum away from 0,0) and
(b) per well the best shift on a coarse grid and what it would gain (annotation drawn beside the ink in that well)."""
import os, sys, json, time, itertools
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2

PRED = sys.argv[1]
TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
COL = sys.argv[3] if len(sys.argv) > 3 else "s2"
FINE = [(dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)]
COARSE = [(dx, dy) for dx in (-9, -6, -3, 0, 3, 6, 9) for dy in (-9, -6, -3, 0, 3, 6, 9)]
SHIFTS = sorted(set(FINE + COARSE))
TABLE = None


def one(wid):
    try:
        curves, zone = imio.load_ann(wid)
        pred = stage2.well_curves(PRED, wid, TABLE.get(wid), COL, TAU)
        out = {}
        for dx, dy in SHIFTS:
            sh = [[p + np.array([dx, dy], p.dtype) for p in c] for c in pred]
            out[(dx, dy)] = mt.well_score(curves, sh, zone)
        return wid, out
    except Exception:
        import traceback
        return wid, traceback.format_exc()[-300:]


if __name__ == "__main__":
    t0 = time.time()
    t = pd.read_parquet(f"{PRED}/cands_s2.parquet")
    TABLE = {wid: g[["ya", "k", COL]] for wid, g in t.groupby("id")}
    wells = data.wells_table().set_index("id")
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    bad = [r for r in res if isinstance(r[1], str)]
    if bad: print("errors", len(bad), bad[0][1])
    d = pd.DataFrame({r[0]: r[1] for r in res if not isinstance(r[1], str)}).T
    d.columns = [f"{a},{b}" for a, b in d.columns]
    d = d.astype(float)
    d.to_parquet(f"{PRED}/shift_scan.parquet")
    mode = wells.loc[d.index, "mode"]
    P_ = data.TEST_MODE_P
    def rew(s):
        by = s.groupby(mode).mean(); return sum(P_[k] * by[k] for k in by.index) / sum(P_[k] for k in by.index)
    print(f"{len(d)} wells, {time.time() - t0:.0f}s | base (0,0): plain {d['0,0'].mean():.4f} reweighted {rew(d['0,0']):.4f}")
    print("global shift, mode-reweighted score (rows dy, columns dx):")
    g = pd.DataFrame({dx: {dy: rew(d[f"{dx},{dy}"]) for dy in (-2, -1, 0, 1, 2)} for dx in (-2, -1, 0, 1, 2)})
    print(g.round(4).to_string())
    g2 = pd.DataFrame({dx: {dy: rew(d[f"{dx},{dy}"]) for dy in (-9, -6, -3, 0, 3, 6, 9)} for dx in (-9, -6, -3, 0, 3, 6, 9)})
    print(g2.round(3).to_string())
    cc = [f"{a},{b}" for a, b in COARSE]
    best = d[cc].idxmax(1); gain = d[cc].max(1) - d["0,0"]
    print(f"\nper-well best coarse shift: wells that gain > 0.05: {int((gain > 0.05).sum())} | > 0.2: {int((gain > 0.2).sum())} | mean gain plain {gain.mean():.4f} | reweighted {rew(gain):.4f}")
    top = gain.sort_values(ascending=False).head(25)
    print(pd.DataFrame({"gain": top, "best": best[top.index], "base": d.loc[top.index, "0,0"], "mode": mode[top.index], "ncurves": wells.loc[top.index, "n_curves"]}).round(3).to_string())
