"""CPU: window dumps -> submission curves -> official metric, for a grid of post-processing settings.

  bash cpu.sh 8 tools/score_dump.py <pred_dir> [json grid]     e.g. '{"tau":[0.3,0.4,0.5]}'
Reports the plain mean over wells, the mean per image mode and the mode-reweighted estimate (test mode mix).
"""
import os, sys, json, time, itertools
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, infer, data, guard

PRED = sys.argv[1]
GRID = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
BASE = dict(tau=0.5, wide=4.0, max_gap=2, min_len=50.0, min_rows=6, simplify=0.75, use_msc=False, use_mult=True, mult_tau=0.5, use_qual=False, max_jump=64.0, min_part=0.0, zmin=0.0, wide_multi=12.0, spread=False, band_rows=None, nms_views=None, tau_end=None,
            alpha=None)        # alpha: None = per-window scores; 0..1 = blend with the mean score of the chain across windows


def build(args):
    wid, kw = args
    try:
        kw = dict(kw); alpha = kw.pop("alpha", None)
        if alpha is None:
            curves = infer.curves_from_dump(f"{PRED}/{wid}.npz", **kw)
        else:
            curves = infer.curves_from_dump_linked(f"{PRED}/{wid}.npz", alpha=alpha, **kw)
        return wid, mt.curves_to_json(curves[:300])
    except Exception as e:
        return wid, "ERR " + repr(e)[:200]


def summarize(pw, wells):
    s = pd.Series(pw).dropna()
    m = wells.set_index("id").loc[s.index, "mode"]
    by = s.groupby(m).agg(["mean", "count"])
    rew = sum(data.TEST_MODE_P[k] * by.loc[k, "mean"] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    return float(s.mean()), float(rew), by


if __name__ == "__main__":
    wells = data.wells_table()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    sol_all = {}
    parts = wells.set_index("id").loc[ids, "part"].unique()
    sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
    sol = sol[sol.id.isin(ids)].reset_index(drop=True)
    keys = list(GRID.keys()); combos = list(itertools.product(*[GRID[k] for k in keys])) or [()]
    print(f"{len(ids)} wells from {PRED}", flush=True)
    rows = []
    with get_context("fork").Pool(8) as pool:
        for combo in combos:
            kw = dict(BASE); kw.update(dict(zip(keys, combo)))
            t0 = time.time()
            res = dict(pool.imap_unordered(build, [(i, kw) for i in ids], chunksize=4))
            errs = [k for k, v in res.items() if v.startswith("ERR")]
            if errs:
                print("build errors:", len(errs), res[errs[0]], flush=True)
            sub = pd.DataFrame({"id": ids, "curves": [res[i] if not res[i].startswith("ERR") else "[]" for i in ids]})
            mean, pw = mt.score_frames(sol, sub, n_jobs=8)
            m, rew, by = summarize(pw, wells)
            tag = " ".join(f"{k}={v}" for k, v in zip(keys, combo)) or "base"
            print(f"[{tag}] mean {m:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by.loc[k, 'mean']:.3f}({int(by.loc[k, 'count'])})" for k in by.index)
                  + f" | {time.time() - t0:.0f}s", flush=True)
            rows.append(dict(zip(keys, combo), mean=m, reweighted=rew, **{f"m_{k}": by.loc[k, "mean"] for k in by.index}))
            pd.Series(pw).to_frame("score").to_parquet(f"{PRED}/perwell_{'_'.join(str(c) for c in combo) or 'base'}.parquet")
    pd.DataFrame(rows).to_csv(f"{PRED}/grid_{int(time.time())}.csv", index=False)
