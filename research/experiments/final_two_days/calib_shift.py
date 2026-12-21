"""12-19: does test-time adaptation make the first stage more confident on the wells it adapted on (test) than on wells it
never saw (b12)? Per well: candidates with first-stage prob >= 0.05: mean prob, share in (0.2, 0.8), share >= 0.9, count per
window; parent (d10_cst) vs child (d10t), on b12 and on test, by scan mode."""
import sys, os, glob
sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import infer, data
R = "/workspace/rogii/work/runs"
PAIRS = [("d10_cst", "d10t"), ("d12_cst", "d12t"), ("e22_cst", "e22t"), ("d10_cst", "d10x")]


def stat(path):
    try:
        ws = infer.load_dump(path)
    except Exception as e:
        return None
    p = np.concatenate([np.asarray(w["prob"], np.float32) for w in ws]) if ws else np.zeros(0)
    q = p[p >= 0.05]
    if len(q) == 0:
        return (0.0, 0.0, 0.0, 0.0, len(ws))
    return (float(q.mean()), float(((q > 0.2) & (q < 0.8)).mean()), float((q >= 0.9).mean()), len(q) / max(1, len(ws)), len(ws))


def job(a):
    run, split, wid = a
    s = stat(f"{R}/{run}/pred_{split}/{wid}.npz")
    return None if s is None else (run, split, wid) + s


if __name__ == "__main__":
    mode = {**dict(zip(data.wells_table().id, data.wells_table()["mode"])), **dict(zip(data.test_table().id, data.test_table()["mode"]))}
    b12 = data.wells_table(); b12 = b12[b12.part == "b12"].id.tolist(); te = data.test_table().id.tolist()[::2]
    runs = sorted(set(r for p in PAIRS for r in p))
    jobs = [(r, sp, w) for r in runs for sp, lst in (("fvall", b12), ("ftest", te)) for w in lst]
    with get_context("fork").Pool(8) as pool:
        res = [x for x in pool.map(job, jobs, chunksize=64) if x is not None]
    T = pd.DataFrame(res, columns=["run", "split", "id", "mean_p", "mid", "hi", "cand_per_win", "nwin"]); T["mode"] = T.id.map(mode)
    T.to_parquet("/workspace/scratch/fx/calib_shift.parquet")
    for par, ch in PAIRS:
        a = T[T.run == par].set_index(["split", "id"]); b = T[T.run == ch].set_index(["split", "id"])
        j = a.join(b, lsuffix="_p", rsuffix="_c", how="inner").reset_index()
        print(f"=== {par} -> {ch}")
        for m in ("all", "rgb", "pal", "bw", "rgba"):
            g = j if m == "all" else j[j.mode_p == m]
            row = []
            for sp in ("fvall", "ftest"):
                h = g[g.split == sp]
                if len(h) == 0:
                    row.append(f"{sp}: -"); continue
                row.append(f"{sp} n {len(h):4d}: mean_p {h.mean_p_p.mean():.4f}->{h.mean_p_c.mean():.4f} ({h.mean_p_c.mean() - h.mean_p_p.mean():+.4f}) | mid {h.mid_p.mean():.4f}->{h.mid_c.mean():.4f} ({h.mid_c.mean() - h.mid_p.mean():+.4f}) | hi {h.hi_p.mean():.4f}->{h.hi_c.mean():.4f} ({h.hi_c.mean() - h.hi_p.mean():+.4f})")
            print(f"  {m:5} " + "  ||  ".join(row))
