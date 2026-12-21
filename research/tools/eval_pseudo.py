"""CPU: quality of pseudo-annotations where the truth is known (held-out wells).
  bash cpu.sh 8 tools/eval_pseudo.py <pseudo_dir>
Per well the pseudo curves are scored against the true annotation; windows covered by a pseudo zone ("clean" windows)
are reported separately: they are the only ones that would enter training."""
import os, sys, json
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, imio, data

PD = sys.argv[1]


def one(wid):
    try:
        tc, tz = imio.load_ann(wid)
        pc, pz = imio.load_ann(wid, f"{PD}/npz")
        pz = np.asarray(pz, float).reshape(-1, 4)
        clean = set(int(y // 1600 * 1600) for y in pz[:, 1])
        det = mt.well_detail(tc, pc, tz)
        rows = []
        for d in det:
            rows.append(dict(id=wid, ya=int(d["ya"]), clean=int(d["ya"]) in clean, score=d["score"], n_g=d["n_g"], n_p=d["n_p"], pairs=d["pairs"], missed=d["missed"], spur=d["spurious"],
                             meanF=d["sumF"] / max(1, d["pairs"])))
        return rows
    except Exception:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-300:])]


if __name__ == "__main__":
    pw = pd.read_parquet(f"{PD}/wells.parquet")
    W = data.wells_table().set_index("id")
    ids = [i for i in pw.id if i in W.index]
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d.columns and d.err.notna().any():
        print("errors", int(d.err.notna().sum()), d[d.err.notna()].err.iloc[0]); d = d[d.err.isna()]
    d["mode"] = d.id.map(W["mode"])
    n_all = len(W[W.part == "b12"])
    print(f"wells with pseudo-annotation {d.id.nunique()} of {n_all} | scored windows {len(d)} | clean share {d.clean.mean():.3f}")
    for name, g in (("clean windows", d[d.clean]), ("other windows", d[~d.clean])):
        if len(g) == 0: continue
        print(f"{name}: n {len(g)} | window score {g.score.mean():.4f} | pairs/annotated {g.pairs.sum() / g.n_g.sum():.4f} | missed/annotated {g.missed.sum() / g.n_g.sum():.4f}"
              f" | spurious/emitted {g.spur.sum() / max(1, g.n_p.sum()):.4f} | mean F of pairs {(g.meanF * g.pairs).sum() / max(1, g.pairs.sum()):.4f}")
    c = d[d.clean]
    print(c.groupby("mode").agg(windows=("score", "size"), wells=("id", "nunique"), score=("score", "mean"), missed=("missed", "sum"), spur=("spur", "sum"), n_g=("n_g", "sum")).round(4).to_string())
    print("clean share by mode:", d.groupby("mode").clean.mean().round(3).to_dict())
