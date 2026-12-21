"""Official per-well scores of a decoded candidate table on an arbitrary set of LABELLED wells (yardstick: the 925 wells
of the 184 held-out families; check: the 415 b12 wells must reproduce the known numbers).
  SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=... bash cpu.sh 8 hf_score.py <pred dir> <table parquet> <col> <tau> <ids parquet> <out parquet> [dec json]
Writes per-well scores (id, s, mode, fam_n) and prints plain mean, test-mode-reweighted mean and the mean by mode."""
import os, sys, json, glob, time, importlib.util
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
from lib import mt, data

PRED, TAB, COL, TAU, IDS, OUT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6]
KW = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}
spec_ = importlib.util.spec_from_file_location("official_metric_hf", "/workspace/rogii/data/metric.py")
M = importlib.util.module_from_spec(spec_); sys.modules["official_metric_hf"] = M; spec_.loader.exec_module(M)
TABLE = None


def build(wid):
    g = TABLE.get(wid)
    if g is None or not os.path.exists(f"{PRED}/{wid}.npz"):
        return wid, "[]"
    curves = stage2.well_curves(PRED, wid, g, COL, TAU, **KW)
    return wid, mt.curves_to_json(curves[:300])


if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(set(pd.read_parquet(IDS).id.astype(str)))
    sol = []
    for f in sorted(glob.glob("/workspace/rogii/data/train_curves_b*.csv")):
        d = pd.read_csv(f, dtype={"id": str})
        sol.append(d[d.id.isin(ids)][["id", "curves", "zone"]])
    sol = pd.concat(sol).drop_duplicates("id").reset_index(drop=True)
    sol["Usage"] = "Public"
    t = pd.read_parquet(TAB, columns=["id", "ya", "k", COL])
    TABLE = {wid: g[["ya", "k", COL]] for wid, g in t[t.id.isin(ids)].groupby("id")}
    with get_context("fork").Pool(8) as pool:
        rows = pool.map(build, ids, chunksize=2)
    sub = pd.DataFrame(rows, columns=["id", "curves"])
    per = M.score_per_well(sol, sub, "id", n_jobs=8)
    w = data.wells_table().set_index("id")
    tr = w[w.part != "b12"]
    fam = tr.groupby(["W", "mode"]).size()
    df = pd.DataFrame({"id": list(per.keys()), "s": [np.nan if v is None else v for v in per.values()]}).dropna()
    df["mode"] = w.loc[df.id, "mode"].values
    df["fam_n"] = [int(fam.get((w.loc[i, "W"], w.loc[i, "mode"]), 0)) for i in df.id]
    df.to_parquet(OUT)
    bym = df.groupby("mode").s.mean()
    rew = sum(data.TEST_MODE_P[m] * bym.get(m, np.nan) for m in data.TEST_MODE_P if m in bym.index) / sum(data.TEST_MODE_P[m] for m in data.TEST_MODE_P if m in bym.index)
    print(f"[{os.path.basename(OUT)}] wells scored {len(df)} of {len(ids)} (solution rows {len(sol)}) | mean {df.s.mean():.4f} | test-mode reweighted {rew:.4f} | "
          + " ".join(f"{m}:{bym[m]:.3f}({int((df['mode'] == m).sum())})" for m in bym.index) + f" | {time.time() - t0:.0f}s", flush=True)
