"""12-19: test-side anomaly scan of the KEPT candidates (production per-mode tables, after fill): per well the share of kept
candidates whose path jumps a lot between consecutive rows (>= 20 jumps of > 120 px) or spans > 70 % of the image width."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from multiprocessing import get_context
from lib import infer, data
S = "/workspace/scratch/fs"
TE = data.test_table().set_index("id")
SRC = {"adapted": (f"{S}/s52a_1_t/mtest/d", None), "s24": ("/workspace/scratch/diag/shared/best_test", None)}
KM = {}


def one(wid):
    mode = TE.loc[wid, "mode"]; W = int(TE.loc[wid, "W"])
    name = "s24" if mode == "bw" else "adapted"
    km = KM[name].get(wid, {})
    ws = infer.load_dump(f"{SRC[name][0]}/{wid}.npz")
    n = j20 = wide = 0; rows_tot = 0
    for w in ws:
        for k in range(len(w["prob"])):
            if km.get((int(w["ya"]), k), 0.0) < 0.35:
                continue
            lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32); r = np.flatnonzero(lo >= 0)
            if len(r) < 20:
                continue
            c = lo[r] + hi[r]                                  # centre in px (approx.)
            jumps = int((np.abs(np.diff(c)) > 120).sum())
            n += 1; j20 += jumps >= 20; wide += (2 * hi[r].max() - 2 * lo[r].min()) > 0.7 * W; rows_tot += len(r)
    return dict(id=wid, mode=mode, W=W, H=int(TE.loc[wid, "H"]), windows=len(ws), kept=n, jumpy=j20, wide=wide)


if __name__ == "__main__":
    for name, col_path in (("adapted", f"{S}/s52a_1_t/mtest/d/fusedf.parquet"), ("s24", "/workspace/scratch/diag/shared/best_test/fused_fill.parquet")):
        t = pd.read_parquet(col_path, columns=["id", "ya", "k", "f"])
        KM[name] = {wid: {(int(a), int(b)): float(c) for a, b, c in zip(g.ya, g.k, g.f)} for wid, g in t.groupby("id")}
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, list(TE.index), chunksize=8)
    T = pd.DataFrame(res); T["jumpy_share"] = T.jumpy / T.kept.clip(lower=1); T["wide_share"] = T.wide / T.kept.clip(lower=1)
    T.to_parquet("/workspace/scratch/dup/geomscan_test.parquet")
    P = pd.read_parquet("/workspace/scratch/dup/period_test.parquet").set_index("id")
    T = T.join(P[["best_p", "rep", "other"]], on="id")
    pd.set_option("display.width", 220)
    print("test wells", len(T), "| wells with >= 20 % jumpy kept candidates:", int((T.jumpy_share >= 0.2).sum()), "| >= 5 %:", int((T.jumpy_share >= 0.05).sum()), "| wide share >= 0.3:", int((T.wide_share >= 0.3).sum()))
    print(T.sort_values("jumpy_share", ascending=False).head(30).round(3).to_string(index=False))
    print("by wide share:"); print(T.sort_values("wide_share", ascending=False).head(14).round(3).to_string(index=False))
