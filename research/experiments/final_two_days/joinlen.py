"""path length per well with short joins only (64 px / 2 rows) and with the current rule (256 px / 8 rows) and the learned joins:  joinlen.py <val|test>"""
import sys; KIND = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import os, numpy as np, pandas as pd
from multiprocessing import get_context
if KIND == "val": import alt_var; import variants_g1 as V
else: import build_test as B; V = B.V
L = V.L; X = "/workspace/scratch/fx"; PD, TD = (f"{X}/join_p2", f"{X}/join_tab2") if KIND == "val" else (f"{X}/join_p2_t", f"{X}/join_tab2_t")
ln = lambda c: sum(float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) for p in c["parts"])
def one(wid):
    a = b = n = 0.0; rat = []
    for w in L.windows_of(wid, V.KM[wid]):
        A = {c["k"]: ln(c) for c in L.wc_ident(w, max_jump=64.0, max_gap=2)}; B_ = {c["k"]: ln(c) for c in L.wc_ident(w, max_jump=256.0, max_gap=8)}
        for k in B_: a += A.get(k, 0); b += B_[k]; n += 1; rat.append(B_[k] / max(1.0, A.get(k, 0)))
    j4 = j5 = nj = 0.0; f = f"{PD}/{wid}.npy"; t = f"{TD}/{wid}.npz"
    if os.path.exists(f) and os.path.exists(t): p = np.load(f); m = np.load(t)["m"]; q = p[:, 4]; j4 = float(m[q >= .4, 4].sum()); j5 = float(m[q >= .5, 4].sum()); nj = float((q >= .5).sum())
    return wid, n, a, b, j4, j5, nj, float(np.mean(np.array(rat) > 1.3)) if rat else 0.0
if __name__ == "__main__":
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    d = pd.DataFrame(r, columns=["id", "curves", "len64", "len256", "j4", "j5", "nj", "big"]).set_index("id"); d["r256"] = d.len256 / d.len64 - 1; d["r4"] = d.j4 / d.len64; d["r5"] = d.j5 / d.len64; d.to_parquet(f"{X}/joinlen_{KIND}.parquet")
    print(KIND, len(d), "wells | extra length from 64-256 px joins: mean", round(d.r256.mean(), 4), "quantiles 50/75/90/95/99", d.r256.quantile([.5, .75, .9, .95, .99]).round(3).tolist(), "| learned >= .5: mean", round(d.r5.mean(), 4), d.r5.quantile([.5, .75, .9, .95, .99]).round(3).tolist(), "| wells with > 20 % extra in total:", round(float((d.r256 + d.r5 > .2).mean()), 3))
