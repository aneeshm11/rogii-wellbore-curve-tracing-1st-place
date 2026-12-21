"""12-19: per-row mask confidence of ONE source model for every kept held-out candidate (production per-mode frame): the source candidate that traces the
same curve (one-to-one, F >= 0.5); rows where it runs > 1.5 cells from the kept path get 0.   conf_side.py <dump dir with rowp/> <out dir>"""
import sys, os, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
SRC, OUT = sys.argv[1:3]; sys.argv = ["alt_side.py", OUT, "[]"]
import numpy as np
from multiprocessing import get_context
import alt_side as S
V = S.V; L = S.L; infer = S.infer; lsa = S.linear_sum_assignment


def one(wid):
    ws = L.windows_of(wid, V.KM[wid]); p = f"{SRC}/{wid}.npz"
    if not os.path.exists(p): return wid, 0, 0, 0
    src = {int(w["ya"]): w for w in infer.load_dump(p)}; YA, K, C = [], [], []; n_m = 0
    for w in ws:
        ks = np.flatnonzero(w["prob"] >= 0.35)
        if len(ks) == 0: continue
        lo = w["lo"][ks].astype(np.int32); hi = w["hi"][ks].astype(np.int32); R = lo.shape[1]; q = np.zeros((len(ks), 800), np.uint8); x = src.get(int(w["ya"]))
        if x is not None and len(x["prob"]) and x["lo"].shape[1] == R and "rp" in x:
            l2 = x["lo"].astype(np.int32); h2 = x["hi"].astype(np.int32); F = S.overlap(lo, hi, l2, h2); U = np.where(F >= 0.5, F + 0.2 * x["prob"][None], 0.0); r, c = lsa(-U)
            for a, b in zip(r, c):
                if F[a, b] >= 0.5:
                    n_m += 1; ok = (lo[a] >= 0) & (l2[b] >= 0) & (np.abs((lo[a] + hi[a]) - (l2[b] + h2[b])) / 2 <= np.maximum(1.5, 0.15 * (hi[a] - lo[a])))
                    q[a, :R] = np.where(ok, x["rp"][b], 0)
        YA += [int(w["ya"])] * len(ks); K += ks.tolist(); C.append(q)
    if YA: np.savez_compressed(f"{OUT}/{wid}.npz", ya=np.array(YA), k=np.array(K), q=np.concatenate(C))
    return wid, len(YA), n_m, 1


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    with get_context("fork").Pool(8) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    print(f"{len(r)} wells, with source dump {sum(x[3] for x in r)} | kept {sum(x[1] for x in r)} | matched {sum(x[2] for x in r) / max(1, sum(x[1] for x in r)):.3f} | {time.time() - t0:.0f}s")
