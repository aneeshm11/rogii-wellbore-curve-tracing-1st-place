"""Fusion rule for SPECIALIST strands.  In the production rule a member that did not see a candidate counts 0, so a strand
that only the first member has (the specialist's) can reach at most 2/6.  Variants for clusters whose representative is
a specialist strand:  f0 production | f1 mean over the members that saw it | f2 first member's score alone | f3 mean of f0 and f2.
  bash cpu.sh 8 fuse_sp.py <fused merged dir> <substituted dump dir (rib_dump output)> <out table> <weights e.g. 2,1,1,1,1>"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer
PRED, SUBD, OUT = sys.argv[1:4]; W = np.asarray([float(x) for x in sys.argv[4].split(",")])
SW = pd.read_parquet(SUBD + "/_subwin.parquet"); NK = {(r.id, int(r.ya)): int(r.n_keep) for r in SW.itertuples()}
def one(wid):
    sp = {}
    if any(k[0] == wid for k in NK):
        for w in infer.load_dump(f"{SUBD}/{wid}.npz"):
            nk = NK.get((wid, int(w["ya"])))
            if nk is None: continue
            sp[int(w["ya"])] = {(w["lo"][k].tobytes(), w["hi"][k].tobytes()) for k in range(nk, len(w["prob"]))}
    out = []
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        e = w.get("ens_p"); s = sp.get(int(w["ya"]), ())
        for k in range(len(w["prob"])):
            out.append((wid, int(w["ya"]), k, (w["lo"][k].tobytes(), w["hi"][k].tobytes()) in s) + tuple(float(x) for x in e[k]))
    return out
if __name__ == "__main__":
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        rows = [r for rr in pool.map(one, ids, chunksize=4) for r in rr]
    M = len(rows[0]) - 4; d = pd.DataFrame(rows, columns=["id", "ya", "k", "sp"] + [f"p{j}" for j in range(M)]); P = d[[f"p{j}" for j in range(M)]].values
    f0 = (P * W).sum(1) / W.sum(); pres = (P * W).sum(1) / np.maximum(((P > 0) * W).sum(1), 1e-9); sp = d.sp.values
    d["f0"] = f0; d["f1"] = np.where(sp, pres, f0); d["f2"] = np.where(sp, P[:, 0], f0); d["f3"] = np.where(sp, 0.5 * (f0 + P[:, 0]), f0)
    d.to_parquet(OUT); s = d[d.sp]
    print(f"{len(ids)} wells, {len(d)} clusters, members {M} | specialist strands among the cluster representatives {int(sp.sum())} (expected {int(SW.n_add.sum())}) | of them seen by all members {float((s[[f'p{j}' for j in range(M)]].values > 0).all(1).mean()):.3f}, by the first member only {float(((s[[f'p{j}' for j in range(1, M)]].values > 0).sum(1) == 0).mean()):.3f}")
    k0 = s.f0 >= 0.35; print(f"specialist strands kept at 0.35: f0 {int(k0.sum())} | f1 {int((s.f1 >= .35).sum())} | f2 {int((s.f2 >= .35).sum())} | f3 {int((s.f3 >= .35).sum())} | first member's score >= 0.35 but f0 < 0.35: {int(((s.p0 >= .35) & ~k0).sum())}")
