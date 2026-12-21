"""Official metric of the production pipeline when multiplicity copies are emitted (P(count >= 2) >= mult_tau)."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
pred = sys.argv[1]; taus = [float(t) for t in sys.argv[2].split(",")]
t0 = time.time()
d = pd.read_parquet(f"{pred}/cands_s2.parquet", columns=["id", "ya", "k", "s2"])
wells = data.wells_table(); mode = wells.set_index("id")["mode"]
parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
pool = get_context("fork").Pool(8)
for mt_ in taus:
    kw = dict(use_mult=True, mult_tau=mt_) if mt_ < 1.5 else {}
    mean, pw = stage2.score_with(pred, d, "s2", 0.35, sol, pool=pool, **kw)
    s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
    rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    s.to_frame("s").to_parquet(f"/workspace/scratch/dec/mult{int(mt_ * 100)}_0.35.parquet")
    print(f"[mult_tau={mt_}] mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index) + f" | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
