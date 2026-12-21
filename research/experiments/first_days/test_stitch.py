import os, sys, json, numpy as np, pandas as pd, time
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, data
import stage2
PRED = sys.argv[1]; TAU = 0.5

def job(a):
    wid, kw = a
    out = []; nm = 0
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        if kw is not None:
            keep = np.flatnonzero(w["prob"] >= kw.get("tau_s", 0.3))
            w, n = infer.stitch_window(w, keep, **{k: v for k, v in kw.items() if k != "tau_s"}); nm += n
        out.append(infer.window_curves(w, tau=TAU, use_mult=False, **stage2.DEC))
    return wid, mt.curves_to_json(infer.pack(out)[:300]), nm

if __name__ == "__main__":
    wells = data.wells_table(); mode = wells.set_index("id")["mode"]
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz"))
    sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)]
    base = None
    with get_context("fork").Pool(8) as pool:
        for name, kw in (("no stitching", None), ("gap2 dx2 ov8", dict()), ("gap4 dx3 ov8", dict(max_gap=4, max_dx=3.0)), ("gap2 dx2 ov2", dict(max_overlap=2)),
                         ("gap8 dx4 ov16", dict(max_gap=8, max_dx=4.0, max_overlap=16)), ("gap2 dx1 ov8 tau.15", dict(max_dx=1.0, tau_s=0.15))):
            res = pool.map(job, [(i, kw) for i in ids], chunksize=4)
            sub = pd.DataFrame([(r[0], r[1]) for r in res], columns=["id", "curves"])
            mean, pw = mt.score_frames(sol, sub, n_jobs=8); s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
            if base is None: base = s
            d = s - base
            print(f"[{name}] merges {sum(r[2] for r in res)} | mean {mean:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index) + f" | vs base {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} (better {int((d > 0.002).sum())}, worse {int((d < -0.002).sum())})", flush=True)
