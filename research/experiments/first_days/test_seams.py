import os, sys, json, numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, data, store
import stage2
PRED = sys.argv[1]; TAU = 0.6

def job(a):
    wid, kw = a
    out = []; ns = 0
    st = store.open_store(wid) if kw is not None else None
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        if kw is not None and len(w["prob"]):
            img = st.crop(w["ya"], w["yb"], 0, st.W)
            b = infer.blank_rows(img, thr=kw["thr"])
            n = len(b) // 2 * 2
            b2 = b[:n].reshape(-1, 2).all(1) if kw.get("both", True) else b[:n].reshape(-1, 2).any(1)
            # seam = start of each run of blank stride-2 rows of at least `min_run`
            d = np.diff(np.r_[0, b2.astype(np.int8), 0]); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1)
            seams = [int((x + y) // 2) for x, y in zip(s, e) if y - x >= kw["min_run"]]
            w, k = infer.split_at_seams(w, seams); ns += k
        out.append(infer.window_curves(w, tau=TAU, use_mult=False, **stage2.DEC))
    if st is not None: st.close()
    return wid, mt.curves_to_json(infer.pack(out)[:300]), ns

if __name__ == "__main__":
    wells = data.wells_table(); mode = wells.set_index("id")["mode"]
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz"))
    sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)]
    base = None
    with get_context("fork").Pool(8) as pool:
        for name, kw in (("no seam cuts", None), ("blank<0.02, run>=1", dict(thr=0.02, min_run=1)), ("blank<0.02, run>=2", dict(thr=0.02, min_run=2)),
                         ("blank<0.005, run>=1", dict(thr=0.005, min_run=1)), ("blank<0.05, run>=1", dict(thr=0.05, min_run=1)), ("blank<0.02 any-row, run>=1", dict(thr=0.02, min_run=1, both=False))):
            res = pool.map(job, [(i, kw) for i in ids], chunksize=4)
            sub = pd.DataFrame([(r[0], r[1]) for r in res], columns=["id", "curves"])
            mean, pw = mt.score_frames(sol, sub, n_jobs=8); s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
            if base is None: base = s
            d = s - base
            print(f"[{name}] cuts {sum(r[2] for r in res)} | mean {mean:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index)
                  + f" | vs base {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} (better {int((d > 0.002).sum())}, worse {int((d < -0.002).sum())})", flush=True)
