"""How many annotated curve-windows are reachable (a candidate with F >= 0.5) as a function of the class-score floor,
by template familiarity. c01_r3 held-out dump (candidates down to 0.002)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from collections import Counter
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2
PRED = "/workspace/rogii/work/runs/c01_r3/pred_fvall"
FLOORS = [0.5, 0.2, 0.05, 0.02, 0.01, 0.005, 0.002]

def one(wid):
    try:
        m = mt.M()
        ws = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        G_all = m._Parts(mt.to_arrays(curves))
        out = np.zeros((len(FLOORS) + 1,)); ncand = np.zeros(len(FLOORS))
        nw = 0
        for ya, zc in mt.windows(zone):
            G = G_all.window(zc)
            if not G: continue
            nw += 1; out[-1] += len(G)
            w = ws.get(int(ya))
            if w is None or len(w["prob"]) == 0: continue
            P = []; pr = []
            for k in range(len(w["prob"])):
                if (w["lo"][k] >= 0).sum() < 6: continue
                parts = stage2.decode(w, k)
                arr = mt.to_arrays([parts]) if parts else None
                if not arr: continue
                c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                if c is not None: P.append(c); pr.append(float(w["prob"][k]))
            if not P: continue
            F, _, _ = mt.f_matrix(G, P); pr = np.array(pr)
            for i, f in enumerate(FLOORS):
                sel = pr >= f
                ncand[i] += sel.sum()
                if sel.any(): out[i] += (F[sel].max(0) >= 0.5).sum()
        return wid, out, ncand, nw
    except Exception:
        import traceback
        return wid, traceback.format_exc()[-300:], None, 0

if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    bad = [r for r in res if isinstance(r[1], str)]
    if bad: print("errors", len(bad), bad[0][1])
    res = [r for r in res if not isinstance(r[1], str)]
    w = data.wells_table(); tr = w[w.part != "b12"]; W = w.set_index("id")
    ct = Counter(zip(tr.W, tr["mode"]))
    fam = {r[0]: ("unfamiliar (<20)" if ct.get((int(W.loc[r[0], "W"]), W.loc[r[0], "mode"]), 0) < 20 else "familiar (20+)") for r in res}
    for grp in ("unfamiliar (<20)", "familiar (20+)", "ALL"):
        rs = [r for r in res if grp == "ALL" or fam[r[0]] == grp]
        # well-weighted: per well share of annotated curve-windows reachable
        cov = np.array([r[1][:-1] / max(1, r[1][-1]) for r in rs]); nc = np.array([r[2] / max(1, r[3]) for r in rs])
        print(f"{grp}: wells {len(rs)} | annotated curve-windows {int(sum(r[1][-1] for r in rs))}")
        print("   floor                 " + " ".join(f"{f:7.3f}" for f in FLOORS))
        print("   reachable (well mean) " + " ".join(f"{v:7.4f}" for v in cov.mean(0)))
        print("   candidates per window " + " ".join(f"{v:7.1f}" for v in nc.mean(0)))
    print(f"done {time.time() - t0:.0f}s")
