"""How many spurious emitted curves are leaks from a neighbouring track into the padded edge of the zone?
For every emitted candidate that matches no annotated curve: share of its predicted length that lies inside the zone."""
import os, sys, numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, infer, imio, data
PRED = sys.argv[1]; TAU = 0.5
KW = dict(tau=TAU, max_jump=32.0, use_mult=False)

def plen(parts):
    return float(sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])).sum() for p in parts))

def one(wid):
    ws = infer.load_dump(f"{PRED}/{wid}.npz"); curves, zone = imio.load_ann(wid)
    m = mt.M(); zone = np.asarray(zone, float); G_all = m._Parts(mt.to_arrays(curves)); wmap = {w["ya"]: w for w in ws}
    rows = []
    for ya, zc in mt.windows(zone):
        G = G_all.window(zc)
        if not G: continue
        w = wmap.get(int(ya))
        if w is None: continue
        for s, parts in infer.window_curves(w, **KW):
            arr = mt.to_arrays([parts])
            if not arr: continue
            sp = m._Sampled(*m._sample_curve(arr[0]))
            c = m._prepare_sampled([sp], zc)
            if c is None: continue                         # nothing (>= 50 px) inside the zone: ignored by the metric
            total = len(sp.pts); inz = len(c.pts)
            F, _, _ = mt.f_matrix(G, [c])
            rows.append(dict(id=wid, ya=ya, score=s, total=total, inz=inz, frac=inz / max(1, total), bestF=float(F.max()), n_g=len(G)))
    return rows

if __name__ == "__main__":
    wells = data.wells_table()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz"))
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]).merge(wells[["id", "mode"]], on="id")
    d["off"] = d.bestF < 0.5
    print(f"emitted candidates counted by the metric: {len(d)} | off-curve (best F < 0.5): {int(d.off.sum())} ({d.off.mean():.3f})")
    o = d[d.off]
    for a, b in ((0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)):
        print(f"   off-curve with share of length inside the zone in [{a},{b}): {((o.frac >= a) & (o.frac < b)).mean():.3f}")
    print("matched candidates: share with in-zone fraction < 0.5:", round(float((d[~d.off].frac < 0.5).mean()), 4), "| < 0.8:", round(float((d[~d.off].frac < 0.8).mean()), 4))
    print("by mode: off-curve share that is a leak (in-zone fraction < 0.5):"); print(o.groupby("mode").apply(lambda g: pd.Series(dict(n_off=len(g), leak=(g.frac < 0.5).mean())), include_groups=False).round(3).to_string())
    # what would dropping leaks buy? upper bound: remove off-curve candidates with frac < 0.5 from the denominators
    d.to_parquet(f"{PRED}/leak.parquet")
