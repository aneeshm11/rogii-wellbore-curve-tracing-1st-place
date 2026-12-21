"""Row-centre hit rate (stroke-free j256 frame, paired candidates) by the well's annotation step class and row width;
for 5-px-grid wells also by the row's offset from the annotation's vertex rows."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import get_context
D = "/workspace/scratch/fx/rd"
G = pd.read_parquet("/workspace/scratch/fx/grid/vgrid_b12.parquet").set_index("id")
P = pd.read_parquet(f"{D}/pairs.parquet"); P["key"] = P.ya.astype(str) + "_" + P.k.astype(str)
WB = np.array([0, 6, 12, 24, 48, 1e9])


def one(wid):
    f = f"{D}/rows/{wid}.npz"
    if not os.path.exists(f) or wid not in G.index:
        return None
    g = P[P.id == wid]; z = np.load(f); gr = G.loc[wid]
    step = float(gr.step); ph = int(gr.ph5); on5 = float(gr.share5)
    acc = np.zeros((5, 2)); ph_acc = np.zeros((5, 5, 2))          # width class x (n, hits); width class x offset x (n, hits)
    for key, ya in zip(g.key, g.ya):
        if key + "_r" not in z:
            continue
        r = z[key + "_r"].astype(np.int64); w = z[key + "_w"]; hc = z[key + "_hc"].astype(bool)
        wc = np.searchsorted(WB, w, "right") - 1
        np.add.at(acc[:, 0], wc, 1); np.add.at(acc[:, 1], wc, hc)
        if step == 5.0 and on5 > 0.6:
            cy = np.floor(ya + 0.9 + 2.0 * r).astype(np.int64)          # the row pair covers image rows cy, cy+1 (approx.)
            off = (cy - ph) % 5
            np.add.at(ph_acc[:, :, 0], (wc, off), 1); np.add.at(ph_acc[:, :, 1], (wc, off), hc)
    return wid, step, acc, ph_acc


if __name__ == "__main__":
    wids = sorted(P.id.unique())
    with get_context("fork").Pool(8) as pool:
        res = [r for r in pool.map(one, wids, chunksize=4) if r is not None]
    cls = lambda s: "1" if s <= 1 else "2" if s <= 2 else "3-4" if s <= 4 else "5+"
    tot = {}
    PH = np.zeros((5, 5, 2))
    for wid, step, acc, pa in res:
        tot.setdefault(cls(step), np.zeros((5, 2))); tot[cls(step)] += acc; PH += pa
    lab = ["<6", "6-12", "12-24", "24-48", ">48"]
    print("row-centre hit rate by annotation step class (rows) x row width (cols); (million rows)")
    for c in ("1", "2", "3-4", "5+"):
        a = tot[c]; print(f"  step {c:4}: " + " | ".join(f"{lab[i]} {a[i,1]/max(1,a[i,0]):.4f} ({a[i,0]/1e6:.2f}M)" for i in range(5)) + f" | all {a[:,1].sum()/a[:,0].sum():.4f}")
    print("5-px-grid wells: hit rate by offset of the row from the annotation's vertex rows (offset 0 = vertex row)")
    for i in range(5):
        print(f"  width {lab[i]:6}: " + " | ".join(f"off {o}: {PH[i,o,1]/max(1,PH[i,o,0]):.4f}" for o in range(5)) + f" | rows {PH[i,:,0].sum()/1e6:.2f}M")
