"""Row-centre and production-stroke hit rates of paired candidates by scan mode x row width (stroke-free j256 frame, b12),
and the same restricted to rows that pass the production guards (>= 16 rows from the ends)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from multiprocessing import get_context
from lib import data
D = "/workspace/scratch/fx/rd"
P = pd.read_parquet(f"{D}/pairs.parquet"); P["key"] = P.ya.astype(str) + "_" + P.k.astype(str)
MODE = data.wells_table().set_index("id")["mode"].to_dict()
WB = np.array([0, 3, 6, 12, 24, 48, 1e9]); LAB = ["<=3", "3-6", "6-12", "12-24", "24-48", ">48"]


def one(wid):
    f = f"{D}/rows/{wid}.npz"
    if not os.path.exists(f):
        return None
    g = P[P.id == wid]; z = np.load(f); acc = np.zeros((6, 6))     # width class x (n, centre hits, stroke pts in zone, stroke hits, n guarded, guarded stroke hit share sum)
    for key in g.key:
        if key + "_r" not in z:
            continue
        w = z[key + "_w"]; hc = z[key + "_hc"].astype(bool); hs = z[key + "_hs"]; hz = z[key + "_hz"]; d = z[key + "_d"]
        wc = np.searchsorted(WB, w, "right") - 1
        np.add.at(acc[:, 0], wc, 1); np.add.at(acc[:, 1], wc, hc); np.add.at(acc[:, 2], wc, hz); np.add.at(acc[:, 3], wc, hs)
        gd = (d >= 16) & (hz > 0)
        np.add.at(acc[:, 4], wc[gd], 1); np.add.at(acc[:, 5], wc[gd], hs[gd] / hz[gd])
    return MODE.get(wid, "?"), acc


if __name__ == "__main__":
    with get_context("fork").Pool(4) as pool:
        res = [r for r in pool.map(one, sorted(P.id.unique()), chunksize=4) if r is not None]
    tot = {}
    for m, a in res:
        tot[m] = tot.get(m, 0) + a
    for m in ("bw", "pal", "rgb", "rgba"):
        a = tot[m]
        print(f"{m:5} centre hit  " + " | ".join(f"{LAB[i]} {a[i,1]/max(1,a[i,0]):.4f} ({a[i,0]/1e6:.2f}M)" for i in range(6)))
        print(f"{'':5} stroke hit  " + " | ".join(f"{LAB[i]} {a[i,3]/max(1,a[i,2]):.4f}" for i in range(6)) + "   (production stroke points, all rows)")
        print(f"{'':5} guarded     " + " | ".join(f"{LAB[i]} {a[i,5]/max(1,a[i,4]):.4f} ({a[i,4]/1e6:.2f}M)" for i in range(6)) + "   (>= 16 rows from the ends)")
