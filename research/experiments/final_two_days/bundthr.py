"""official score on the unseen wells with another keep threshold for dense bundles (>= NB candidates with f >= 0.25 in one track of the window) of given scan types.   bundthr.py"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd
import stage2 as S
from multiprocessing import get_context
from lib import data
if __name__ == "__main__":
    t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; w = data.wells_table().set_index("id"); bad = set(open(f"{X}/misplaced.txt").read().split()); K = ["id", "ya", "k"]; G = {"x06": ("b06", "b07", "b08"), "x09": ("b09", "b10", "b11")}; out = {}; NB = int(os.environ.get("NB", 6)); SEL = os.environ.get("SEL", "palbw")
    for m, ps in G.items():
        e = pd.read_parquet(f"{X}/emux/{m}.parquet")[K + ["mix75"]]; e = e.merge(pd.read_parquet(f"{R}/{m}/new/cands.parquet", columns=K + ["trk"]), on=K, how="left"); md = e.id.map(w["mode"]); W = e.id.map(w.W); e["b"] = (e.mix75 >= .25).groupby([e.id, e.ya, e.trk]).transform("sum"); s = {"palbw": md.isin(["pal", "bw"]), "rgbn": (md == "rgb") & (W <= 1100), "rgbw": (md == "rgb") & (W > 1100), "all": md.notna()}[SEL] & (e.b >= NB); ids = sorted(set(e.id[s]) - bad); q = e[e.id.isin(ids)].copy(); s = s[q.index]
        sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{b}.csv", dtype={"id": str}) for b in ps], ignore_index=True)
        with get_context("fork").Pool(8) as pool:
            for t in [float(v) for v in os.environ.get("TS", "0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7").split(",")]:
                q["s2"] = np.where(s, np.where(q.mix75 >= t, np.maximum(q.mix75, .351), np.minimum(q.mix75, .349)), q.mix75); mean, pw = S.score_with(f"{R}/{m}/new", q, "s2", .35, sol[sol.id.isin(ids)], pool=pool); out.setdefault(t, {}).update({k: v for k, v in pw.items() if k in set(ids)})
        print(m, len(ids), "wells", f"{time.time() - t0:.0f}s", flush=True)
    b = pd.Series(out[.35]); md = b.index.map(w["mode"])
    for t, v in out.items(): d = 100 * (pd.Series(v) - b); print(f"{SEL} NB {NB} threshold {t:.2f}: {pd.Series(v).mean():.4f} | {d.mean():+.3f} +- {d.std() / len(d) ** .5:.3f} | better {int((d > .05).sum())} worse {int((d < -.05).sum())} | " + " ".join(f"{a} {d[md == a].mean():+.2f} (n {int((md == a).sum())})" for a in sorted(set(md))), flush=True)
