import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, imio, infer
import stage2
wid = sys.argv[1]; PRED = "/workspace/rogii/work/runs/merged/s13s_d10/val"
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", "s2"]); g = T[T.id == wid]
gt, zone = imio.load_ann(wid)
def split(c):
    parts, cur = [], []
    for p in c:
        if p is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else: cur.append(p)
    if len(cur) >= 2: parts.append(cur)
    return parts
def run():
    pc = stage2.well_curves(PRED, wid, g, "s2", 0.35); pc = json.loads(mt.curves_to_json(pc)); pc = [[np.asarray(p, float) for p in split(c)] for c in pc]
    return {int(d["ya"]): d for d in mt.well_detail(gt, pc, zone)}, len(pc)
a, na = run()
stage2.DEC["cut_file"] = "/workspace/scratch/geo/seam_cuts_oracle.parquet"; stage2.DEC["cut_min"] = 0.5
cuts = stage2._cuts_of(wid); print("cuts for the well:", len(cuts) if cuts else 0, (cuts or [])[:4])
b, nb = run()
print("curve objects in the submission:", na, "->", nb)
ev = pd.read_parquet("/workspace/scratch/geo/seam_events_p.parquet"); ev = ev[(ev.id == wid) & (ev.label == 1)]
for ya in sorted(ev.ya.unique())[:6]:
    x, y = a.get(int(ya)), b.get(int(ya))
    if x is None or y is None: print(ya, "window not scored"); continue
    print(f"window {ya}: seam events {int((ev.ya == ya).sum())} | before: score {x['score']:.3f} n_g {x['n_g']} n_p {x['n_p']} pairs {x['pairs']} missed {x['missed']} spurious {x['spurious']} | after: score {y['score']:.3f} n_p {y['n_p']} pairs {y['pairs']} missed {y['missed']} spurious {y['spurious']}")
sa = np.mean([d["score"] for d in a.values()]); sb = np.mean([d["score"] for d in b.values()]); print(f"well score {sa:.4f} -> {sb:.4f}")
