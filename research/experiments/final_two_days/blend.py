"""own keep/drop model M of every production member against the large x09 model B at the same candidates, and their averages in log-odds (b12, out of fold, wells weighted equally)"""
import numpy as np, pandas as pd, sys
from sklearn.metrics import roc_auc_score, log_loss
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); MEM = {"d10t": "s28s_d10tr53f", "d10x": "s52s_d10xr53f", "d11h": "s27s_d11h", "d12t": "s28s_d12t", "g31t": "s28s_g31t", "e22t": "s28s_e22t"}
sg = lambda z: 1 / (1 + np.exp(-z)); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
for m, d in MEM.items():
    r = pd.read_parquet(f"{X}/s2delta/{m}.parquet"); r["prod"] = r["prod"].fillna(0.0); out = {}
    for w in (0, 25, 50, 75, 100): r[f"c{w}"] = sg((1 - w / 100) * lg(r["prod"]) + w / 100 * r.b)      # share of the large model
    r["a0"] = sg(r.a); e = r[r.counted & r.paired.notna() & ~r.id.isin(bad)]; y = e.paired.astype(int); wt = 1 / e.id.map(e.groupby("id").size())
    f = lambda c: (round(float(log_loss(y, np.clip(e[c], 1e-4, 1 - 1e-4), sample_weight=wt)), 4), round(float(roc_auc_score(y, e[c], sample_weight=wt)), 4))
    print(m, "| share of the large model 0 / 25 / 50 / 75 / 100 %:", [f(f"c{w}") for w in (0, 25, 50, 75, 100)], "| small x09 model (b12 only):", f("a0"))
    q = pd.read_parquet(f"{R}/{d}/val/cands_s2d.parquet"); q = q.merge(r[["id", "ya", "k"] + [f"c{w}" for w in (0, 25, 50, 75, 100)]], on=["id", "ya", "k"], how="left", validate="1:1"); assert q.c50.notna().all(); q.to_parquet(f"{R}/{d}/val/cands_s2d.parquet")
