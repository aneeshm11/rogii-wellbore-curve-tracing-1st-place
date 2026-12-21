"""settings for the LARGE keep/drop model: x09's four unseen batches (b09-b12), each scored by a model of the other three (~1,400 wells).   s2big.py <shard i/n>
log loss / AUC with wells weighted equally, over all wells and at the test's mix of scan types; predictions -> fx/s2big/<name>.parquet"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); F = list(S.FEATS); w = data.wells_table().set_index("id"); TM = data.test_table()["mode"].value_counts(normalize=True)
B = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
C = {"base": {}, "col 0.3": {"colsample_bytree": 0.3}, "type weights": {"_t": 1.0}, "col 0.3, 1500 trees": {"colsample_bytree": 0.3, "n_estimators": 1500}, "63 leaves": {"num_leaves": 63}, "type weights sqrt": {"_t": 0.5}, "wells sqrt": {"_w": 0.5}, "400 trees": {"n_estimators": 400}, "wells sqrt, type sqrt, col 0.3": {"_w": 0.5, "_t": 0.5, "colsample_bytree": 0.3}, "15 leaves 1000": {"num_leaves": 15, "n_estimators": 1000}, "col 0.3, min 300": {"colsample_bytree": 0.3, "min_child_samples": 300}, "col 0.3, 63 leaves, min 300": {"colsample_bytree": 0.3, "num_leaves": 63, "min_child_samples": 300}}
if __name__ == "__main__":
    i, n = map(int, sys.argv[1].split("/")); t0 = time.time(); os.makedirs(f"{X}/s2big", exist_ok=True); D = pd.concat([S.load_table(f"{R}/x09/val"), S.load_table(f"{R}/x09/new")], ignore_index=True); D = D[D.counted & D.paired.notna() & ~D.id.isin(bad)].reset_index(drop=True); Z = D[F].astype(np.float32); y = D.paired.astype(int).values; pt = D.id.map(w.part).values; md = D.id.map(w["mode"]).values
    nc = D.id.map(D.groupby("id").size()).values; wt = 1 / nc; nm = pd.Series(md).groupby(D.id.values).first().value_counts(); wm = wt * np.array([TM.get(a, 0) / nm[a] for a in md]); tw = np.array([TM.get(a, 0.005) / (nm[a] / nm.sum()) for a in md]); print("loaded", round(time.time() - t0), "type weights", {a: round(float(TM.get(a, 0) / (nm[a] / nm.sum())), 2) for a in nm.index}, flush=True)
    for nm_, c in list(C.items())[i::n]:
        c = dict(c); ww = c.pop("_w", 0.); tt = c.pop("_t", 0.); p = np.zeros(len(D)); sw = wt ** ww * tw ** tt; sw = sw / sw.mean()
        for b in ("b09", "b10", "b11", "b12"): a = pt != b; m = lgb.LGBMClassifier(**{**B, **c, "random_state": 0}).fit(Z[a], y[a], sample_weight=sw[a]); p[~a] = m.predict_proba(Z[~a])[:, 1]
        p = np.clip(p, 1e-4, 1 - 1e-4); D[["id", "ya", "k"]].assign(s2=p.astype(np.float32)).to_parquet(f"{X}/s2big/{nm_.replace(' ', '_').replace(',', '')}.parquet"); f = lambda k, v: (round(float(log_loss(y[k], p[k], sample_weight=v[k])), 4), round(float(roc_auc_score(y[k], p[k], sample_weight=v[k])), 4)); al = np.ones(len(D), bool)
        print(f"{nm_:32s} all {f(al, wt)} | test mix {f(al, wm)} | " + " ".join(f"{a} {f(md == a, wt)}" for a in ("bw", "pal", "rgb", "rgba")) + f" | {time.time() - t0:.0f}s", flush=True)
