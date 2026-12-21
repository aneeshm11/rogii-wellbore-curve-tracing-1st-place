"""settings of the keep/drop model judged where they matter: fitted on x09's b12 candidates (411 wells), scored on x09's candidates of b09-b11 (1,474 unseen wells).   s2hp.py <shard i/n>
prints log loss and AUC with wells weighted equally, also re-weighted to the test's mix of scan types"""
import sys, os, time, json; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); F = list(S.FEATS); w = data.wells_table().set_index("id"); TM = data.test_table()["mode"].value_counts(normalize=True)
use = lambda d, cl=True: d[d.counted & d.paired.notna() & (~d.id.isin(bad) if cl else True)]
WELL = [c for c in F if c.startswith(("trk_", "cl_", "cc_", "wl_"))] + ["Wimg", "mode_id", "n_cand"]; CL = [c for c in F if c.startswith("cl_")]; CC = [c for c in F if c.startswith(("cc_", "wl_"))]; COLR = ["c_r", "c_g", "c_b", "c_sat", "c_dark", "ink_frac", "c_std", "cl_sat", "cl_ink"]; POS = ["x_mean", "x_min", "x_max", "ypos", "row0", "row1", "Wimg"]
B = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
C = {"base": {}, "with the 4 misplaced wells": {"_clean": 0}, "400 trees": {"n_estimators": 400}, "250 trees": {"n_estimators": 250}, "15 leaves 400": {"num_leaves": 15, "n_estimators": 400}, "7 leaves 500": {"num_leaves": 7, "n_estimators": 500}, "min 300": {"min_child_samples": 300}, "min 1000": {"min_child_samples": 1000},
     "min 1000, 400 trees": {"min_child_samples": 1000, "n_estimators": 400}, "lambda 50": {"reg_lambda": 50.0}, "columns 0.3": {"colsample_bytree": 0.3}, "columns 0.15": {"colsample_bytree": 0.15}, "extra trees": {"extra_trees": True}, "wells equal": {"_w": 1.0}, "wells sqrt": {"_w": 0.5}, "wells sqrt, min 300, col 0.3": {"_w": 0.5, "min_child_samples": 300, "colsample_bytree": 0.3},
     "no well-level": {"_drop": WELL}, "no cl_": {"_drop": CL}, "no cc_/wl_": {"_drop": CC}, "no colour": {"_drop": COLR}, "no position": {"_drop": POS}, "no trk_": {"_drop": [c for c in F if c.startswith("trk_")]}, "no zone head": {"_drop": [c for c in F if c.startswith(("zw_", "zl_"))]},
     "5 seeds": {"_s": 5}, "bag wells 8": {"_bag": 8}, "bag wells 8, min 300, col 0.3": {"_bag": 8, "min_child_samples": 300, "colsample_bytree": 0.3}, "bag wells 8, col 0.3, 400": {"_bag": 8, "colsample_bytree": 0.3, "n_estimators": 400}}
if __name__ == "__main__":
    i, n = map(int, sys.argv[1].split("/")); t0 = time.time(); V = S.load_table(f"{R}/x09/val"); E = use(S.load_table(f"{R}/x09/new")); y = E.paired.astype(int).values; wt = (1 / E.id.map(E.groupby("id").size())).values; md = E.id.map(w["mode"]).values; nm = pd.Series(md).groupby(E.id.values).first().value_counts(); wm = wt * np.array([TM.get(a, 0) / nm[a] for a in md]); pt = E.id.map(w.part).values; XE = E[F]; print("loaded", round(time.time() - t0), flush=True)
    for nm_, c in list(C.items())[i::n]:
        c = dict(c); cl = c.pop("_clean", 1); ww = c.pop("_w", 0.); dr = set(c.pop("_drop", [])); ns = c.pop("_s", 1); bag = c.pop("_bag", 0); P = {**B, **c}; f = [a for a in F if a not in dr]; q = use(V, cl); nc = q.id.map(q.groupby("id").size()).values; sw = (1.0 / nc) ** ww; sw = sw / sw.mean(); pr = []; ids = np.array(sorted(q.id.unique()))
        for s in range(max(ns, bag)):
            if bag: r_ = np.random.default_rng(s); cnt = pd.Series(r_.choice(ids, len(ids))).value_counts(); m_ = q.id.map(cnt).fillna(0).values; k_ = m_ > 0; mdl = lgb.LGBMClassifier(**{**P, "random_state": s, "n_estimators": P["n_estimators"]}).fit(q[f][k_], q.paired.astype(int)[k_], sample_weight=(sw * m_)[k_])
            else: mdl = lgb.LGBMClassifier(**{**P, "random_state": s}).fit(q[f], q.paired.astype(int), sample_weight=sw)
            pr.append(mdl.predict_proba(XE[f])[:, 1])
        p = np.clip(np.mean(pr, 0), 1e-4, 1 - 1e-4); np.save(f"{X}/s2hp/{nm_.replace(' ', '_').replace('/', '-').replace(',', '')}.npy", p.astype(np.float32)) if os.makedirs(f"{X}/s2hp", exist_ok=True) is None else None
        print(f"{nm_:32s} log loss {log_loss(y, p, sample_weight=wt):.4f} | test mix {log_loss(y, p, sample_weight=wm):.4f} | AUC {roc_auc_score(y, p, sample_weight=wt):.4f} | by batch {[round(float(log_loss(y[pt == b], p[pt == b], sample_weight=wt[pt == b])), 4) for b in ('b09', 'b10', 'b11')]} | by type { {a: round(float(log_loss(y[md == a], p[md == a], sample_weight=wt[md == a])), 4) for a in ('bw', 'pal', 'rgb', 'rgba')} } | {time.time() - t0:.0f}s", flush=True)
