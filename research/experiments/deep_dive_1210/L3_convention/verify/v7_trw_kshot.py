"""VERIFY the blind spot of L3-F5/F7/F9 (unfamiliar k-shot effect 'unresolved', 19 b12 wells): the same not allowed
k-shot label features (L) and allowed first-stage voting (P) in the LEAVE-FAMILY-OUT regime, on the 1,059
training-well dumps of a01r@12k (1,059 wells, 952 in a W x mode family with >= 2 of these wells, 235 of them in
small families < 20 training wells; 285 bw / 243 pal). One fold assignment (GroupKFold(5) by W x mode) for every
variant; production LightGBM params; features = stage2.FEATS (+ 5 k-shot features, as in l3_kshot.py);
official metric on the a01r dumps; paired per well.
In LFO every reference of a well lies in the same fold as the well, so features are identical for train and test rows:
training rows use labels of other TRAINING wells of their family, test rows the labels of the other wells of their
(held-out) family = "hand-labelled k other wells of the family" (never the well's own labels).
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 OMP_WAIT_POLICY=PASSIVE LOG=... bash cpu.sh 8 v7_trw_kshot.py [variants] [thr]"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import get_context
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import stage2, l3lib
from lib import data

PRED = "/workspace/rogii/work/runs/a01r_s1024/pred_e12tr"
OUT = "/workspace/scratch/diag/L3_convention/verify/"
VARS = (sys.argv[1] if len(sys.argv) > 1 else "base,Lall,L3,Pall").split(",")
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
t0 = time.time()
b = pd.read_parquet(PRED + "/cands.parquet")
assert all(f in b.columns for f in FE)
lab = (b.counted & b.paired.notna()).values
tb = b[lab]
famof = l3lib.family_keys(b.id.unique()).fam0
fold = {}
for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id.map(famof))):
    for w in tb.iloc[te].id.unique(): fold[w] = f
b["fold"] = b.id.map(fold).fillna(-1).astype(int)
print(f"table {b.shape}, labelled rows {lab.sum()}, wells {b.id.nunique()}, with folds {len(fold)} | wells per fold {pd.Series(fold).value_counts().sort_index().tolist()} | "
      f"labelled rows per fold {tb.id.map(fold).value_counts().sort_index().tolist()} | ch<0 rows {int((b.ch < 0).sum())} | {time.time() - t0:.0f}s", flush=True)

# ---------------- chains, families, matches (as in l3_kshot.py) ----------------
c = l3lib.chain_table(b, score_cols=["prob"])
nwork = (b.ng_win.fillna(0) > 0).groupby([b.id, b.ch]).sum()
c["nwork"] = nwork.reindex(pd.MultiIndex.from_frame(c[["id", "ch"]])).values
c["yref"] = np.where(c.nwork > 0, c.npair / np.maximum(c.nwork, 1), np.nan)
fk = l3lib.family_keys(c.id.unique()); c["fam"] = c.id.map(fk.fam0)
fam_w = {f: sorted(w) for f, w in c.groupby("fam").id.unique().items() if len(w) >= 2}
pm = l3lib.pair_matches(c, "fam", "S3all", fam_w, b_mask=(c.n >= 2).values)
print(f"chains {len(c)} | families >= 2 wells: {len(fam_w)} ({sum(len(v) for v in fam_w.values())} wells) | match rows {len(pm)} | within thr {float((pm.d <= THR).mean()):.3f} | {time.time() - t0:.0f}s", flush=True)
key_c = {(i, ch): j for j, (i, ch) in enumerate(zip(c.id.values, c.ch.values))}
ci = np.array([key_c[(i, ch)] for i, ch in zip(b.id.values, b.ch.values)])
rng = np.random.default_rng(0)
order = {}
for f_, ws in fam_w.items():
    for A in ws:
        o = [B for B in ws if B != A]; rng.shuffle(o); order[A] = o
pm = pm[pm.d <= THR]
pm_by_A = {A: g for A, g in pm.groupby("A")}
idx_by_well = {w: np.flatnonzero(c.id.values == w) for w in c.id.unique()}
EXN = ["kx_rate", "kx_cov", "kx_best", "kx_bestd", "kx_n"]


def feats(kind, k):
    F = np.full((len(c), 5), np.nan)
    src = c.yref.values if kind == "L" else c.prob_m.values
    for A, o in order.items():
        refs = o if k == 0 else o[:k]
        ia_all = idx_by_well[A]
        F[ia_all, 1] = 0.0; F[ia_all, 4] = float(len(refs))
        g = pm_by_A.get(A)
        if g is None:
            continue
        g = g[g.B.isin(refs)]
        v = src[g.ib.values]; ok = np.isfinite(v)
        g = g[ok].assign(v=v[ok])
        if len(g) == 0:
            continue
        gi = g.sort_values("d").groupby("ia")
        agg = gi.agg(rate=("v", "mean"), n=("v", "size"), best=("v", "first"), bestd=("d", "first"))
        ia = agg.index.values
        F[ia, 0] = agg.rate.values; F[ia, 1] = agg.n.values / max(1, len(refs)); F[ia, 2] = agg.best.values; F[ia, 3] = agg.bestd.values
    return pd.DataFrame(F[ci], columns=EXN, index=b.index)


res = b[["id", "ya", "k"]].copy()
y = b.paired.values
for v in VARS:
    t1 = time.time()
    if v == "base":
        X = b[FE]; fe = FE
    else:
        kind = v[0]; k = 0 if v[1:] == "all" else int(v[1:])
        Fx = feats(kind, k); X = pd.concat([b[FE], Fx], axis=1); fe = FE + EXN
        has = np.isfinite(Fx.kx_rate.values) & lab
        if has.sum() > 100:
            print(f"   [{v}] labelled rows with a k-shot rate {int(has.sum())} ({has.sum() / lab.sum():.3f}) | AUC of kx_rate alone on them {roc_auc_score(y[has], Fx.kx_rate.values[has]):.4f}", flush=True)
    col = np.full(len(b), np.nan)
    for f in range(5):
        mtr = (b.fold.values != f) & (b.fold.values >= 0) & lab
        mdl = lgb.LGBMClassifier(**P2).fit(X.loc[mtr, fe], y[mtr])
        m = (b.fold.values == f) | ((b.fold.values < 0) & (f == 0))
        col[m] = mdl.predict_proba(X.loc[m, fe])[:, 1]
        if f == 0 and v != "base":
            imp = pd.Series(mdl.booster_.feature_importance("gain"), index=fe); imp = imp / imp.sum()
            print(f"   [{v}] fold 0 gain share of new features: " + " ".join(f"{n}:{imp[n]:.4f}" for n in EXN) + f" (sum {imp[EXN].sum():.4f})", flush=True)
    res[v] = col
    print(f"[{v}] AUC {roc_auc_score(y[lab], col[lab]):.5f} logloss {log_loss(y[lab], np.clip(col[lab], 1e-4, 1 - 1e-4)):.5f} | {time.time() - t1:.0f}s", flush=True)
    res.to_parquet(OUT + "v7_trw_scores.parquet")
res["orc_all"] = np.where(lab, np.where(y == 1, 0.99, 0.01), res["base"].values)
res.to_parquet(OUT + "v7_trw_scores.parquet")
print(f"fits done | {time.time() - t0:.0f}s", flush=True)

# ---------------- official metric ----------------
wells = data.wells_table(); mode = wells.set_index("id")["mode"]
parts = wells.set_index("id").loc[sorted(res.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
pool = get_context("fork").Pool(8)
PW = {}
for v in VARS + ["orc_all"]:
    dd = res[["id", "ya", "k", v]].copy(); dd[v] = dd[v].fillna(0.0)
    mean, pw = stage2.score_with(PRED, dd, v, 0.35, sol, pool=pool)
    s = pd.Series(pw).dropna(); PW[v] = s
    by = s.groupby(mode.loc[s.index]).mean()
    rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    print(f"[metric {v}] mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index) + f" | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
pd.DataFrame(PW).to_parquet(OUT + "v7_trw_perwell.parquet")
print(f"done {time.time() - t0:.0f}s")
