"""LEAVE-FAMILY-OUT version (folds grouped by W x mode). Steps 2-3 of lens L3 on the d10 table (best single model; clean first-stage prob, production second stage = s2).
ONE fold assignment for every variant (5-fold GroupKFold over the counted, labelled rows of the d10 table, exactly as
in /workspace/scratch/geo/seam_ctrl.py; this reproduces the production s2 bit for bit).

Variants (each = production LightGBM on stage2.FEATS + extra features, refitted per fold):
  base            : no extra features (must equal s2)
  L{k}            : NOT ALLOWED k-shot: traced share of the matched chains in k other LABELLED wells of the family
  V{k}            : ALLOWED analogue: second-stage score of the matched chains in the same k other wells, from a model
                    that never saw the target well's labels nor the reference well's labels ("pairwise-excluded" fits:
                    for target fold fA and reference fold fB the score of the reference comes from a fit on the folds
                    outside {fA, fB}); no label of any held-out well enters the feature.
  P{k}            : ALLOWED, label-free first-stage score (prob) of the matched chains (voting of the raw class head).
References for the target well A: a fixed random order of the other wells of its family (W x mode); its first k.
Training rows of the fit for test fold f never use a reference well of fold f (no test label in training features).
Matching: nearest chain of the reference well among its chains with >= 2 windows, signature S3all, distance <= THR.
  bash cpu.sh 8 l3_kshot.py <variants comma list> [thr] [tag]"""
import os, sys, time, json
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import stage2, l3lib

OUT = "/workspace/scratch/diag/L3_convention/"
R = "/workspace/rogii/work/runs/merged/"
VARS = sys.argv[1].split(","); THR = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5; TAG = sys.argv[3] if len(sys.argv) > 3 else "k"
SIG = os.environ.get("L3_SIG", "S3all"); SEED = int(os.environ.get("L3_SEED", "0"))
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
t0 = time.time()
b = stage2.load_table(R + "s13s_d10/val"); tb = b[b.counted & b.paired.notna()].reset_index(drop=True)
fold = {}
# LEAVE-FAMILY-OUT design: folds grouped by family (W x mode), so the second stage never sees the target well's family;
# every variant of this script shares this assignment (a separate controlled experiment with its own baseline).
famof = l3lib.family_keys(tb.id.unique()).fam0
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id.map(famof))):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
b["fold"] = b.id.map(fold).fillna(-1).astype(int)
s2t = pd.read_parquet(R + "s13s_d10/val/cands_s2.parquet", columns=["id", "ya", "k", "s2"]).set_index(["id", "ya", "k"]).s2
b["s2"] = s2t.reindex(pd.MultiIndex.from_frame(b[["id", "ya", "k"]])).values; assert b.s2.notna().all()
print(f"table {b.shape}, wells with folds {len(fold)} | {time.time() - t0:.0f}s", flush=True)

# ---------------- chains, families, matches ----------------
c = l3lib.chain_table(b, score_cols=["prob", "s2"])
nwork = (b.ng_win.fillna(0) > 0).groupby([b.id, b.ch]).sum()     # windows of the chain at depths where the annotator worked
c["nwork"] = nwork.reindex(pd.MultiIndex.from_frame(c[["id", "ch"]])).values
c["yref"] = np.where(c.nwork > 0, c.npair / np.maximum(c.nwork, 1), np.nan)   # traced share where the annotator of that well worked (labels!)
fk = l3lib.family_keys(c.id.unique()); c["fam"] = c.id.map(fk.fam0)
fam_w = {f: sorted(w) for f, w in c.groupby("fam").id.unique().items() if len(w) >= 2}
ref_ok = (c.n >= 2).values                             # references: chains of >= 2 windows (no fragments)
pm = l3lib.pair_matches(c, "fam", SIG, fam_w, b_mask=ref_ok)
print(f"families >= 2 wells: {len(fam_w)} ({sum(len(v) for v in fam_w.values())} wells) | ordered pairs {pm.groupby(['A', 'B']).ngroups} | match rows {len(pm)} | within thr {float((pm.d <= THR).mean()):.3f} | {time.time() - t0:.0f}s", flush=True)
key_c = {(i, ch): j for j, (i, ch) in enumerate(zip(c.id.values, c.ch.values))}
b["ci"] = [key_c[(i, ch)] for i, ch in zip(b.id.values, b.ch.values)]

# fixed random order of the reference wells of every target well
rng = np.random.default_rng(SEED)
order = {}
for f_, ws in fam_w.items():
    for A in ws:
        o = [B for B in ws if B != A]; rng.shuffle(o); order[A] = o

# ---------------- second-stage scores that never saw the target's nor the reference's labels ----------------
need_pair = any(v.startswith("V") for v in VARS)
sc_pair = {}            # (fA, fB) -> Series over chain index: chain-mean score of the reference chains of wells in fold fB
b["s_lfo"] = np.nan
for fa in range(5):                                  # baseline of THIS fold design (never saw the family)
    x = tb[tb.id.map(fold) != fa]; mdl = lgb.LGBMClassifier(**P2).fit(x[FE], x.paired)
    mf = (b.fold == fa).values; b.loc[mf, "s_lfo"] = mdl.predict_proba(b.loc[mf, FE])[:, 1]
    print(f"  leave-family-out baseline fold {fa} | {time.time() - t0:.0f}s", flush=True)
if need_pair:
    for fa in range(5):
        mf = (b.fold == fa).values
        sc_pair[(fa, fa)] = b.s_lfo[mf].groupby(b.ci[mf]).mean()
        for fb in []:
            ex = {fa, fb}
            tr_ids = {w for w, ff in fold.items() if ff not in ex}
            x = tb[tb.id.isin(tr_ids)]
            mdl = lgb.LGBMClassifier(**P2).fit(x[FE], x.paired)
            m = b.fold.isin(list(ex))
            s = pd.Series(mdl.predict_proba(b.loc[m, FE])[:, 1], index=b.index[m])
            cm = s.groupby(b.loc[m, "ci"]).mean()
            sc_pair[(fa, fb)] = cm; sc_pair[(fb, fa)] = cm
            print(f"  pairwise-excluded fit {sorted(ex)} done | {time.time() - t0:.0f}s", flush=True)
prob_chain = c.prob_m.values


def feats_for(A, refs, kind, fA):
    """Per chain of A: (rate, cover, best, bestd, n_ref). kind L = labels, V = pairwise-excluded 2nd-stage, P = first-stage prob."""
    ia_all = np.flatnonzero(c.id.values == A)
    res = {ia: [] for ia in ia_all}
    if refs:
        g = pm_by_A.get(A)
        if g is not None:
            g = g[g.B.isin(refs) & (g.d <= THR)]
            for ia, ib, d, B in zip(g.ia.values, g.ib.values, g.d.values, g.B.values):
                if kind == "L":
                    v = c.yref.values[ib]
                elif kind == "P":
                    v = prob_chain[ib]
                else:
                    v = sc_pair[(fA, fold.get(B, -1))].get(ib, np.nan)
                if v == v:
                    res[ia].append((v, d))
    out = {}
    for ia, lst in res.items():
        if lst:
            v = np.array([x[0] for x in lst]); d = np.array([x[1] for x in lst]); j = int(d.argmin())
            out[ia] = (float(np.nanmean(v)), len(lst) / max(1, len(refs)), float(v[j]), float(d[j]), float(len(refs)))
        else:
            out[ia] = (np.nan, 0.0 if refs else np.nan, np.nan, np.nan, float(len(refs)))
    return out


pm_by_A = {A: g for A, g in pm.groupby("A")}
EXN = ["kx_rate", "kx_cov", "kx_best", "kx_bestd", "kx_n"]


def add_feats(kind, k, f_test):
    """Feature frame (aligned to b) for the fit whose test fold is f_test."""
    F = np.full((len(c), 5), np.nan)
    for A in c.id.unique():
        fA = fold.get(A, -1)
        if A not in order:
            continue
        pool = order[A] if fA == f_test else [B for B in order[A] if fold.get(B, -1) != f_test]
        refs = pool if k == 0 else pool[:k]
        for ia, v in feats_for(A, refs, kind, fA).items():
            F[ia] = v
    return pd.DataFrame(F[b.ci.values], columns=EXN, index=b.index)


res = b[["id", "ya", "k", "s2", "s_lfo"]].copy()
for v in VARS:
    t1 = time.time()
    kind = v[0] if v != "base" else None
    k = 0 if (v != "base" and v[1:] == "all") else (int(v[1:]) if v != "base" else None)
    col = np.full(len(b), np.nan)
    for f in range(5):
        tr_ids = {w for w, ff in fold.items() if ff != f}; te_ids = {w for w, ff in fold.items() if ff == f}
        if kind is None:
            X = b[FE]; fe = FE
        else:
            X = pd.concat([b[FE], add_feats(kind, k, f)], axis=1); fe = FE + EXN
        mtr = b.id.isin(tr_ids) & b.counted & b.paired.notna()
        mdl = lgb.LGBMClassifier(**P2).fit(X.loc[mtr, fe], b.loc[mtr, "paired"])
        m = b.id.isin(te_ids) | (~b.id.isin(fold.keys()) & (f == 0))
        col[m.values] = mdl.predict_proba(X.loc[m, fe])[:, 1]
        print(f"   [{v}] fold {f} fitted | {time.time() - t1:.0f}s", flush=True)
        if f == 0 and kind is not None:
            imp = pd.Series(mdl.booster_.feature_importance("gain"), index=fe); imp = imp / imp.sum()
            print(f"   [{v}] fold 0 gain share of the new features: " + " ".join(f"{n}:{imp[n]:.4f}" for n in EXN) + f" | rank of kx_rate {int((imp > imp['kx_rate']).sum()) + 1}/{len(fe)}", flush=True)
    res[f"{TAG}_{v}"] = col
    from sklearn.metrics import roc_auc_score, log_loss
    lm = (b.counted & b.paired.notna()).values
    print(f"[{v}] AUC {roc_auc_score(b.paired[lm], col[lm]):.5f} logloss {log_loss(b.paired[lm], np.clip(col[lm], 1e-4, 1 - 1e-4)):.5f} | "
          f"s_lfo: AUC {roc_auc_score(b.paired[lm], b.s_lfo[lm]):.5f} logloss {log_loss(b.paired[lm], np.clip(b.s_lfo[lm], 1e-4, 1 - 1e-4)):.5f} | "
          f"max |diff to s2| {np.nanmax(np.abs(col - b.s2.values)):.2e} | {time.time() - t1:.0f}s", flush=True)
    res.to_parquet(OUT + f"kshot_lfo_{TAG}.parquet")
print(f"written {OUT}kshot_lfo_{TAG}.parquet | {time.time() - t0:.0f}s")
