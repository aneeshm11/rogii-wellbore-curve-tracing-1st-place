"""x09's 1,499 unseen wells as tokens (candidate = token): 98 features as normal scores + missing flags, query embedding, window / chain / well index, target, weight, fold -> pol/x09new.npz"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd
import stage2 as S
from lib import data
from scipy.special import ndtri
t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs"; F = list(S.FEATS); bad = set(open(f"{X}/misplaced.txt").read().split())
t = S.load_table(f"{R}/merged/x09/new"); t = t[~t.id.isin(bad)].sort_values(["id", "ya", "x_mean"], kind="stable").reset_index(drop=True); assert (t.gi >= 0).all()
E = np.zeros((len(t), 256), np.float16)
for w, g in t.groupby("id", sort=False):
    p = [q for q in (f"{R}/x09_s301/pred_fx0/emb/{w}.npy", f"{R}/x09_s301/pred_fx1/emb/{w}.npy") if os.path.exists(q)]; assert len(p) == 1, w; a = np.load(p[0]); E[g.index.values] = a[g.gi.values]
A = t[F].values.astype(np.float32); Z = np.zeros_like(A); rng = np.random.default_rng(0)
for j in range(A.shape[1]):
    v = A[:, j]; ok = np.isfinite(v)
    if ok.sum() < 10: continue
    q = np.unique(np.quantile(v[ok], np.linspace(0, 1, 1001))); r = np.interp(v[ok], q, np.linspace(0, 1, len(q))) if len(q) > 1 else np.full(ok.sum(), .5); Z[ok, j] = np.clip(ndtri(np.clip(r, 1e-3, 1 - 1e-3)), -3.1, 3.1)
miss = ~np.isfinite(A); mc = np.flatnonzero(miss.mean(0) > .005); lp = np.log(np.clip(t.prob.values, 1e-4, 1 - 1e-4) / (1 - np.clip(t.prob.values, 1e-4, 1 - 1e-4))).astype(np.float32)
Z = np.column_stack([Z, miss[:, mc].astype(np.float32), lp[:, None] / 3]); wells, wi = np.unique(t.id.values.astype(str), return_inverse=True); fold = np.random.default_rng(0).permutation(len(wells)) % 5
lab = (t.counted & t.paired.notna()).values; y = t.paired.fillna(0).astype(float).values.astype(np.float32); n = pd.Series(lab.astype(int)).groupby(wi).sum().reindex(range(len(wells))).fillna(0).values
H = t.ya.values // 1; win = t.groupby("id").ya.transform(lambda s: pd.factorize(s, sort=True)[0]).values
np.savez(f"{X}/pol/x09new.npz", Z=Z.astype(np.float32), E=E, well=wi.astype(np.int32), win=win.astype(np.int32), ch=t.ch.fillna(-1).values.astype(np.int32), y=y, lab=lab, n=n, fold=fold.astype(np.int8), wells=wells, xm=(t.x_mean.values / np.maximum(1, t.Wimg.values)).astype(np.float32))
t[["id", "ya", "k", "counted", "paired"]].to_parquet(f"{X}/pol/x09new_key.parquet"); pd.DataFrame(A, columns=F).to_parquet(f"{X}/pol/x09new_F.parquet"); c = np.bincount(wi); print(f"{len(t)} candidates, {len(wells)} wells, {Z.shape[1]} inputs, per well median {np.median(c):.0f}, 95 % {np.quantile(c, .95):.0f}, max {c.max()} | labelled {lab.mean():.3f}, positive {y[lab].mean():.3f} | embedding finite {np.isfinite(E.astype(np.float32)).all()} | {time.time() - t0:.0f}s")
