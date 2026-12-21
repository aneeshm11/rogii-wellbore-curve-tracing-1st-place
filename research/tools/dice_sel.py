"""CPU: keep/drop by maximising the expected window score instead of a fixed threshold.
A window's score is the Dice coefficient between the kept set and the annotated set (weighted by F), so the best cut
depends on how certain the other candidates of the window are.   bash cpu.sh 8 tools/dice_sel.py <pred_dir> [table] [col]
Calibrated probabilities (isotonic, cross-fitted by well) -> per window Monte-Carlo E[score | keep the k most likely]
-> k*.  Compared with the fixed threshold on the same per-well basis (official metric)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

pred = sys.argv[1]; tab = sys.argv[2] if len(sys.argv) > 2 else f"{pred}/cands_s2.parquet"; col = sys.argv[3] if len(sys.argv) > 3 else "s2"
t0 = time.time(); d = pd.read_parquet(tab)
k = (d.counted & d.paired.notna()).values
d["pc"] = np.nan
ids = d.id.values
for a, b in GroupKFold(5).split(d[k], d.paired[k], d.id[k]):
    tr = d[k].iloc[a]; te_ids = set(d[k].iloc[b].id)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(tr[col].values, tr.paired.values)
    m = d.id.isin(te_ids).values; d.loc[m, "pc"] = iso.predict(d.loc[m, col].values)
d["pc"] = d.pc.fillna(d[col])
Fw = 0.95; NS = 400; rng = np.random.default_rng(0)

def choose(p, lam):
    """p sorted descending -> number to keep that maximises E[score]; lam = expected annotated curves without a candidate."""
    n = len(p)
    A = rng.random((NS, n)) < p[None, :]                       # annotated or not
    U = rng.poisson(lam, NS) if lam > 0 else np.zeros(NS, int)
    tot = A.sum(1) + U
    ctp = np.concatenate([np.zeros((NS, 1)), np.cumsum(A, 1)], 1)       # TP if the first k are kept
    ks = np.arange(n + 1)[None, :]
    fp = ks - ctp; fn = tot[:, None] - ctp
    den = ctp + 0.5 * fp + 0.5 * fn
    S = np.where(den > 0, Fw * ctp / np.maximum(den, 1e-9), 0.0) * (tot[:, None] > 0)   # unscored windows count nothing
    return int(np.argmax(S.mean(0)))

variants = {"dice": dict(lam=0.0, zmin=0.5), "dice_u": dict(lam=0.08, zmin=0.5), "dice_all": dict(lam=0.0, zmin=0.0)}
for name, v in variants.items():
    sel = np.zeros(len(d))
    zf = d.zfrac.values if "zfrac" in d else np.ones(len(d)); pc = d.pc.values
    for (wid, ya), ix in d.groupby(["id", "ya"]).indices.items():
        ix = np.asarray(ix); inz = zf[ix] >= v["zmin"]
        out = ix[~inz]; sel[out] = (pc[out] >= 0.42).astype(float)                    # beside the predicted zone: plain cut
        s = ix[inz]
        if len(s) == 0: continue
        o = np.argsort(-pc[s]); kk = choose(pc[s][o], v["lam"]); sel[s[o[:kk]]] = 1.0
    d[name] = sel
    print(f"{name}: kept {int(sel.sum())} | fixed cut at calibrated 0.42 keeps {int((pc >= 0.42).sum())} | decisions that differ: {int((sel != (pc >= 0.42)).sum())} ({time.time() - t0:.0f}s)", flush=True)
wells = data.wells_table(); mode = wells.set_index("id")["mode"]; P = data.TEST_MODE_P
parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
pool = get_context("fork").Pool(8)
def rew(s):
    by = s.groupby(mode.loc[s.index]).mean(); return sum(P[q] * by[q] for q in by.index) / sum(P[q] for q in by.index)
res = {}
for c, tau in ((col, 0.35), ("pc", 0.42), ("pc", 0.5), ("dice", 0.5), ("dice_u", 0.5), ("dice_all", 0.5)):
    mean, pw = stage2.score_with(pred, d, c, tau, sol, pool=pool); s = pd.Series(pw).dropna(); res[(c, tau)] = s
    df = s - res[(col, 0.35)]
    print(f"[{c} tau={tau}] mean {mean:.4f} | reweighted {rew(s):.4f} | vs fixed threshold: {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f} (better {int((df > 0.002).sum())}, worse {int((df < -0.002).sum())})", flush=True)
pool.close(); pool.join(); print(f"DICESEL FINISHED {time.time() - t0:.0f}s")
