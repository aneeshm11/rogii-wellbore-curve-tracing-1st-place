"""AUC / log loss (wells equal; at the test's type mix; by type) of the fold predictions and of averages in log-odds.   ev.py g ge nfe g+nfe ..."""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "/workspace/rogii/work")
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
P0 = "/workspace/scratch/fx/pol"; K = pd.read_parquet(f"{P0}/x09new_key.parquet"); lab = (K.counted & K.paired.notna()).values; w = data.wells_table().set_index("id"); md = K.id.map(w["mode"]).values; TM = data.test_table()["mode"].value_counts(normalize=True); n = K.id[lab].value_counts(); u = 1 / K.id.map(n).values; mw = pd.Series(md[lab]).groupby(K.id[lab].values).first(); sh = mw.value_counts(normalize=True); um = u * np.array([TM.get(a, 0) / sh.get(a, 1) if a in sh.index else 0 for a in md]); y = K.paired.fillna(0).astype(float).values


def get(v):
    if v == "x": return np.log(np.clip(pd.read_parquet("/workspace/scratch/fx/emuc/x09_with.parquet").merge(K[["id", "ya", "k"]], on=["id", "ya", "k"], how="right").s2.values, 1e-4, 1 - 1e-4)) - np.log(1 - np.clip(pd.read_parquet("/workspace/scratch/fx/emuc/x09_with.parquet").merge(K[["id", "ya", "k"]], on=["id", "ya", "k"], how="right").s2.values, 1e-4, 1 - 1e-4))
    o = np.full(len(K), np.nan)
    for f in range(5):
        p = f"{P0}/{v}_{f}.npy"
        if os.path.exists(p): a = np.load(p); o[a[:, 0].astype(int)] = a[:, 1]
    return o


S = {}
for v in sys.argv[1:]:
    for a in v.split("+"):
        a = a.split("*")[-1]
        if a not in S: S[a] = get(a)
ok = lab & np.all([np.isfinite(S[a]) for a in S], 0); print(f"{ok.sum()} labelled candidates of {K.id[ok].nunique()} wells")
for v in sys.argv[1:]:
    ps = [(float(a.split("*")[0]) if "*" in a else 1.0, S[a.split("*")[-1]]) for a in v.split("+")]; o = sum(c * s for c, s in ps) / sum(c for c, _ in ps); p = 1 / (1 + np.exp(-o)); f = lambda m, q: f"{roc_auc_score(y[m], o[m], sample_weight=q[m]):.5f} / {log_loss(y[m], np.clip(p[m], 1e-4, 1 - 1e-4), sample_weight=q[m]):.4f}"; print(f"{v:16s} all {f(ok, u)} | test mix {f(ok, um)} | " + " ".join(f"{a} {f(ok & (md == a), u)}" for a in ("bw", "pal", "rgb", "rgba")))
