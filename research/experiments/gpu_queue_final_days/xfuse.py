"""12-19: cross-family fusion rules for a merged dump whose LAST member(s) are independent models.
  xfuse.py <merged_dir> <n_lineage> -> <merged_dir>/xfused.parquet with one score column per rule (id, ya, k, <rule>...)
L = production score of the lineage members (weighted mean, absent = 0); I = mean score of the independent members that saw
the cluster (0 if none did).
  w<a>   : (1 - a) L + a I                      (plain weights: an absent family counts 0)
  p<a>   : independent present -> (1 - a) L + a I ; absent -> L        (absence of the independent model is no veto)
  q<a>b<b>: as p<a>, and clusters seen ONLY by the independent model score b * I
  up<a>  : L + a max(0, I - L) when the independent model saw it, else L        (it can only raise)
  dn<a>  : L - a max(0, L - I) when the independent model saw it, else L        (it can only lower)"""
import os, sys, numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer
PRED = sys.argv[1]; NL = int(sys.argv[2])
WL = np.array([float(x) for x in sys.argv[3].split(",")]) if len(sys.argv) > 3 else np.ones(NL)


def rows_of(wid):
    out = []
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        e = w.get("ens_p")
        for k in range(len(w["prob"])):
            out.append((wid, w["ya"], k) + tuple(float(x) for x in e[k]))
    return out


if __name__ == "__main__":
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        rows = [r for rr in pool.map(rows_of, ids, chunksize=4) for r in rr]
    M = len(rows[0]) - 3
    d = pd.DataFrame(rows, columns=["id", "ya", "k"] + [f"p{j}" for j in range(M)])
    P = d[[f"p{j}" for j in range(M)]].values
    Lg = (P[:, :NL] * WL).sum(1) / WL.sum()
    Ii = P[:, NL:]; seen = (Ii > 0).any(1); I = np.where(seen, Ii.sum(1) / np.maximum((Ii > 0).sum(1), 1), 0.0)
    only = seen & (P[:, :NL] <= 0).all(1)
    out = d[["id", "ya", "k"]].copy(); out["L"] = Lg
    for a in (0.15, 0.25, 0.35, 0.5):
        t = int(round(a * 100))
        out[f"w{t}"] = (1 - a) * Lg + a * I
        out[f"p{t}"] = np.where(seen, (1 - a) * Lg + a * I, Lg)
        out[f"up{t}"] = np.where(seen, Lg + a * np.maximum(0.0, I - Lg), Lg)
        out[f"dn{t}"] = np.where(seen, Lg - a * np.maximum(0.0, Lg - I), Lg)
    for a, b in ((0.25, 0.5), (0.35, 0.5), (0.35, 0.7)):
        out[f"q{int(a * 100)}b{int(b * 100)}"] = np.where(only, b * I, np.where(seen, (1 - a) * Lg + a * I, Lg))
    out.to_parquet(f"{PRED}/xfused.parquet")
    k = Lg >= 0.35
    print(f"clusters {len(d)} | independent saw {seen.mean():.3f} of all, {seen[k].mean():.3f} of the kept (L >= 0.35) | only-independent {only.mean():.3f} "
          f"(with I >= 0.7: {int((only & (I >= 0.7)).sum())}) | kept by L {int(k.sum())}")
    for c in [c for c in out.columns if c not in ("id", "ya", "k", "L")]:
        kc = out[c].values >= 0.35
        print(f"  {c:8} kept {int(kc.sum()):6d} | added vs L {int((kc & ~k).sum()):5d} | removed vs L {int((~kc & k).sum()):5d}")
