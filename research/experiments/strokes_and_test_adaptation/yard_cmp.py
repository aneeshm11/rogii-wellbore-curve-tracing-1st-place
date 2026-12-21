"""Paired comparison of a self-training arm against the yardstick R0 (hf_r0) on the 925 held-out-family wells
(the arm never saw their labels; hf_stp saw their IMAGES with pseudo-labels) and on b12.
  python yard_cmp.py <arm>   (reads g1/res/yard_<arm>.parquet, yard_<arm>_b12.parquet, yard_hf_r0*.parquet)"""
import sys, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data

A = sys.argv[1]; RES = "/workspace/scratch/g1/res"
P = data.TEST_MODE_P
wt = data.wells_table().set_index("id")
FAMS = pd.read_parquet("/workspace/scratch/plan/hf925_families.parquet")
SCAN = {(int(a), b): bool(c) for a, b, c in zip(FAMS.W, FAMS["mode"], FAMS.scan)}
wt["scanned"] = [SCAN.get((int(a), b), False) for a, b in zip(wt.W, wt["mode"])]


def cmp(a, b, label):
    x = pd.read_parquet(f"{RES}/{a}.parquet").set_index("id"); y = pd.read_parquet(f"{RES}/{b}.parquet").set_index("id")
    ids = x.index.intersection(y.index)
    d = (x.s[ids] - y.s[ids]) * 100
    m = wt["mode"].reindex(ids)
    n_m = m.value_counts(); w = np.array([P.get(k, 0.0) / n_m[k] for k in m]); w = w / w.sum()
    dm = float((d * w).sum()); se_w = float(np.sqrt((w ** 2 * (d - dm) ** 2).sum()))
    h = np.array([int(hashlib.md5(i.encode()).hexdigest()[:8], 16) % 2 for i in ids])
    scan = wt["scanned"].reindex(ids).fillna(False).astype(bool).values if "scanned" in wt.columns else np.zeros(len(ids), bool)
    line = (f"{label}: n {len(ids)} | {a} {x.s[ids].mean():.4f} vs {b} {y.s[ids].mean():.4f} | plain {d.mean():+.3f} +- {d.std() / np.sqrt(len(d)):.3f} pt"
            f" | rew {dm:+.3f} +- {se_w:.3f} | half A {d[h == 0].mean():+.3f} half B {d[h == 1].mean():+.3f}"
            f" | better {int((d > 0.2).sum())} worse {int((d < -0.2).sum())} | by mode " + " ".join(f"{k}:{d[(m == k).values].mean():+.2f}(n{int((m == k).sum())})" for k in sorted(m.unique())))
    if scan.any():
        line += f" | scanned {d[scan].mean():+.2f}(n{int(scan.sum())}) other {d[~scan].mean():+.2f}"
    print(line, flush=True)


REF = sys.argv[2] if len(sys.argv) > 2 else "hf_r0"
cmp(f"yard_{A}", f"yard_{REF}", f"[{A} vs {REF}] 925 held-out-family wells")
cmp(f"yard_{A}_b12", f"yard_{REF}_b12", f"[{A} vs {REF}] b12 (415)")
