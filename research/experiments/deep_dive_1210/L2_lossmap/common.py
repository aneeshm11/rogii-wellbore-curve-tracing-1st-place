"""L2 lens: shared helpers - per-well table of b12 (submission 15) with familiarity / width / length classes, and the
same classes for the 1,000 test wells. Familiarity = number of b01-b11 wells with the same (W, mode)."""
import sys
import numpy as np, pandas as pd
from collections import Counter
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
OUT = "/workspace/scratch/diag/L2_lossmap"
FAM_EDGES = [0, 1, 5, 20, 100, 10**9]
FAM_LAB = ["0", "1-4", "5-19", "20-99", "100+"]
WID_EDGES = [0, 896, 1152, 1472, 1728, 2048, 10**9]
WID_LAB = ["<=896", "897-1152", "1153-1472", "1473-1728", "1729-2048", ">2048"]
P = data.TEST_MODE_P


def fam_bin(n):
    return pd.cut(np.asarray(n), FAM_EDGES, right=False, labels=FAM_LAB)


def wid_bin(W):
    return pd.cut(np.asarray(W), WID_EDGES, right=True, labels=WID_LAB)


def tables():
    w = data.wells_table(); t = data.test_table()
    tr = w[w.part != "b12"]
    c = Counter(zip(tr.W, tr["mode"]))
    ct = Counter(zip(t.W, t["mode"]))
    v = w[w.part == "b12"].copy()
    v["fam_n"] = [c.get((a, b), 0) for a, b in zip(v.W, v["mode"])]
    v["fam_test"] = [ct.get((a, b), 0) for a, b in zip(v.W, v["mode"])]           # pseudo-labelled test wells of the same (W, mode)
    t = t.copy()
    t["fam_n"] = [c.get((a, b), 0) for a, b in zip(t.W, t["mode"])]
    t["fam_test"] = [ct.get((a, b), 0) - 1 for a, b in zip(t.W, t["mode"])]       # other test wells of the same (W, mode)
    for x in (v, t):
        x["fam"] = fam_bin(x.fam_n); x["wid"] = wid_bin(x.W)
    s = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
    v = v.set_index("id"); v["s"] = s.reindex(v.index)
    win = pd.read_parquet(f"{OUT}/win_f.parquet")
    v["nwin"] = win.groupby("id").size().reindex(v.index)
    v["loss"] = 1 - v.s
    return v, t.set_index("id"), win


def reweight_mode(s, mode):
    by = s.groupby(mode).mean()
    return sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
