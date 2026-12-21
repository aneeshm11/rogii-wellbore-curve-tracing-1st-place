"""L4 shared helpers: b12 well table with mode / familiarity, test-like weights, per-well score loading."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data

D = "/workspace/scratch/dec/"
P = data.TEST_MODE_P
_w = data.wells_table()
_tr = _w[_w.part != "b12"]
_cnt = _tr.groupby(["W", "mode"]).size()
B12 = _w[_w.part == "b12"].set_index("id").copy()
B12["fam"] = [int(_cnt.get((a, b), 0)) for a, b in zip(B12.W, B12["mode"])]
B12["unf"] = B12.fam < 20
B12["cell"] = B12["mode"] + np.where(B12.unf, "_u", "_f")
TEST = data.test_table().set_index("id")
TEST["fam"] = [int(_cnt.get((a, b), 0)) for a, b in zip(TEST.W, TEST["mode"])]
TEST["unf"] = TEST.fam < 20
TEST["cell"] = TEST["mode"] + np.where(TEST.unf, "_u", "_f")
MODES = ["bw", "pal", "rgb", "rgba"]
# test proportions of the modes present in b12 (gray: 4 test wells, none in b12 -> renormalised away, as dec_eval does)
PM = pd.Series({m: P[m] for m in MODES}); PM = PM / PM.sum()
PC = TEST.cell.value_counts(normalize=True)
PC = PC[[c for c in PC.index if not c.startswith("gray")]]; PC = PC / PC.sum()
IDS = B12.index.sort_values()


def load(tag):
    s = pd.read_parquet(D + tag + ".parquet").s
    return s.reindex(IDS)


def weights(ids=IDS, by="mode"):
    """per-well weights (sum 1) that give each b12 stratum its TEST share; by='mode' (as dec_eval) or 'cell' (mode x fam)."""
    g = B12.loc[ids, "mode" if by == "mode" else "cell"]
    p = PM if by == "mode" else PC
    n = g.value_counts()
    w = np.array([p[x] / n[x] for x in g])
    return w / w.sum()


def rw(x, ids=None, by="mode"):
    ids = x.index if ids is None else ids
    return float((weights(ids, by) * x.loc[ids].values).sum())


def mix_sd(x, by="mode"):
    """SD of a per-well quantity for one well drawn from the test-like mixture (total and within-stratum)."""
    w = weights(x.index, by); v = x.values
    mu = (w * v).sum(); tot = np.sqrt((w * (v - mu) ** 2).sum())
    g = B12.loc[x.index, "mode" if by == "mode" else "cell"].values
    within = 0.0
    for c in np.unique(g):
        m = g == c; wc = w[m].sum(); mc = (w[m] * v[m]).sum() / wc
        within += (w[m] * (v[m] - mc) ** 2).sum()
    return tot, np.sqrt(within)
