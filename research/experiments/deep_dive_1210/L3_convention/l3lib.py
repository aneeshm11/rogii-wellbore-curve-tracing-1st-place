"""L3 lens helpers: chain signatures, scan families, cross-well chain matching (CPU, numpy only).

A chain = (id, ch): the same curve followed through the windows of one well. Its label y = 1 if it pairs with an
annotated curve in >= 50 % of its labelled windows (counted & paired not NaN). Its signature = mean over its windows of
position / colour / stroke features. Chains of two wells of the same scan family are matched by nearest neighbour in
signature space (RMS of feature differences in fixed a-priori scale units)."""
import sys
import numpy as np, pandas as pd

sys.path.insert(0, "/workspace/rogii/work")
from lib import data

RAW = ["x_mean", "x_min", "x_max", "x_std", "w_mean", "frac_wide", "c_r", "c_g", "c_b", "c_sat", "c_dark", "ink_frac", "jitter"]
# a-priori scales (fixed before looking at any agreement number)
SCALE = dict(x_mean=0.02, x_min=0.02, x_max=0.02, lx_std=0.5, w_mean=1.0, frac_wide=0.25, c_r=0.15, c_g=0.15, c_b=0.15,
             c_sat=0.25, c_dark=0.2, ink_frac=0.15, ljit=0.5)
SIGS = {"S1pos": ["x_mean", "x_min", "x_max"],
        "S2col": ["x_mean", "x_min", "x_max", "c_r", "c_g", "c_b", "c_sat", "c_dark"],
        "S3all": ["x_mean", "x_min", "x_max", "c_r", "c_g", "c_b", "c_sat", "c_dark", "lx_std", "w_mean", "frac_wide", "ink_frac", "ljit"]}


def chain_table(t, score_cols=()):
    """t: candidate table (one row per window candidate). Returns one row per (id, ch) with signature, label, scores."""
    t = t.copy()
    t["lab"] = (t.counted & t.paired.notna()).astype(np.float64)
    t["pl"] = np.where(t.lab > 0, t.paired, 0.0)
    agg = dict(n=("ya", "size"), nl=("lab", "sum"), npair=("pl", "sum"), ncnt=("counted", "sum"), ya0=("ya", "min"), ya1=("ya", "max"))
    for c in RAW:
        agg[c] = (c, "mean")
    for c in score_cols:
        agg[c + "_m"] = (c, "mean")
        t["_d_" + c] = (t[c] >= 0.35).astype(np.float64) * t.lab           # decision on labelled windows
        agg[c + "_dl"] = ("_d_" + c, "sum")
    c = t.groupby(["id", "ch"]).agg(**agg).reset_index()
    c["rate"] = np.where(c.nl > 0, c.npair / np.maximum(c.nl, 1), np.nan)
    c["y"] = np.where(c.nl > 0, (c.rate >= 0.5).astype(np.float64), np.nan)
    for s in score_cols:
        c[s + "_dl"] = np.where(c.nl > 0, c[s + "_dl"] / np.maximum(c.nl, 1), np.nan)   # share of labelled windows kept
    c["lx_std"] = np.log1p(c.x_std); c["ljit"] = np.log1p(c.jitter)
    w = pd.concat([data.wells_table()[["id", "W", "H", "mode", "part"]], data.test_table()[["id", "W", "H", "mode"]].assign(part="test")]).drop_duplicates("id").set_index("id")
    c["W"] = c.id.map(w.W).astype(int); c["mode"] = c.id.map(w["mode"]); c["H"] = c.id.map(w.H)
    return c


def family_keys(ids):
    """fam0 = (W, mode); fam1 = fam0 + TIFF fingerprint (tag set, resolution tags present)."""
    w = pd.concat([data.wells_table()[["id", "W", "mode", "part"]], data.test_table()[["id", "W", "mode"]].assign(part="test")]).drop_duplicates("id").set_index("id")
    g = pd.read_parquet("/workspace/scratch/tiff/tags.parquet").set_index("id")
    out = pd.DataFrame(index=pd.Index(ids, name="id"))
    out["fam0"] = [f"{w.W[i]}_{w['mode'][i]}" for i in ids]
    out["fam1"] = [f"{w.W[i]}_{w['mode'][i]}_{g.tags.get(i, '?')}_{g.has_res.get(i, -1)}" for i in ids]
    tr = w[(w.part != "b12") & (w.part != "test")]
    from collections import Counter
    c1 = Counter(zip(tr.W, tr["mode"]))
    out["fam_tr"] = [c1.get((w.W[i], w["mode"][i]), 0) for i in ids]
    return out


def sig_matrix(c, sig):
    return np.stack([c[f].values.astype(np.float64) / SCALE[f] for f in SIGS[sig]], 1)


def nn_match(XA, XB):
    """RMS-normalised distances; returns (argmin index into B, min distance) for every row of A."""
    if len(XB) == 0:
        return np.full(len(XA), -1), np.full(len(XA), np.inf)
    D = np.sqrt(((XA[:, None, :] - XB[None, :, :]) ** 2).mean(-1))
    j = D.argmin(1)
    return j, D[np.arange(len(XA)), j]


def pair_matches(c, fam, sig, wells_by_fam, b_mask=None):
    """All ordered pairs (A, B) of wells of each family: for every chain of A its nearest chain of B.
    b_mask: boolean Series over c's index - which chains of B may be matched (default: all).
    Returns a DataFrame with index positions into c: ia (chain of A), ib (matched chain of B), d, A, B."""
    X = sig_matrix(c, sig)
    idx_by_well = {w: np.flatnonzero(c.id.values == w) for w in c.id.unique()}
    bm = np.ones(len(c), bool) if b_mask is None else np.asarray(b_mask, bool)
    rows = []
    for f, ws in wells_by_fam.items():
        for A in ws:
            ia = idx_by_well.get(A, np.zeros(0, int))
            if len(ia) == 0:
                continue
            for B in ws:
                if B == A:
                    continue
                ib = idx_by_well.get(B, np.zeros(0, int)); ib = ib[bm[ib]]
                if len(ib) == 0:
                    continue
                j, d = nn_match(X[ia], X[ib])
                rows.append(pd.DataFrame(dict(ia=ia, ib=ib[j], d=d, A=A, B=B, fam=f)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ia", "ib", "d", "A", "B", "fam"])
