"""Where do the off-annotation rows of paired candidates lie? Share of the precision loss (stroke-free frame) by category."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
D = "/workspace/scratch/fx/rd"
P = pd.read_parquet(f"{D}/pairs.parquet")
P["den"] = (P.n_g + P.n_p) / 2.0
P["lossP"] = 2 * P.R / (1 + P.R) - P.F
P["key"] = P.ya.astype(str) + "_" + P.k.astype(str)


def one(wid):
    g = P[P.id == wid]
    f = f"{D}/rows/{wid}.npz"
    if not os.path.exists(f):
        return []
    z = np.load(f); out = []
    for key, pidx in zip(g.key, g.index):
        hc = z[key + "_hc"]; ho = z[key + "_ho"]; w = z[key + "_w"]; n4 = z[key + "_n4"]; rp = z[key + "_rp"] if key + "_rp" in z.files else np.full(len(hc), 254, np.uint8)
        miss = ~hc
        nm = int(miss.sum())
        if nm == 0:
            out.append((pidx, len(hc), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)); continue
        lead = int(np.argmax(hc)) if hc.any() else len(hc)                 # leading run of misses
        trail = int(np.argmax(hc[::-1])) if hc.any() else 0
        d = np.diff(np.r_[0, miss.astype(np.int8), 0]); st = np.flatnonzero(d == 1); en = np.flatnonzero(d == -1)
        runs = en - st
        inner = runs.copy()
        if lead: inner = inner[1:]
        if trail and len(inner): inner = inner[:-1]
        agr_low = int((miss & (rp < 254) & ((rp & 15) < (rp >> 4))).sum())
        out.append((pidx, len(hc), nm, int((miss & (ho == 2)).sum()), int((miss & (ho == 1)).sum()), int((miss & (ho == 0)).sum()), lead, trail,
                    int(inner.max()) if len(inner) else 0, int((miss & (w > 3)).sum()), int((miss & (n4 > 0)).sum()), agr_low))
    return out


if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(P.id.unique()), chunksize=2)
    T = pd.DataFrame([r for rr in res for r in rr], columns=["pi", "nrows", "nmiss", "m_other_paired", "m_other_missed", "m_none", "lead", "trail", "inner_max", "m_sweep", "m_crowd", "m_agrlow"]).set_index("pi")
    T = T.join(P.drop(columns=["nrows"]))
    T.to_parquet(f"{D}/misscat.parquet")
    from lib import data
    mode = data.wells_table().set_index("id")["mode"]
    T["wl"] = T.lossP / T.den                                    # this pair's share of its window's loss
    nwin = pd.read_parquet(f"{D}/win.parquet").groupby("id").size()
    T["wt"] = T.wl / T.id.map(nwin) / T.id.nunique() * 100       # points of the plain score
    tot = T.wt.sum()
    print(f"precision loss in pairs (stroke-free frame): {tot:.3f} pt plain, {len(T)} pairs, {int((T.nmiss > 0).sum())} with a miss row")
    def share(col):
        return float((T.wt * (T[col] / T.nmiss.replace(0, np.nan))).sum())
    print("  off-annotation rows lying on ANOTHER annotation that is PAIRED elsewhere : %.3f pt" % share("m_other_paired"))
    print("  off-annotation rows lying on ANOTHER annotation that is MISSED            : %.3f pt" % share("m_other_missed"))
    print("  off-annotation rows on NO annotation                                      : %.3f pt" % share("m_none"))
    T["ends"] = (T.lead + T.trail).clip(upper=T.nmiss)
    print("  ... of all miss rows: in a block at the candidate's top/bottom end        : %.3f pt" % share("ends"))
    print("  ... on sweep rows (width > 3 px)                                          : %.3f pt" % share("m_sweep"))
    print("  ... crowded (another kept candidate within 4 px)                          : %.3f pt" % share("m_crowd"))
    print("  ... members disagree at the row                                           : %.3f pt" % share("m_agrlow"))
    T["mfrac"] = T.nmiss / T.nrows
    for lab, m in (("P >= 0.98", T.P >= 0.98), ("0.9-0.98", (T.P >= 0.9) & (T.P < 0.98)), ("0.7-0.9", (T.P >= 0.7) & (T.P < 0.9)), ("P < 0.7", T.P < 0.7)):
        s = T[m]
        print(f"  {lab:10s} n {len(s):6d} | loss {s.wt.sum():.3f} pt | other-paired {(s.wt * s.m_other_paired / s.nmiss.replace(0, np.nan)).sum():.3f} other-missed {(s.wt * s.m_other_missed / s.nmiss.replace(0, np.nan)).sum():.3f} none {(s.wt * s.m_none / s.nmiss.replace(0, np.nan)).sum():.3f} | end-block {(s.wt * s.ends / s.nmiss.replace(0, np.nan)).sum():.3f}")
    by = T.groupby(T.id.map(mode)).wt.sum()
    print("  by mode (pt plain):", by.round(3).to_dict())
    w = T.groupby("id").wt.sum().sort_values(ascending=False)
    print("  top-20 wells hold %.1f %% of this loss; top-60 %.1f %%" % (w.head(20).sum() / tot * 100, w.head(60).sum() / tot * 100))
    print(w.head(12).round(3).to_dict())
