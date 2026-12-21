"""How much do two submission files differ, well by well?  Agreement = the official window score of file B against
file A taken as the annotation (zone = the whole scan), per test well; aggregated by mode / familiarity / confidence."""
import os, sys, json, time, zipfile
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, data
import stage2
A, B, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
def load(p):
    with zipfile.ZipFile(p) as z:
        with z.open(z.namelist()[0]) as f: return pd.read_csv(f, dtype={"id": str}).set_index("id").curves
SA = load(A); SB = load(B); T = data.test_table().set_index("id")
def parts(c):
    out, cur = [], []
    for p in c:
        if p is None:
            if len(cur) >= 2: out.append(np.asarray(cur, float))
            cur = []
        else: cur.append(p)
    if len(cur) >= 2: out.append(np.asarray(cur, float))
    return out
def one(wid):
    try:
        a = [parts(c) for c in json.loads(SA[wid])]; b = [parts(c) for c in json.loads(SB[wid])]
        a = [c for c in a if c]; b = [c for c in b if c]
        zone = np.array([[0.0, 0.0, float(T.loc[wid, "W"]), float(T.loc[wid, "H"])]])
        if not a and not b: return wid, 1.0, 0, 0
        if not a or not b: return wid, 0.0, len(a), len(b)
        s = mt.well_score(a, b, zone); return wid, float(s) if s is not None else np.nan, len(a), len(b)
    except Exception as e:
        return wid, np.nan, -1, -1
if __name__ == "__main__":
    t0 = time.time(); ids = list(SA.index)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    d = pd.DataFrame(res, columns=["id", "agree", "na", "nb"]).set_index("id")
    d["mode"] = T.loc[d.index, "mode"]; fa, _ = stage2.fam_counts(list(d.index)); d["fam"] = [fa[i] for i in d.index]; d["unf"] = d.fam < 20
    ps = pd.read_parquet("/workspace/rogii/work/pseudo/s14_h06_l02/wells.parquet").set_index("id"); d["clean"] = ps.clean_frac.reindex(d.index).fillna(0)
    d.to_parquet(OUT); pd.set_option("display.width", 200)
    print(f"{len(d)} wells | mean agreement {d.agree.mean():.4f} | wells identical (>= 0.999): {(d.agree >= 0.999).mean():.3f} | below 0.9: {(d.agree < 0.9).mean():.3f} | below 0.7: {(d.agree < 0.7).mean():.3f} | {time.time() - t0:.0f}s")
    print(d.groupby("mode").agg(n=("agree", "size"), agree=("agree", "mean"), below09=("agree", lambda s: float((s < 0.9).mean()))).round(3).to_string())
    print(d.groupby("unf").agg(n=("agree", "size"), agree=("agree", "mean"), below09=("agree", lambda s: float((s < 0.9).mean()))).round(3).to_string())
    print(d.groupby(pd.cut(d.fam, [-1, 0, 5, 20, 100, 10000])).agg(n=("agree", "size"), agree=("agree", "mean"), below09=("agree", lambda s: float((s < 0.9).mean()))).round(3).to_string())
    print(d.groupby(pd.cut(d.clean, [-0.01, 0.5, 0.8, 0.95, 1.0])).agg(n=("agree", "size"), agree=("agree", "mean"), below09=("agree", lambda s: float((s < 0.9).mean()))).round(3).to_string())
    print("disagreement mass (1 - agreement) by group, share of the total: unfamiliar %.2f (30 %% of wells) | scanned (1-bit + palette) %.2f (38 %%) | clean share < 0.5: %.2f (20 %%)" % ((1 - d.agree)[d.unf].sum() / (1 - d.agree).sum(), (1 - d.agree)[d["mode"].isin(["bw", "pal"])].sum() / (1 - d.agree).sum(), (1 - d.agree)[d.clean < 0.5].sum() / (1 - d.agree).sum()))
