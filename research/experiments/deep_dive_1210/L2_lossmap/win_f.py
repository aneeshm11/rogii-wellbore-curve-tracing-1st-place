"""L2 lens: per-window EXACT decomposition of the official score of submission 15 (fused pipeline) on b12.
Copy of /workspace/scratch/lift/win_decomp.py pointed at the fused dump + fused score `f`, with extra fields.
Window loss 1 - S = [ (pairs - sumF) + 0.5 missed + 0.5 spurious ] / den   (exact, additive):
    l_geo = (pairs - sumF)/den, l_miss = 0.5 missed/den, l_spur = 0.5 spurious/den.
Writes win_f.parquet (one row per scored window) and gt_f.parquet (one row per annotated curve-window)."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, mt, imio
import stage2
OUT = "/workspace/scratch/diag/L2_lossmap"
PRED = f"{OUT}/ladder_f"; COL = "f"; TAU = 0.35
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", COL])
GS = {i: g for i, g in T.groupby("id")}


def _split(c):
    parts, cur = [], []
    for p in c:
        if p is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else: cur.append(p)
    if len(cur) >= 2: parts.append(cur)
    return parts


def one(wid):
    try:
        gt, zone = imio.load_ann(wid)
        pc = stage2.well_curves(PRED, wid, GS[wid], COL, TAU)
        pc = json.loads(mt.curves_to_json(pc)); pc = [[np.asarray(p, float) for p in _split(c)] for c in pc]
        det = mt.well_detail(gt, pc, zone)
        ws = mt.M().score_well(mt.to_arrays(gt), mt.to_arrays(pc), np.asarray(zone, float), False, 1600)
    except Exception as e:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-400:])], []
    rows, grows = [], []
    nwin = len(det)
    for i, d in enumerate(det):
        Fp = [float(d["F"][r, c]) for r, c in zip(d["r"], d["c"])] if d["pairs"] else []
        den = d["pairs"] + 0.5 * d["missed"] + 0.5 * d["spurious"]
        rows.append(dict(id=wid, ya=d["ya"], iw=i, nwin=nwin, n_g=d["n_g"], n_p=d["n_p"], pairs=d["pairs"], missed=d["missed"], spurious=d["spurious"],
                         sumF=d["sumF"], score=d["score"], glen=d["glen"], fmin=min(Fp) if Fp else np.nan, f_lt9=int(sum(f < 0.9 for f in Fp)),
                         l_geo=(d["pairs"] - d["sumF"]) / den if den > 0 else 0.0, l_miss=0.5 * d["missed"] / den if den > 0 else 0.0,
                         l_spur=0.5 * d["spurious"] / den if den > 0 else 0.0, den=den, well_official=ws))
        # per annotated curve of the window: paired?, F of its pair, best F with any prediction
        F = d["F"]; cpair = dict(zip(d["c"], d["r"]))
        for gi in range(d["n_g"]):
            bestF = float(F[:, gi].max()) if F.shape[0] else 0.0
            grows.append(dict(id=wid, ya=d["ya"], gi=gi, paired=int(gi in cpair), Fpair=float(F[cpair[gi], gi]) if gi in cpair else np.nan, bestF=bestF))
    return rows, grows


if __name__ == "__main__":
    t0 = time.time(); ids = sorted(GS)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr, _ in res for r in rr]); g = pd.DataFrame([r for _, gg in res for r in gg])
    if "err" in d.columns and d.err.notna().any():
        print("errors:", int(d.err.notna().sum()), d[d.err.notna()].err.iloc[0]); d = d[d.err.isna()]
    d.to_parquet(f"{OUT}/win_f.parquet"); g.to_parquet(f"{OUT}/gt_f.parquet")
    pw = d.groupby("id").score.mean()
    off = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
    j = pd.concat([pw.rename("win"), off.rename("off"), d.groupby("id").well_official.first().rename("sw")], axis=1)
    print(f"{d.id.nunique()} wells, {len(d)} windows, well-mean (window path) {pw.mean():.5f} | score_well {j.sw.mean():.5f} | official file {off.mean():.5f}"
          f" | max |win-off| {np.abs(j.win - j.off).max():.2e} | {time.time() - t0:.0f}s")
