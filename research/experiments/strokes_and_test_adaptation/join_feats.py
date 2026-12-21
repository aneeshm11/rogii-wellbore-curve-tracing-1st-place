"""G2 learned joins, step 1: every jump segment (|dx| > 64 px between consecutive rows) of the kept candidates when the
production decode joins every jump (max_jump 4000, max_gap 8, tau 0.35), on the 415 held-out wells (or test wells:
features only). Label: >= 80 % of points sampled every 2 px along the segment lie within 4 px of an annotation point
inside the zone. Key: (id, ya, k, part, seg) = the segment between vertices seg and seg+1 of part `part`.
  LOG=... bash cpu.sh 8 join_feats.py [test]"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); sys.path.insert(0, "/workspace/scratch/g1")
import l1lib as L
from lib import data
import dot_feats as DF

TEST = len(sys.argv) > 1 and sys.argv[1] == "test"
if TEST:
    L.PRED = "/workspace/scratch/diag/shared/best_test"
    KM = L.load_scores("/workspace/scratch/diag/shared/best_test/fused_fill.parquet", "f")
    W = pd.concat([data.wells_table(), data.test_table()]).drop_duplicates("id").set_index("id")
else:
    KM = L.load_scores()
    W = data.wells_table().set_index("id")
FAM = W[W.part.astype(str) != "b12"].groupby(["W", "mode"]).size() if "part" in W.columns else None
MODES = ["bw", "gray", "pal", "rgb", "rgba"]
DEC = dict(max_jump=4000.0, max_gap=8)


def job(wid):
    tree = None if TEST else DF.gt_points(wid)
    mode = W.loc[wid, "mode"]; fam = int(DF.FAM.get((W.loc[wid, "W"], mode), 0))
    out = []
    for w in L.windows_of(wid, KM[wid]):
        cands = L.wc_ident(w, **DEC)
        if not cands:
            continue
        LO = w["lo"].astype(np.float32); HI = w["hi"].astype(np.float32)
        kept = [c["k"] for c in cands]
        for c in cands:
            k = c["k"]; lo, hi = LO[k], HI[k]; ok = lo >= 0
            xmn = 2.0 * lo[ok].min() + 0.5; xmx = 2.0 * hi[ok].max() + 1.5; xr = max(1.0, xmx - xmn)
            plen_tot = sum(float(np.hypot(*np.diff(p, axis=0).T).sum()) for p in c["parts"])
            for pi, p in enumerate(c["parts"]):
                p = np.asarray(p, float)
                if len(p) < 2:
                    continue
                d = np.diff(p, axis=0)
                seglen = np.hypot(d[:, 0], d[:, 1]); cum = np.concatenate([[0], np.cumsum(seglen)])
                for si in np.flatnonzero((np.abs(d[:, 0]) > 64) & (np.abs(d[:, 1]) <= 4.5)):
                    x0, y0 = p[si]; x1, y1 = p[si + 1]; L_ = abs(x1 - x0)
                    # other kept candidates crossed at this height
                    row = int(round((y0 - w["ya"] - 0.9) / 2.0)); row = min(max(row, 0), LO.shape[1] - 1)
                    a_, b_ = min(x0, x1), max(x0, x1); ncross = 0
                    for kk in kept:
                        if kk == k or LO[kk, row] < 0:
                            continue
                        cx = LO[kk, row] + HI[kk, row] + 0.5
                        ncross += int(a_ + 4 < cx < b_ - 4)
                    lab = np.nan
                    if tree is not None:
                        n = max(2, int(L_ // 2)); t = np.linspace(0, 1, n)
                        q = np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)])
                        dist = tree.query(q, distance_upper_bound=20)[0]
                        lab = float((dist <= 4.0).mean() >= 0.8)
                    rec = dict(id=wid, ya=int(w["ya"]), k=int(k), part=pi, seg=int(si), L=L_, Lrel=L_ / xr,
                               e0=min(x0 - xmn, xmx - x0) / xr, e1=min(x1 - xmn, xmx - x1) / xr, xr=xr,
                               before=float(cum[si]), after=float(cum[-1] - cum[si + 1]), plen=plen_tot, ncross=ncross,
                               ypos=(y0 - w["ya"]) / 1600.0, f=float(w["prob"][k]), n_kept=len(kept), fam=np.log1p(fam),
                               qual=float(w["qual"][k]), zfrac=float(w["zfrac"][k]), label=lab)
                    for m in MODES:
                        rec["m_" + m] = int(mode == m)
                    out.append(rec)
    return out


if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(KM)
    with get_context("fork").Pool(8) as pool:
        rows = [r for lst in pool.imap_unordered(job, ids, chunksize=2) for r in lst]
    d = pd.DataFrame(rows)
    d.to_parquet("/workspace/scratch/g1/joins_test.parquet" if TEST else "/workspace/scratch/g1/joins_b12.parquet")
    msg = f"jumps {len(d)} | wells {d.id.nunique()}"
    if not TEST:
        for lo_, hi_ in ((64, 256), (256, 512), (512, 1000), (1000, 1e9)):
            s = d[(d.L > lo_) & (d.L <= hi_)]
            msg += f" | {lo_}-{int(min(hi_, 99999))} px: n {len(s)} true {s.label.mean():.3f}"
    print(msg + f" | {time.time() - t0:.0f}s", flush=True)
