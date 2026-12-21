"""Leak trimming.  The zone is a set of track rectangles (x-extent of the annotated curves of a track, padded ~25 px).
A curve of an UNANNOTATED neighbouring track that pokes into such a rectangle is cut there by the metric and counted as a
spurious curve; the rest of it is ignored.  So for a kept curve that lives mostly OUTSIDE another kept group's rectangle,
the rows inside that rectangle can only hurt if its own track is unannotated, and cost a little recall if it is annotated.
Rule: kept chains are grouped into tracks (mostly inside each other's padded x-extent); for every kept chain the rows that
fall inside the padded extent of ANOTHER group (within that group's depth range) are removed when the chain's mean score
is below SC and the share of such rows is below SH.
  bash cpu.sh 8 trim_leaks.py <merged val/test dir> <table parquet> <score col> <out dir> [SC=1.01] [SH=0.5] [PAD=25] [TAU=0.35]"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer
PRED, TAB, COL, OUT = sys.argv[1:5]
SC = float(sys.argv[5]) if len(sys.argv) > 5 else 1.01; SH = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
PAD = float(sys.argv[7]) if len(sys.argv) > 7 else 25.0; TAU = float(sys.argv[8]) if len(sys.argv) > 8 else 0.35
OZ = os.environ.get("ORACLE_ZONE", "0") == "1"
T = pd.read_parquet(TAB); T = T[T[COL] >= TAU][["id", "ya", "k", "ch", COL]]; G = {i: g for i, g in T.groupby("id")}

def one(wid):
    try:
        z0 = np.load(f"{PRED}/{wid}.npz"); ws = infer.load_dump(f"{PRED}/{wid}.npz"); g = G.get(wid); stat = dict(id=wid, chains=0, groups=0, trimmed_rows=0, trimmed_chains=0, kept_rows=0)
        lo = z0["lo"].copy(); hi = z0["hi"].copy()
        if g is not None and len(g):
            off = {}; b = 0
            for i, w in enumerate(ws):
                off[int(w["ya"])] = (b, w["lo"].shape[1] if len(w["prob"]) else 0, len(w["prob"])); b += len(w["prob"]) * (w["lo"].shape[1] if len(w["prob"]) else 0)
            W = {int(w["ya"]): w for w in ws}
            # per kept chain: rows (y, x) over the well
            ch = {}
            for r in g.itertuples():
                w = W[int(r.ya)]; k = int(r.k); l = w["lo"][k]; h = w["hi"][k]; pp = l >= 0
                if not pp.any(): continue
                rr = np.flatnonzero(pp); y = int(r.ya) + 2 * rr; x0 = 2.0 * l[rr]; x1 = 2.0 * h[rr] + 1.0
                ch.setdefault(int(r.ch), []).append((int(r.ya), k, rr, y, x0, x1, float(getattr(r, COL))))
            ids = sorted(ch); n = len(ids); stat["chains"] = n
            if OZ and n >= 1:                           # ORACLE variant: the TRUE zone rectangles define "another track's rectangle"
                from lib import data
                Z = np.asarray(data.Ann(wid).zone, float).reshape(-1, 4); sc = np.array([np.mean([p[6] for p in ch[c]]) for c in ids]); stat["groups"] = len(Z)
                for i in range(n):
                    if sc[i] >= SC: continue
                    tot = sum(len(p[2]) for p in ch[ids[i]]); stat["kept_rows"] += tot; cut = 0
                    for (zx0, zy0, zx1, zy1) in Z:
                        ins = sum(int(((p[3] >= zy0) & (p[3] <= zy1) & (p[5] >= zx0) & (p[4] <= zx1)).sum()) for p in ch[ids[i]])
                        dep = sum(int(((p[3] >= zy0) & (p[3] <= zy1)).sum()) for p in ch[ids[i]])        # rows of the chain in the rectangle's depth range
                        if ins == 0 or ins >= SH * dep: continue            # resident of this rectangle (or never inside it)
                        for p in ch[ids[i]]:
                            m = (p[3] >= zy0) & (p[3] <= zy1) & (p[5] >= zx0) & (p[4] <= zx1)
                            if m.any():
                                b0, R, nk = off[p[0]]; idx = b0 + p[1] * R + p[2][m]; lo[idx] = -1; hi[idx] = -1; cut += int(m.sum())
                    stat["trimmed_rows"] += cut; stat["trimmed_chains"] += int(cut > 0)
            elif n >= 2:
                xa = np.array([min(p[4].min() for p in ch[c]) for c in ids]); xb = np.array([max(p[5].max() for p in ch[c]) for c in ids])
                ya_ = np.array([min(p[3].min() for p in ch[c]) for c in ids]); yb = np.array([max(p[3].max() for p in ch[c]) for c in ids])
                sc = np.array([np.mean([p[6] for p in ch[c]]) for c in ids]); nrow = np.array([sum(len(p[2]) for p in ch[c]) for c in ids])
                def share(i, a, b_, y0, y1):          # share of chain i's rows inside [a, b_] x [y0, y1] (rows of the chain inside the depth range only)
                    ins = 0; tot = 0
                    for p in ch[ids[i]]:
                        m = (p[3] >= y0) & (p[3] <= y1); tot += int(m.sum()); ins += int((m & (p[5] >= a) & (p[4] <= b_)).sum())
                    return ins / max(1, tot), tot
                lab = np.arange(n)
                for i in range(n):
                    for j in range(i + 1, n):
                        if min(yb[i], yb[j]) - max(ya_[i], ya_[j]) < 100: continue
                        s1, t1 = share(i, xa[j] - PAD, xb[j] + PAD, ya_[j], yb[j]); s2, t2 = share(j, xa[i] - PAD, xb[i] + PAD, ya_[i], yb[i])
                        if (s1 >= SH and t1 >= 50) or (s2 >= SH and t2 >= 50):
                            a_, b_ = lab[i], lab[j]
                            if a_ != b_: lab[lab == b_] = a_
                groups = np.unique(lab); stat["groups"] = len(groups)
                gx = {q: (xa[lab == q].min() - PAD, xb[lab == q].max() + PAD, ya_[lab == q].min(), yb[lab == q].max()) for q in groups}
                for i in range(n):
                    if sc[i] >= SC: continue
                    cut = 0
                    for p in ch[ids[i]]:
                        m = np.zeros(len(p[2]), bool)
                        for q in groups:
                            if q == lab[i]: continue
                            a, b_, y0, y1 = gx[q]; m |= (p[3] >= y0) & (p[3] <= y1) & (p[5] >= a) & (p[4] <= b_)
                        if m.any():
                            b0, R, nk = off[p[0]]; idx = b0 + p[1] * R + p[2][m]; lo[idx] = -1; hi[idx] = -1; cut += int(m.sum())
                    stat["trimmed_rows"] += cut; stat["trimmed_chains"] += int(cut > 0)
                stat["kept_rows"] = int(nrow.sum())
        os.makedirs(OUT, exist_ok=True); tmp = f"{OUT}/{wid}.npz.part.npz"
        np.savez_compressed(tmp, **{k: (lo if k == "lo" else hi if k == "hi" else z0[k]) for k in z0.files}); os.replace(tmp, f"{OUT}/{wid}.npz")
        return stat
    except Exception:
        import traceback
        return dict(id=wid, err=traceback.format_exc()[-500:])

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    d = pd.DataFrame(res)
    if "err" in d.columns and d.err.notna().any(): print("errors", int(d.err.notna().sum())); print(d.err.dropna().iloc[0]); d = d[d.err.isna()]
    d.to_parquet(f"{OUT}/_trim.parquet")
    print(f"{len(ids)} wells | kept chains {int(d.chains.sum())} in {int(d.groups.sum())} groups | rows trimmed {int(d.trimmed_rows.sum())} of {int(d.kept_rows.sum())} ({d.trimmed_rows.sum() / max(1, d.kept_rows.sum()):.4f}) in {int(d.trimmed_chains.sum())} chains of {int((d.trimmed_rows > 0).sum())} wells | SC {SC} SH {SH} PAD {PAD} | {time.time() - t0:.0f}s")
    open(f"{OUT}/DONE", "w").write("trim")
