"""Upper bound for printed curve names: for every curve of the held-out wells that have been read, is there ANY curve-type
word within DL px sideways of the curve at the word's rows (no uniqueness asked)?  Reported for the curves the pipeline
decides wrongly along their whole length, for annotated curves and for the other curves inside the scored zone.
  bash cpu.sh 8 label_bound.py [DL=200]"""
import os, sys, re, glob
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/ocr")
from lib import infer
import label_assoc as LA
DL = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
M = LA.M; OC = LA.OC; T = LA.T; G = LA.G

def one(f):
    wid = os.path.basename(f)[:-8]; d = pd.read_parquet(f); out = []
    if wid not in G: return out
    d = d[(d.conf >= 0.3) & (d.text.str.count(r"[A-Za-z]") >= 2)].copy() if len(d) else d
    if len(d): d["types"] = d.text.map(LA.typ); d = d[d.types.map(len) > 0]
    g = G[wid]; g = g[g.counted]; W = {int(w["ya"]): w for w in infer.load_dump(f"{M}/{wid}.npz")}; yas = np.array(sorted(W))
    near = {}                                             # chain -> {type: count}
    if len(d):
        kch = {(int(r.ya), int(r.k)): int(r.ch) for r in G[wid].itertuples()}
        for r in d.itertuples():
            yc = (r.y0 + r.y1) / 2; j = np.searchsorted(yas, yc, side="right") - 1
            if j < 0: continue
            ya = int(yas[j]); w = W[ya]
            if yc >= ya + 1700 or len(w["prob"]) == 0: continue
            lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); R = lo.shape[1]; rr = int(np.clip((yc - ya) // 2, 0, R - 1)); a = max(0, rr - 12); b = min(R, rr + 13)
            pp = lo[:, a:b] >= 0; cx = np.where(pp, lo[:, a:b] + hi[:, a:b] + 0.5, np.nan)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore"); x = np.nanmedian(cx, 1)
            for k in np.flatnonzero(np.isfinite(x)):
                dist = max(0.0, r.x0 - x[k], x[k] - r.x1)
                if dist <= DL:
                    c = kch.get((ya, int(k)), -1)
                    for t in r.types: near.setdefault(c, {}).setdefault(t, 0); near[c][t] += 1
    for c in g.ch.unique():
        nn = near.get(int(c), {}); out.append(dict(id=wid, ch=int(c), n_types=len(nn), n_words=int(sum(nn.values())), types=",".join(sorted(nn))))
    return out

if __name__ == "__main__":
    fs = sorted(glob.glob(OC + "/*.parquet")); read = [os.path.basename(f)[:-8] for f in fs]
    with get_context("fork").Pool(8) as pool:
        res = [r for rr in pool.map(one, fs, chunksize=2) for r in rr]
    N = pd.DataFrame(res); c = T[T.counted].copy(); c["kept"] = c.s2 >= 0.35; c["p"] = c.paired == 1
    ch = c.groupby(["id", "ch"]).agg(nw=("p", "size"), npair=("p", "sum"), nkept=("kept", "sum"), s2=("s2", "mean")).reset_index(); ch = ch[(ch.nw >= 2) & ch.id.isin(read)].merge(N, on=["id", "ch"], how="left").fillna({"n_types": 0, "n_words": 0, "types": ""})
    ch["ann"] = ch.npair >= 0.5 * ch.nw; ch["keptc"] = ch.nkept >= 0.5 * ch.nw; ch["has"] = ch.n_types > 0
    sp = ch[(ch.npair == 0) & ch.keptc]; ms = ch[ch.ann & (ch.nkept == 0)]; okk = ch[ch.ann & ch.keptc]
    print(f"wells read {len(read)} | curves in the zone {len(ch)} | within {DL:.0f} px of some curve-type word: {ch.has.mean():.3f}")
    print(f"annotated and kept: {len(okk)} curves, near a type word {okk.has.mean():.3f}")
    print(f"kept but annotated nowhere: {len(sp)} curves in {sp.id.nunique()} wells, near a type word {sp.has.mean():.3f} ({int(sp.has.sum())} curves in {sp.id[sp.has].nunique()} wells) | words: {pd.Series(','.join(sp.types[sp.has]).split(',')).value_counts().head(10).to_dict() if sp.has.any() else {}}")
    print(f"annotated but dropped everywhere: {len(ms)} curves in {ms.id.nunique()} wells, near a type word {ms.has.mean():.3f} ({int(ms.has.sum())} curves) | words: {pd.Series(','.join(ms.types[ms.has]).split(',')).value_counts().head(10).to_dict() if ms.has.any() else {}}")
    ch.to_parquet("/workspace/scratch/ocr/bound_val.parquet")
