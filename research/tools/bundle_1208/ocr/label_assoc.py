"""Printed curve names -> curves.  For every held-out well that has been read: text boxes whose words name a curve type
are attached to the nearest candidate chain at the box's rows (horizontal distance between the box and the curve; a
label counts when the nearest curve is within DMAX px and clearly nearer than the second).  Then: how many wells / curves
carry a name, P(annotated | name) for curves inside the scored zone, and what the names say about the curves the pipeline
decides wrongly along their whole length.
  bash cpu.sh 8 label_assoc.py [DMAX=160]"""
import os, sys, re, glob, collections
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer
DMAX = float(sys.argv[1]) if len(sys.argv) > 1 else 160.0
M = "/workspace/rogii/work/runs/merged/s13s_d10/val"; OC = "/workspace/scratch/ocr/val"
TYPES = [("GR", r"\bgamma\b|\bgr\b|\bgrc\b|\bgam\b|gamma ?ray"), ("ROP", r"\brop\w*|\bror\b|rate of pen|penetration"), ("TENS", r"\btens\w*|line tension"),
         ("BS", r"bit ?size|\bbs\b"), ("CALI", r"calip\w*|\bcali\b|\bcal\b"), ("DCOR", r"correction|\bdrho\b|\bcorr\b"), ("DEN", r"densit\w*|\brhob\b|\bden\b"),
         ("NEU", r"neutron|\bnphi\b|\bcnl\b|\bpor\b|porosity"), ("PE", r"\bpe\b|\bpef\b|photo"), ("RESD", r"\bdeep\b|\bild\b|\blld\b|\brt\b"),
         ("RESM", r"\bmedium\b|\bilm\b|\blls\b"), ("RESS", r"\bshallow\b|\bsfl\w*|\bmsfl\b|micro"), ("RES", r"resist\w*|induct\w*|laterolog|\bres\b"),
         ("DT", r"sonic|\bdt\b|travel ?time|\bttl?\b"), ("SP", r"\bsp\b|spontaneous"), ("GAS", r"\bgas\b|total gas|methane|\bc[1-5]\b|ethane|propane|butane"),
         ("WOB", r"\bwob\b|weight on bit"), ("TEMP", r"\btemp\w*"), ("AMP", r"amplitude|\bamp\b"), ("CCL", r"\bccl\b|collar"), ("TORQ", r"torque|\btq\b|\brpm\b"),
         ("PRES", r"pressure|\bspp\b|\bpsi\b")]
T = pd.read_parquet(M + "/cands_s2.parquet")[["id", "ya", "k", "ch", "s2", "paired", "counted", "prob"]]; G = {i: g for i, g in T.groupby("id")}

def typ(t):
    s = re.sub(r"[^a-z0-9 ]", " ", t.lower()); out = [n for n, rx in TYPES if re.search(rx, s)]
    return out

def one(f):
    wid = os.path.basename(f)[:-8]; d = pd.read_parquet(f); out = []
    if len(d) == 0 or wid not in G: return out
    d = d[(d.conf >= 0.3) & (d.text.str.count(r"[A-Za-z]") >= 2)]
    d["types"] = d.text.map(typ); d = d[d.types.map(len) > 0]
    if len(d) == 0: return [dict(id=wid, ch=-1, type="", n=0)]
    g = G[wid]; W = {int(w["ya"]): w for w in infer.load_dump(f"{M}/{wid}.npz")}; kch = {(int(r.ya), int(r.k)): int(r.ch) for r in g.itertuples()}
    yas = np.array(sorted(W))
    for r in d.itertuples():
        yc = (r.y0 + r.y1) / 2; j = np.searchsorted(yas, yc, side="right") - 1
        if j < 0: 
            for t in r.types: out.append(dict(id=wid, ch=-2, type=t, n=1, dist=np.nan, text=r.text))
            continue
        ya = int(yas[j]); w = W[ya]
        if yc >= ya + 1700 or len(w["prob"]) == 0:
            for t in r.types: out.append(dict(id=wid, ch=-2, type=t, n=1, dist=np.nan, text=r.text))
            continue
        lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); R = lo.shape[1]; rr = int(np.clip((yc - ya) // 2, 0, R - 1))
        a = max(0, rr - 12); b = min(R, rr + 13); pp = lo[:, a:b] >= 0; cx = np.where(pp, lo[:, a:b] + hi[:, a:b] + 0.5, np.nan)
        with np.errstate(all="ignore"):
            x = np.nanmedian(cx, 1)
        ok = np.isfinite(x) & (w["prob"] >= 0.2)
        if not ok.any():
            for t in r.types: out.append(dict(id=wid, ch=-2, type=t, n=1, dist=np.nan, text=r.text))
            continue
        dist = np.where(ok, np.maximum(0, np.maximum(r.x0 - x, x - r.x1)), 1e9); o = np.argsort(dist); k1 = int(o[0]); d1 = float(dist[k1]); d2 = float(dist[o[1]]) if len(o) > 1 else 1e9
        good = d1 <= DMAX and (d2 > 1.4 * d1 + 10)
        for t in r.types: out.append(dict(id=wid, ch=kch.get((ya, k1), -3) if good else -2, type=t, n=1, dist=d1, text=r.text))
    return out

if __name__ == "__main__":
    fs = sorted(glob.glob(OC + "/*.parquet"))
    with get_context("fork").Pool(8) as pool:
        res = [r for rr in pool.map(one, fs, chunksize=2) for r in rr]
    L = pd.DataFrame(res); L.to_parquet("/workspace/scratch/ocr/labels_val.parquet"); nw = len(fs)
    named = L[L.n > 0]; att = named[named.ch >= 0]
    print(f"wells read {nw} | wells with at least one curve-type word {named.id.nunique()} ({named.id.nunique() / nw:.2f}) | type words {len(named)} | attached to a curve {len(att)} ({len(att) / max(1, len(named)):.2f}) in {att.id.nunique()} wells")
    print("type words by type (boxes / wells):", {t: (int((named.type == t).sum()), int(named.id[named.type == t].nunique())) for t in named.type.value_counts().index[:22]})
    # chains: annotated / not, kept / not
    c = T[T.counted].copy(); c["kept"] = c.s2 >= 0.35; c["p"] = c.paired == 1
    ch = c.groupby(["id", "ch"]).agg(nw=("p", "size"), npair=("p", "sum"), nkept=("kept", "sum"), s2=("s2", "mean")).reset_index(); ch = ch[ch.nw >= 2]
    ch["ann"] = ch.npair >= 0.5 * ch.nw; ch["keptc"] = ch.nkept >= 0.5 * ch.nw
    lab = att.groupby(["id", "ch"]).type.agg(lambda v: v.value_counts().index[0]).rename("type").reset_index(); nlab = att.groupby(["id", "ch"]).size().rename("nlab").reset_index()
    ch = ch.merge(lab, on=["id", "ch"], how="left").merge(nlab, on=["id", "ch"], how="left"); rd = ch[ch.id.isin([os.path.basename(f)[:-8] for f in fs])]
    has = rd.type.notna()
    print(f"curves inside the scored zone (chains over >= 2 windows) in the wells read: {len(rd)} | with a name attached: {int(has.sum())} ({has.mean():.3f}) in {rd.id[has].nunique()} wells")
    print("P(annotated | name), curves in the zone:"); g = rd[has].groupby("type").agg(n=("ann", "size"), annotated=("ann", "mean"), kept=("keptc", "mean"), score=("s2", "mean")).sort_values("n", ascending=False); print(g.round(3).to_string())
    print(f"without a name: n {int((~has).sum())} | annotated {rd.ann[~has].mean():.3f} | kept {rd.keptc[~has].mean():.3f}")
    wrong_keep = rd[~rd.ann & rd.keptc & (rd.npair == 0)]; wrong_drop = rd[rd.ann & (rd.nkept == 0)]
    print(f"whole-curve mistakes in the wells read: kept but annotated nowhere {len(wrong_keep)} (with a name {int(wrong_keep.type.notna().sum())}: {wrong_keep.type.dropna().value_counts().to_dict()}) | annotated but dropped {len(wrong_drop)} (with a name {int(wrong_drop.type.notna().sum())}: {wrong_drop.type.dropna().value_counts().to_dict()})")
