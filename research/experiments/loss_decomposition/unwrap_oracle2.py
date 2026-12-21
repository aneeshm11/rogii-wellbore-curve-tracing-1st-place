"""ORACLE: what is it worth to know where the annotation is a sideways-shifted copy of a traced curve?
Variants (official metric, b12, production candidates and decisions, new decoder):
  base : production
  add  : every detected stretch is ADDED as a new curve at the annotated offset (the traced original stays as it is)
  move : the stretch is MOVED: its rows are removed from the traced candidate and emitted at the annotated offset
Detections with |dx| below MIN_DX or coming from the montage / unregistered wells are skipped."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, imio, infer, mt
import stage2
PRED = "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", "s2"]); GS = {i: g for i, g in T.groupby("id")}
DET = pd.read_parquet("/workspace/scratch/lift/shiftcopy.parquet"); DET = DET[DET.cand >= 0]
SKIP = set(os.environ.get("SKIP", "fff8a87b").split(","))
DKW = {k: v for k, v in stage2.DEC.items() if k not in ("recolor", "ribbon", "cut_file", "cut_min", "cut_x")}
sys.path.insert(0, "/workspace/scratch/lift"); import shiftcopy as sc

def par_rows(w, curves, gi, c):
    """cell-row mask (n_rows,) of candidate c that runs parallel to annotated curve gi, and the offset in px."""
    ya = int(w["ya"]); lo, hi = sc.gt_rows([curves[gi]], ya, ya + 1600)[0]
    clo = np.repeat(w["lo"][c].astype(np.float32), 2)[:1600]; chi = np.repeat(w["hi"][c].astype(np.float32), 2)[:1600]
    if len(clo) < 1600: clo = np.pad(clo, (0, 1600 - len(clo)), constant_values=-1); chi = np.pad(chi, (0, 1600 - len(chi)), constant_values=-1)
    pres = clo >= 0; cl = np.where(pres, clo * 2.0, np.nan); ch = np.where(pres, chi * 2.0 + 1.0, np.nan)
    m = ~np.isnan(lo) & pres; gmid = (lo + hi) / 2; cmid = (cl + ch) / 2
    ok = m & ((hi - lo) <= 12) & ((ch - cl) <= 12)
    if ok.sum() < 30: return None, 0.0
    d = gmid - cmid; med = float(np.median(d[ok & (np.abs(d) >= 30)])) if (ok & (np.abs(d) >= 30)).sum() else 0.0
    par = m & (np.abs(d - med) <= 6.0)                                # all rows that follow the annotation at this offset (wide rows too)
    n = len(w["lo"][c]); pr = np.zeros(n, bool); r = np.flatnonzero(par) // 2; pr[r[r < n]] = True
    return pr, med

def one(wid):
    curves, zone = imio.load_ann(wid); ws = infer.load_dump(f"{PRED}/{wid}.npz"); g = GS.get(wid)
    km = {(int(r.ya), int(r.k)): float(r.s2) for r in g.itertuples()} if g is not None else {}
    det = DET[DET.id == wid] if wid not in SKIP else DET.iloc[:0]
    outs = {"base": [], "v1": [], "v2": [], "v3": []}; nmod = 0
    for w in ws:
        p = np.array([km.get((w["ya"], k), 0.0) for k in range(len(w["prob"]))], np.float32)
        w0 = dict(w); w0["prob"] = p
        outs["base"].append(infer.window_curves(w0, tau=0.35, use_mult=False, **DKW))
        dd = det[det.ya == w["ya"]]
        if len(dd) == 0:
            for n_ in ("v1", "v2", "v3"): outs[n_].append(outs["base"][-1])
            continue
        lo = w["lo"].astype(np.float32).copy(); hi = w["hi"].astype(np.float32).copy()
        L1, H1 = lo.copy(), hi.copy(); L3, H3 = lo.copy(), hi.copy(); p3 = p.copy(); ex_lo = []; ex_hi = []; done = False
        for r in dd.sort_values("par", ascending=False).itertuples():
            c = int(r.cand); pr, med = par_rows(w, curves, int(r.g), c)
            if pr is None or pr.sum() < 25 or abs(med) < 30: continue
            ok = pr & (lo[c] >= 0); done = True; nmod += 1
            if p[c] >= 0.35:                                   # kept candidate: the stretch is shifted inside the same curve
                for L, H in ((L1, H1), (L3, H3)):
                    L[c][ok] = np.maximum(L[c][ok] + med / 2.0, 0.0); H[c][ok] = np.maximum(H[c][ok] + med / 2.0, 0.0)
            else:                                              # dropped candidate: v2 adds only the shifted rows as a curve, v3 revives the whole candidate with the stretch shifted
                a = np.full(lo.shape[1], -1.0, np.float32); b_ = np.full(lo.shape[1], -1.0, np.float32)
                a[ok] = np.maximum(lo[c][ok] + med / 2.0, 0.0); b_[ok] = np.maximum(hi[c][ok] + med / 2.0, 0.0); ex_lo.append(a); ex_hi.append(b_)
                L3[c][ok] = np.maximum(L3[c][ok] + med / 2.0, 0.0); H3[c][ok] = np.maximum(H3[c][ok] + med / 2.0, 0.0); p3[c] = 1.0
        if not done:
            for n_ in ("v1", "v2", "v3"): outs[n_].append(outs["base"][-1])
            continue
        base_keys = {k_: v_ for k_, v_ in w.items() if k_ in ("ya", "yb")}
        w1 = dict(base_keys); w1["lo"] = L1; w1["hi"] = H1; w1["prob"] = p
        outs["v1"].append(infer.window_curves(w1, tau=0.35, use_mult=False, **DKW))
        w2 = dict(base_keys); w2["lo"] = np.concatenate([L1, np.stack(ex_lo)]) if ex_lo else L1; w2["hi"] = np.concatenate([H1, np.stack(ex_hi)]) if ex_lo else H1
        w2["prob"] = np.concatenate([p, np.ones(len(ex_lo), np.float32)]) if ex_lo else p
        outs["v2"].append(infer.window_curves(w2, tau=0.35, use_mult=False, **DKW))
        w3 = dict(base_keys); w3["lo"] = L3; w3["hi"] = H3; w3["prob"] = p3
        outs["v3"].append(infer.window_curves(w3, tau=0.35, use_mult=False, **DKW))
    res = {}
    for name in outs:
        pc = json.loads(mt.curves_to_json(infer.pack(outs[name])[:300])); pc = [[np.asarray(q, float) for q in _split(c)] for c in pc]
        res[name] = mt.well_score(curves, pc, zone)
    return wid, res, nmod

def _split(c):
    parts, cur = [], []
    for q in c:
        if q is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else: cur.append(q)
    if len(cur) >= 2: parts.append(cur)
    return parts

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(GS)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    W = data.wells_table().set_index("id"); rows = [dict(id=i, nmod=n, **r) for i, r, n in res]
    d = pd.DataFrame(rows).set_index("id"); d["mode"] = W.loc[d.index, "mode"]; d.to_parquet("/workspace/scratch/lift/unwrap_oracle2.parquet")
    d["best"] = d[["base", "v1", "v2", "v3"]].max(1)
    P = data.TEST_MODE_P
    for c in ("base", "v1", "v2", "v3", "best"):
        s = d[c].dropna(); by = s.groupby(d.loc[s.index, "mode"]).mean(); rew = sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
        print(f"[{c:5s}] plain {s.mean():.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index))
    m = d[d.nmod > 0]; print(f"wells touched: {len(m)} | their mean: base {m.base.mean():.3f} -> v1 {m.v1.mean():.3f} / v2 {m.v2.mean():.3f} / v3 {m.v3.mean():.3f} / best {m.best.mean():.3f} | {time.time() - t0:.0f}s")
    m = m.assign(gain=m.best - m.base).sort_values("gain", ascending=False); pd.set_option("display.width", 200)
    print(m[["mode", "nmod", "base", "v1", "v2", "v3", "gain"]].head(34).round(3).to_string()); print("wells where the best variant loses nothing but v1 loses:", int((m.v1 < m.base - 0.002).sum()), "| v1 gains > 0.002:", int((m.v1 > m.base + 0.002).sum()))
