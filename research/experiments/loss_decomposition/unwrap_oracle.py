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
    outs = {"base": [], "add": [], "move": []}; nmod = 0
    for w in ws:
        p = np.array([km.get((w["ya"], k), 0.0) for k in range(len(w["prob"]))], np.float32)
        w0 = dict(w); w0["prob"] = p
        outs["base"].append(infer.window_curves(w0, tau=0.35, use_mult=False, **DKW))
        dd = det[det.ya == w["ya"]]
        if len(dd) == 0:
            outs["add"].append(outs["base"][-1]); outs["move"].append(outs["base"][-1]); continue
        lo = w["lo"].astype(np.float32).copy(); hi = w["hi"].astype(np.float32).copy(); lo_m = lo.copy(); hi_m = hi.copy()
        ex_lo = []; ex_hi = []
        for r in dd.itertuples():
            pr, med = par_rows(w, curves, int(r.g), int(r.cand))
            if pr is None or pr.sum() < 25 or abs(med) < 30: continue
            a = np.full(lo.shape[1], -1.0, np.float32); b = np.full(lo.shape[1], -1.0, np.float32)
            a[pr] = lo[int(r.cand)][pr] + med / 2.0; b[pr] = hi[int(r.cand)][pr] + med / 2.0
            ok = pr & (lo[int(r.cand)] >= 0); a[~ok] = -1.0; b[~ok] = -1.0; a = np.where(ok, np.maximum(a, 0.0), -1.0)
            ex_lo.append(a); ex_hi.append(b); lo_m[int(r.cand)][ok] = -1.0; hi_m[int(r.cand)][ok] = -1.0; nmod += 1
        if not ex_lo:
            outs["add"].append(outs["base"][-1]); outs["move"].append(outs["base"][-1]); continue
        for name, L, H in (("add", lo, hi), ("move", lo_m, hi_m)):
            w2 = {k_: v_ for k_, v_ in w.items() if k_ in ("ya", "yb")}
            w2["lo"] = np.concatenate([L, np.stack(ex_lo)]); w2["hi"] = np.concatenate([H, np.stack(ex_hi)]); w2["prob"] = np.concatenate([p, np.ones(len(ex_lo), np.float32)])
            outs[name].append(infer.window_curves(w2, tau=0.35, use_mult=False, **DKW))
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
    d = pd.DataFrame(rows).set_index("id"); d["mode"] = W.loc[d.index, "mode"]; d.to_parquet("/workspace/scratch/lift/unwrap_oracle.parquet")
    d["best"] = d[["base", "add", "move"]].max(1)
    P = data.TEST_MODE_P
    for c in ("base", "add", "move", "best"):
        s = d[c].dropna(); by = s.groupby(d.loc[s.index, "mode"]).mean(); rew = sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
        print(f"[{c:5s}] plain {s.mean():.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index))
    m = d[d.nmod > 0]; print(f"wells touched: {len(m)} | their mean: base {m.base.mean():.3f} -> add {m['add'].mean():.3f} / move {m.move.mean():.3f} / best {m.best.mean():.3f} | {time.time() - t0:.0f}s")
    m = m.assign(gain=m.best - m.base).sort_values("gain", ascending=False); pd.set_option("display.width", 200)
    print(m[["mode", "nmod", "base", "add", "move", "gain"]].head(30).round(3).to_string())
