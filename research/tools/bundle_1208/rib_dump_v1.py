"""Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the
specialist's strands (converted to the base grid: stride-2 cells of the full window).
  base candidate "of the bundle": >= 80 % of its rows have their centre inside the region [x0, x1]
  specialist strand kept:        >= 50 mask rows and >= 80 % of its rows inside the region
  a region where the specialist returns no such strand is left as it is.
  bash cpu.sh 8 rib_dump.py <base pred_dir> <regions.parquet> <specialist dir> <out_dir>   (side file: <out_dir>/_sub.parquet)"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer, data
PRED, REGF, SP, OUT = sys.argv[1:5]
FB = sys.argv[5] if len(sys.argv) > 5 else ""             # fallback specialist dir (unfiltered strands) for regions that are not drawn in exact colours
PS_MIN = float(os.environ.get("PS_MIN", 0.05))             # specialist strands below this prob are not inserted
_r = pd.read_parquet(REGF); _r = _r[_r.ok] if "ok" in _r.columns else _r
REG = {i: {ya: [(int(a), int(b)) for a, b in zip(q.x0, q.x1)] for ya, q in g.groupby("ya")} for i, g in _r.groupby("id")}
try:
    _w = pd.concat([data.wells_table()[["id", "W", "mode"]], data.test_table()[["id", "W", "mode"]]]); WID = dict(zip(_w.id, _w.W)); MODE = dict(zip(_w.id, _w["mode"]))
except Exception:
    WID = {}; MODE = {}
MODES = set(os.environ.get("SUB_MODES", "").split(",")) - {""}        # e.g. rgb,rgba,pal: substitute only in wells of these scan modes
if MODES:
    REG = {i: v for i, v in REG.items() if MODE.get(i) in MODES}

def conv(lo, hi, cx0, zoom, W):
    """zoomed-crop cell intervals -> cells of the base grid (2 scan px); rows outside the scan become absent."""
    pres = lo >= 0
    a = cx0 + np.floor_divide(2 * lo.astype(np.int64), zoom); b = cx0 + np.floor_divide(2 * hi.astype(np.int64) + 1, zoom)
    pres &= (a >= 0) & (b <= W - 1)
    return np.where(pres, a // 2, -1).astype(np.int16), np.where(pres, b // 2, -1).astype(np.int16)

def one(wid):
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz"); z0 = np.load(f"{PRED}/{wid}.npz"); regs = REG.get(wid, {}); W = int(WID.get(wid, 10 ** 6))
        PRs = z0["PR"]; has_p = int(PRs.sum()) > 0; has_z = z0["zcol"].ndim == 2 and len(z0["zcol"]) == len(ws)
        # context rows are not returned by load_dump: slice them here
        ploA = z0["plo"]; phiA = z0["phi"]; off = 0
        o = dict(ya=[], yb=[], n=[], R=[], prob=[], msc=[], lo=[], hi=[], mult=[], qual=[], zfrac=[], src=[], endr=[], plo=[], phi=[], PR=[])
        stat = dict(id=wid, regions=0, regions_done=0, removed=0, added=0, n_in=0, n_out=0, fallback=0); M = z0["mult"].shape[1] if z0["mult"].ndim == 2 else 1
        for wi, w in enumerate(ws):
            n = len(w["prob"]); R = w["lo"].shape[1] if n else int(z0["R"][wi]); pr = int(PRs[wi]) if has_p else 0
            plo = ploA[off: off + n * pr].reshape(n, pr) if has_p else np.zeros((n, 0), np.int16)
            phi = phiA[off: off + n * pr].reshape(n, pr) if has_p else np.zeros((n, 0), np.int16); off += n * pr
            keep = np.ones(n, bool); add = []; stat["n_in"] += n
            if n and regs.get(w["ya"]):
                lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); pp = lo >= 0; cen = lo + hi + 0.5
                for (x0, x1) in regs[w["ya"]]:
                    stat["regions"] += 1; f = f"{SP}/{wid}/{w['ya']}_{x0}_{x1}.npz"
                    if not os.path.exists(f): continue
                    d = np.load(f)
                    if FB and "exact" in d.files and int(d["exact"]) == 0:          # not an exact-colour region: unfiltered strands instead
                        f2 = f"{FB}/{wid}/{w['ya']}_{x0}_{x1}.npz"
                        if not os.path.exists(f2): continue
                        d = np.load(f2); stat["fallback"] = stat.get("fallback", 0) + 1
                    if len(d["prob"]) == 0 or "lo" not in d.files or d["lo"].shape[1] != R: continue
                    zoom = int(d["zoom"]); cx0 = int(d["cx0"]); sl = d["lo"]; sh = d["hi"]; sp = sl >= 0
                    scen = cx0 + (sl.astype(np.float32) + sh + 1.0) / zoom - 0.5
                    s_in = sp & (scen >= x0) & (scen <= x1); ns = sp.sum(1)
                    s_keep = (ns >= 50) & (s_in.sum(1) >= 0.8 * ns) & (d["prob"] >= PS_MIN)
                    if not s_keep.any(): continue
                    b_in = pp & (cen >= x0) & (cen <= x1); nb = pp.sum(1)
                    keep &= ~((nb >= 1) & (b_in.sum(1) >= 0.8 * nb)); stat["regions_done"] += 1
                    clo, chi = conv(sl[s_keep], sh[s_keep], cx0, zoom, W); k = int(s_keep.sum())
                    if has_p and "plo" in d.files and d["plo"].shape[1] == pr:
                        cplo, cphi = conv(d["plo"][s_keep], d["phi"][s_keep], cx0, zoom, W)
                    else:
                        cplo = np.full((k, pr), -1, np.int16); cphi = np.full((k, pr), -1, np.int16)
                    mu = d["mult"][s_keep].astype(np.float32) if "mult" in d.files else np.zeros((k, M), np.float32)
                    if mu.shape[1] != M: mu = np.pad(mu, ((0, 0), (0, max(0, M - mu.shape[1]))))[:, :M]
                    add.append(dict(prob=d["prob"][s_keep], msc=d["msc"][s_keep], lo=clo, hi=chi, mult=mu, qual=d["qual"][s_keep],
                                    zfrac=d["zfrac"][s_keep] if "zfrac" in d.files else np.ones(k, np.float32),
                                    endr=d["endr"][s_keep] if "endr" in d.files else np.zeros((k, R), np.uint8), plo=cplo, phi=cphi))
            stat["removed"] += int((~keep).sum()); stat["added"] += int(sum(len(a["prob"]) for a in add))
            if add: stat.setdefault("wins", []).append((int(w["ya"]), int(keep.sum()), int(sum(len(a["prob"]) for a in add))))
            cat = lambda key, base: np.concatenate([base[keep]] + [a[key] for a in add]) if add else base[keep]
            prob = cat("prob", w["prob"]); k2 = len(prob); stat["n_out"] += k2
            o["ya"].append(w["ya"]); o["yb"].append(w["yb"]); o["n"].append(k2); o["R"].append(R); o["PR"].append(pr)
            o["prob"].append(prob); o["msc"].append(cat("msc", w["msc"])); o["lo"].append(cat("lo", w["lo"]).reshape(-1)); o["hi"].append(cat("hi", w["hi"]).reshape(-1))
            o["mult"].append(cat("mult", w["mult"].astype(np.float32).reshape(n, -1)[:, :M] if n else np.zeros((0, M), np.float32)))
            o["qual"].append(cat("qual", w["qual"])); o["zfrac"].append(cat("zfrac", w["zfrac"]))
            o["src"].append(np.concatenate([np.asarray(w["src"], np.int8)[keep], np.zeros(k2 - int(keep.sum()), np.int8)]))
            o["endr"].append(cat("endr", w["endr"]).reshape(-1)); o["plo"].append(cat("plo", plo).reshape(-1)); o["phi"].append(cat("phi", phi).reshape(-1))
            # which candidates of the new window come from the specialist (side information for later analysis)
        c = lambda key, dt: np.concatenate(o[key]).astype(dt) if o[key] else np.zeros(0, dt)
        os.makedirs(OUT, exist_ok=True); tmp = f"{OUT}/{wid}.npz.part.npz"
        np.savez_compressed(tmp, ya=np.asarray(o["ya"], np.int64), yb=np.asarray(o["yb"], np.int64), n=np.asarray(o["n"], np.int64), R=np.asarray(o["R"], np.int64),
                            prob=c("prob", np.float32), msc=c("msc", np.float32), lo=c("lo", np.int16), hi=c("hi", np.int16),
                            mult=(np.concatenate(o["mult"]) if o["mult"] else np.zeros((0, M))).astype(np.float16), qual=c("qual", np.float32), zfrac=c("zfrac", np.float32),
                            src=c("src", np.int8), endr=c("endr", np.uint8), zcol=z0["zcol"], plo=c("plo", np.int16) if has_p else np.zeros(0, np.int16),
                            phi=c("phi", np.int16) if has_p else np.zeros(0, np.int16), PR=np.asarray(o["PR"], np.int64))
        os.replace(tmp, f"{OUT}/{wid}.npz")
        return stat
    except Exception:
        import traceback
        return dict(id=wid, err=traceback.format_exc()[-600:])

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    d = pd.DataFrame(res); os.makedirs(OUT, exist_ok=True)
    if "err" in d.columns and d.err.notna().any():
        print("errors", int(d.err.notna().sum())); print(d.err.dropna().iloc[0]); d = d[d.err.isna()]
    if "wins" in d.columns:                               # per substituted window: candidates 0..n_keep-1 are base, the rest specialist strands
        ww = [(r.id, a_, b_, c_) for r in d.itertuples() if isinstance(r.wins, list) for (a_, b_, c_) in r.wins]
        pd.DataFrame(ww, columns=["id", "ya", "n_keep", "n_add"]).to_parquet(f"{OUT}/_subwin.parquet"); d = d.drop(columns=["wins"])
    d.to_parquet(f"{OUT}/_sub.parquet")
    print(f"{len(ids)} wells | regions {int(d.regions.sum())}, substituted {int(d.regions_done.sum())} in {int((d.regions_done > 0).sum())} wells (unfiltered fallback in {int(d.fallback.sum())} regions) | base candidates removed {int(d.removed.sum())}, specialist strands added {int(d.added.sum())} | candidates {int(d.n_in.sum())} -> {int(d.n_out.sum())} | {time.time() - t0:.0f}s")
    open(f"{OUT}/DONE", "w").write("ribbon substitution")
