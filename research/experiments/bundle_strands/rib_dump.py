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
MERGE_U = os.environ.get("MERGE_U", "0") == "1"           # exact-colour regions: colour strands + the unfiltered strands that pair with none of them
C_MIN = float(os.environ.get("C_MIN", 0.0)); U_MIN = float(os.environ.get("U_MIN", 0.0))       # insert colour strands / unfiltered partners only above these probs
U_TOL = float(os.environ.get("U_TOL", 3.0)); U_FMIN = float(os.environ.get("U_FMIN", 0.5)); U_PC = float(os.environ.get("U_PC", 0.3))
# TRANSPLANT=1: the base candidates stay (their scores and all their fields); a base candidate of the bundle that pairs
# one-to-one with a confident colour strand only takes over that strand's GEOMETRY.  Colour strands without a partner are
# appended as new candidates when their prob >= C_NEW.  Regions without exact colours are left to the base model.
TRANSPLANT = os.environ.get("TRANSPLANT", "0") == "1"; C_NEW = float(os.environ.get("C_NEW", 0.7))
TR_MODES = set(os.environ.get("TR_MODES", "").split(",")) - {""}     # scan modes in which the transplant is used; elsewhere (and in regions
                                                                    # without usable colour strands) the unfiltered strands of FB REPLACE the base candidates
MODES = set(os.environ.get("SUB_MODES", "").split(",")) - {""}        # e.g. rgb,rgba,pal: substitute only in wells of these scan modes
if MODES:
    REG = {i: v for i, v in REG.items() if MODE.get(i) in MODES}

def conv(lo, hi, cx0, zoom, W):
    """zoomed-crop cell intervals -> cells of the base grid (2 scan px); rows outside the scan become absent."""
    pres = lo >= 0
    a = cx0 + np.floor_divide(2 * lo.astype(np.int64), zoom); b = cx0 + np.floor_divide(2 * hi.astype(np.int64) + 1, zoom)
    pres &= (a >= 0) & (b <= W - 1)
    return np.where(pres, a // 2, -1).astype(np.int16), np.where(pres, b // 2, -1).astype(np.int16)

def strands_of(d, x0, x1, R, W):
    """Strands of one specialist file that belong to the region: >= 50 mask rows, >= 80 % of them inside [x0, x1]."""
    zoom = int(d["zoom"]); cx0 = int(d["cx0"]); sl = d["lo"]; sh = d["hi"]; sp = sl >= 0
    scen = cx0 + (sl.astype(np.float32) + sh + 1.0) / zoom - 0.5
    s_in = sp & (scen >= x0) & (scen <= x1); ns = sp.sum(1)
    keep = (ns >= 50) & (s_in.sum(1) >= 0.8 * ns) & (d["prob"] >= PS_MIN)
    return keep, scen, sp, zoom, cx0


def unpaired_u(ux, up, cx, cp, cprob):
    """Unfiltered strands that pair one-to-one with no confident colour strand (row-wise agreement within U_TOL px, F >= U_FMIN)."""
    from scipy.optimize import linear_sum_assignment
    cc = np.flatnonzero(cprob >= U_PC)
    if len(ux) == 0 or len(cc) == 0:
        return np.ones(len(ux), bool)
    F = np.zeros((len(ux), len(cc)))
    for i in range(len(ux)):
        hit = ((np.abs(ux[i][None] - cx[cc]) <= U_TOL) & up[i][None] & cp[cc]).sum(1).astype(float)
        P = hit / max(1, up[i].sum()); Rr = hit / np.maximum(1, cp[cc].sum(1)); F[i] = np.where(P + Rr > 0, 2 * P * Rr / np.maximum(P + Rr, 1e-9), 0)
    Ft = np.where(F >= U_FMIN, F, 0); r, c = linear_sum_assignment(-Ft); out = np.ones(len(ux), bool); out[r[Ft[r, c] >= U_FMIN]] = False
    return out


def pair_bc(bx, bp, cx, cp):
    """One-to-one pairs (base candidate, colour strand): row-wise agreement within U_TOL px, F >= U_FMIN."""
    from scipy.optimize import linear_sum_assignment
    if len(bx) == 0 or len(cx) == 0:
        return []
    F = np.zeros((len(bx), len(cx)))
    for i in range(len(bx)):
        hit = ((np.abs(bx[i][None] - cx) <= U_TOL) & bp[i][None] & cp).sum(1).astype(float)
        P = hit / max(1, bp[i].sum()); Rr = hit / np.maximum(1, cp.sum(1)); F[i] = np.where(P + Rr > 0, 2 * P * Rr / np.maximum(P + Rr, 1e-9), 0)
    Ft = np.where(F >= U_FMIN, F, 0); r, c = linear_sum_assignment(-Ft)
    pair_bc.last_F = F                                   # full agreement matrix of the last call (side features)
    return [(int(i), int(j)) for i, j in zip(r, c) if Ft[i, j] >= U_FMIN]


def one(wid):
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz"); z0 = np.load(f"{PRED}/{wid}.npz"); regs = REG.get(wid, {}); W = int(WID.get(wid, 10 ** 6))
        PRs = z0["PR"]; has_p = int(PRs.sum()) > 0; has_z = z0["zcol"].ndim == 2 and len(z0["zcol"]) == len(ws)
        # context rows are not returned by load_dump: slice them here
        ploA = z0["plo"]; phiA = z0["phi"]; off = 0
        o = dict(ya=[], yb=[], n=[], R=[], prob=[], msc=[], lo=[], hi=[], mult=[], qual=[], zfrac=[], src=[], endr=[], plo=[], phi=[], PR=[])
        stat = dict(id=wid, regions=0, regions_done=0, removed=0, added=0, n_in=0, n_out=0, fallback=0, u_added=0, transplanted=0); M = z0["mult"].shape[1] if z0["mult"].ndim == 2 else 1
        for wi, w in enumerate(ws):
            n = len(w["prob"]); R = w["lo"].shape[1] if n else int(z0["R"][wi]); pr = int(PRs[wi]) if has_p else 0
            plo = ploA[off: off + n * pr].reshape(n, pr) if has_p else np.zeros((n, 0), np.int16)
            phi = phiA[off: off + n * pr].reshape(n, pr) if has_p else np.zeros((n, 0), np.int16); off += n * pr
            keep = np.ones(n, bool); add = []; src_add = []; stat["n_in"] += n; trf = []
            Wlo = w["lo"].copy() if n else w["lo"]; Whi = w["hi"].copy() if n else w["hi"]; moved = np.zeros(n, bool)
            plo = plo.copy(); phi = phi.copy()
            if n and regs.get(w["ya"]):
                lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); pp = lo >= 0; cen = lo + hi + 0.5
                for (x0, x1) in regs[w["ya"]]:
                    stat["regions"] += 1; f = f"{SP}/{wid}/{w['ya']}_{x0}_{x1}.npz"
                    if not os.path.exists(f): continue
                    d = np.load(f)
                    use_tr = False
                    if TRANSPLANT and (not TR_MODES or MODE.get(wid) in TR_MODES) and "exact" in d.files and int(d["exact"]) == 1 and "col" in d.files \
                            and len(d["prob"]) and d["lo"].shape[1] == R:
                        kd, cen_d, pp_d, zoom_d, cx0_d = strands_of(d, x0, x1, R, W); kd &= d["prob"] >= U_PC
                        use_tr = bool(kd.any())
                    if not use_tr and FB and (TRANSPLANT or ("exact" in d.files and int(d["exact"]) == 0)):   # no colour strands to use: unfiltered strands instead
                        f2 = f"{FB}/{wid}/{w['ya']}_{x0}_{x1}.npz"
                        if not os.path.exists(f2): continue
                        d = np.load(f2); stat["fallback"] = stat.get("fallback", 0) + 1
                    elif not use_tr and TRANSPLANT:
                        continue
                    if use_tr:
                        ci = np.flatnonzero(kd); b_in = pp & (cen >= x0) & (cen <= x1); nb = pp.sum(1)
                        bi = np.flatnonzero((nb >= 1) & (b_in.sum(1) >= 0.8 * nb) & keep & ~moved)
                        prs = pair_bc(cen[bi], pp[bi], cen_d[ci], pp_d[ci]); used = set()
                        clo, chi = conv(d["lo"][ci], d["hi"][ci], cx0_d, zoom_d, W)
                        okp = has_p and "plo" in d.files and d["plo"].shape[1] == pr
                        if okp: cplo, cphi = conv(d["plo"][ci], d["phi"][ci], cx0_d, zoom_d, W)
                        Fm = getattr(pair_bc, "last_F", None) if len(bi) and len(ci) else None; mt = {i: j for i, j in prs}
                        nconf_b = int((w["prob"][bi] >= 0.5).sum()); nconf_c = int((d["prob"][ci] >= 0.5).sum())
                        for i in range(len(bi)):                 # side features of every base candidate of the region
                            j = mt.get(i, -1)
                            trf.append((int(w["ya"]), int(bi[i]), 1 if j >= 0 else 0, float(d["prob"][ci[j]]) if j >= 0 else 0.0,
                                        float(Fm[i, j]) if (j >= 0 and Fm is not None) else (float(Fm[i].max()) if Fm is not None and Fm.shape[1] else 0.0),
                                        nconf_c, nconf_b, len(ci), len(bi)))
                        for (i, j) in prs:
                            Wlo[bi[i]] = clo[j]; Whi[bi[i]] = chi[j]; moved[bi[i]] = True; used.add(j)
                            if okp: plo[bi[i]] = cplo[j]; phi[bi[i]] = cphi[j]
                        stat["regions_done"] += 1; stat["transplanted"] = stat.get("transplanted", 0) + len(prs)
                        new = np.array([j for j in range(len(ci)) if j not in used and d["prob"][ci[j]] >= C_NEW], np.int64)
                        if len(new):
                            q = d; sel = ci[new]; k = len(sel); src_add.append(np.full(k, 0, np.int8))
                            mu = q["mult"][sel].astype(np.float32) if "mult" in q.files else np.zeros((k, M), np.float32)
                            if mu.shape[1] != M: mu = np.pad(mu, ((0, 0), (0, max(0, M - mu.shape[1]))))[:, :M]
                            add.append(dict(prob=q["prob"][sel], msc=q["msc"][sel], lo=clo[new], hi=chi[new], mult=mu, qual=q["qual"][sel],
                                            zfrac=q["zfrac"][sel] if "zfrac" in q.files else np.ones(k, np.float32),
                                            endr=q["endr"][sel] if "endr" in q.files else np.zeros((k, R), np.uint8),
                                            plo=cplo[new] if okp else np.full((k, pr), -1, np.int16), phi=cphi[new] if okp else np.full((k, pr), -1, np.int16)))
                        continue
                    parts = []                                                       # (file, mask of its strands to insert, source code)
                    is_col = "exact" in d.files and int(d["exact"]) == 1 and "col" in d.files
                    if len(d["prob"]) and "lo" in d.files and d["lo"].shape[1] == R:
                        kd, cen_d, pp_d, _, _ = strands_of(d, x0, x1, R, W)
                        if is_col: kd &= d["prob"] >= C_MIN
                        if kd.any(): parts.append((d, kd, 0 if is_col else 2))
                    if MERGE_U and FB and "exact" in d.files and int(d["exact"]) == 1:      # exact-colour region: add what the colour pass missed
                        f2 = f"{FB}/{wid}/{w['ya']}_{x0}_{x1}.npz"
                        if os.path.exists(f2):
                            u = np.load(f2)
                            if len(u["prob"]) and "lo" in u.files and u["lo"].shape[1] == R:
                                ku, cen_u, pp_u, _, _ = strands_of(u, x0, x1, R, W)
                                if ku.any():
                                    if parts:
                                        iu = np.flatnonzero(ku); free = unpaired_u(cen_u[iu], pp_u[iu], cen_d[kd], pp_d[kd], d["prob"][kd])
                                        ku2 = np.zeros(len(ku), bool); ku2[iu[free]] = True
                                    else:
                                        ku2 = ku
                                    ku2 &= u["prob"] >= U_MIN
                                    if ku2.any(): parts.append((u, ku2, 1 if any(q[2] == 0 for q in parts) else 2)); stat["u_added"] = stat.get("u_added", 0) + int(ku2.sum())
                    if not parts: continue
                    b_in = pp & (cen >= x0) & (cen <= x1); nb = pp.sum(1)
                    keep &= ~((nb >= 1) & (b_in.sum(1) >= 0.8 * nb)); stat["regions_done"] += 1
                    for (q, s_keep, srcc) in parts:
                        zoom = int(q["zoom"]); cx0 = int(q["cx0"]); k = int(s_keep.sum()); src_add.append(np.full(k, srcc, np.int8))
                        clo, chi = conv(q["lo"][s_keep], q["hi"][s_keep], cx0, zoom, W)
                        if has_p and "plo" in q.files and q["plo"].shape[1] == pr:
                            cplo, cphi = conv(q["plo"][s_keep], q["phi"][s_keep], cx0, zoom, W)
                        else:
                            cplo = np.full((k, pr), -1, np.int16); cphi = np.full((k, pr), -1, np.int16)
                        mu = q["mult"][s_keep].astype(np.float32) if "mult" in q.files else np.zeros((k, M), np.float32)
                        if mu.shape[1] != M: mu = np.pad(mu, ((0, 0), (0, max(0, M - mu.shape[1]))))[:, :M]
                        add.append(dict(prob=q["prob"][s_keep], msc=q["msc"][s_keep], lo=clo, hi=chi, mult=mu, qual=q["qual"][s_keep],
                                        zfrac=q["zfrac"][s_keep] if "zfrac" in q.files else np.ones(k, np.float32),
                                        endr=q["endr"][s_keep] if "endr" in q.files else np.zeros((k, R), np.uint8), plo=cplo, phi=cphi))
            stat["removed"] += int((~keep).sum()); stat["added"] += int(sum(len(a["prob"]) for a in add))
            if trf:                                          # (ya, new index, matched, colour prob, agreement, counts) - only candidates that stay
                kk2 = np.cumsum(keep) - 1
                stat.setdefault("trf", []).extend((t_[0], int(kk2[t_[1]])) + t_[2:] for t_ in trf if keep[t_[1]])
            if moved.any():
                kk = np.cumsum(keep) - 1
                stat.setdefault("strands", []).extend((int(w["ya"]), int(kk[j]), 3) for j in np.flatnonzero(moved & keep))
            if add:
                stat.setdefault("wins", []).append((int(w["ya"]), int(keep.sum()), int(sum(len(a["prob"]) for a in add))))
                sc_ = np.concatenate(src_add); nk_ = int(keep.sum())
                stat.setdefault("strands", []).extend((int(w["ya"]), nk_ + j, int(sc_[j])) for j in range(len(sc_)))
            cat = lambda key, base: np.concatenate([base[keep]] + [a[key] for a in add]) if add else base[keep]
            prob = cat("prob", w["prob"]); k2 = len(prob); stat["n_out"] += k2
            o["ya"].append(w["ya"]); o["yb"].append(w["yb"]); o["n"].append(k2); o["R"].append(R); o["PR"].append(pr)
            o["prob"].append(prob); o["msc"].append(cat("msc", w["msc"])); o["lo"].append(cat("lo", Wlo).reshape(-1)); o["hi"].append(cat("hi", Whi).reshape(-1))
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
    if "trf" in d.columns:
        tf = [(r.id,) + tuple(x) for r in d.itertuples() if isinstance(r.trf, list) for x in r.trf]
        pd.DataFrame(tf, columns=["id", "ya", "k", "tr_matched", "tr_cprob", "tr_F", "tr_nc50", "tr_nb50", "tr_nc", "tr_nb"]).to_parquet(f"{OUT}/_trfeat.parquet"); d = d.drop(columns=["trf"])
    if "strands" in d.columns:                            # per inserted strand: its index in the window and its source
        st_ = [(r.id, a_, b_, c_) for r in d.itertuples() if isinstance(r.strands, list) for (a_, b_, c_) in r.strands]
        pd.DataFrame(st_, columns=["id", "ya", "k", "src"]).to_parquet(f"{OUT}/_substr.parquet"); d = d.drop(columns=["strands"])
    d.to_parquet(f"{OUT}/_sub.parquet")
    print(f"{len(ids)} wells | regions {int(d.regions.sum())}, substituted {int(d.regions_done.sum())} in {int((d.regions_done > 0).sum())} wells (geometry transplanted to {int(d.transplanted.sum())} base candidates; unfiltered fallback in {int(d.fallback.sum())} regions; unfiltered strands added beside colour strands {int(d.u_added.sum())}) | base candidates removed {int(d.removed.sum())}, specialist strands added {int(d.added.sum())} | candidates {int(d.n_in.sum())} -> {int(d.n_out.sum())} | {time.time() - t0:.0f}s")
    open(f"{OUT}/DONE", "w").write("ribbon substitution")
