"""12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve.
Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between the alternative
and the kept path (2 px each), "Lmin": rows, "pad": rows of the source's own path kept on both sides (so that the part is >= 50 px), "cls":
"all" | "abs" (only rows the kept path lacks) | "dev" (only rows where both exist)}.     alt_var.py '<json list of specs>'  (env as variants_g1)"""
import sys, os, json, time
sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V
L = V.L
ALTDIR = os.environ.get("ALTDIR", "/workspace/scratch/fx/alt12")
_C = {"wid": None}
SKIP = set(open(os.environ["ALT_SKIP"]).read().split()) if os.environ.get("ALT_SKIP") else set()      # wells whose candidates come from another run (single-copy override)
_mod0 = V.modify
STAT = {}


def alt_load(wid):
    if _C["wid"] != wid:
        _C.clear(); _C["wid"] = wid; p = f"{ALTDIR}/{wid}.npz"
        if os.path.exists(p) and wid not in SKIP:
            z = np.load(p); _C["idx"] = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["ya"], z["k"]))}
            _C["lo"] = z["lo"]; _C["hi"] = z["hi"]; _C["jp"] = z["jp"]
        else:
            _C["idx"] = {}
    return _C


_Q = {}


def conf_of(wid, d):
    if _Q.get("wid") != wid:
        _Q.clear(); _Q["wid"] = wid; p = f"{d}/{wid}.npz"; _Q["m"] = {}
        if os.path.exists(p):
            z = np.load(p); q = z["q"]; _Q["m"] = {(int(a), int(b)): q[i] for i, (a, b) in enumerate(zip(z["ya"], z["k"]))}
    return _Q["m"]


_K = {}
_R = {}
_J = {}


OPT = ((0.25, 16.0), (0.35, 32.0), (0.45, 64.0))            # stroke half-length = clip(f x width, 1, cap)


def rank_of(wid, rk):
    """{(ya, k): (rows, p [n, options])} for one well; rk: {"feat": feature dir (ya, k, row), "p": [dir of every option]}"""
    key = (wid, rk["feat"], tuple(rk["p"]))
    if _K.get("key") != key:
        _K.clear(); _K["key"] = key; _K["m"] = {}; f = f"{rk['feat']}/{wid}.npz"
        if os.path.exists(f) and wid not in SKIP:
            z = np.load(f); g = z["ya"].astype(np.int64) * 1000 + z["k"]; r = z["row"]; q = np.column_stack([np.load(f"{d}/{wid}.npy") for d in rk["p"]]); e = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
            if len(g): _K["m"] = {(int(g[x] // 1000), int(g[x] % 1000)): (r[x:y], q[x:y]) for x, y in zip(e[:-1], e[1:])}
    return _K["m"]


def dots_rank(w, k, ya, spec, plen, rows, pr, rk):
    """strokes on the rows with the best expected hit share; per row the stroke length with the best (hit share - c0 / half-length), c0 = price of a vertex"""
    lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32); K = float(spec["K"]); D = float(spec.get("dot_len", 400)); T_ = K * plen
    if K <= 0 or len(rows) < int(spec.get("min_rows", 10)): return []
    if rk.get("home") is not None:                               # strokes stay inside the curve's usual x-range (quantiles of its row centres): an excursion may lie in another track's zone
        ok_ = lo >= 0; cen = lo[ok_] + hi[ok_] + 0.5; qa, qb = np.quantile(cen, [float(rk["home"]), 1.0 - float(rk["home"])]); cx_ = lo[rows] + hi[rows] + 0.5; m_ = (cx_ >= qa - 2) & (cx_ <= qb + 2)
        if m_.sum() >= max(10, int(0.1 * len(rows))): rows = rows[m_]; pr = pr[m_]
    if int(k) in _FLAG:
        cx_ = lo[rows] + hi[rows] + 0.5; m_ = (cx_ >= _FLAG[int(k)][0] + 1) & (cx_ <= _FLAG[int(k)][1] - 1)
        if m_.sum() >= 10: rows = rows[m_]; pr = pr[m_]
    wd = (hi[rows] - lo[rows]) * 2.0; opt = rk.get("opt", list(range(pr.shape[1]))); A = np.column_stack([np.maximum(1.0, np.minimum(OPT[o][1], OPT[o][0] * wd)) for o in opt]); S = pr - float(rk.get("c0", 0.02)) / A
    j = S.argmax(1); n_ = np.arange(len(rows)); sc = S[n_, j]; a = A[n_, j]; ntot = len(rows)
    if rk.get("con"):                                            # all strokes inside one contiguous part (share con of the curve's height), the one whose best rows score highest
        fr_ = float(rk["con"]); okr = np.flatnonzero(lo >= 0); r0_, r1_ = int(okr[0]), int(okr[-1]) + 1; sp_ = fr_ * (r1_ - r0_); top_ = float(rk.get("top", 0.25)); best_ = None; sg_ = -1.0 if rk.get("cworst") else 1.0
        for a0_ in np.linspace(r0_, r1_ - sp_, int(rk.get("cstep", 9))):
            m_ = (rows >= a0_) & (rows < a0_ + sp_); n_in = int(m_.sum())
            if n_in < max(6, 0.4 * fr_ * ntot): continue
            v_ = sg_ * float(np.sort(sc[m_])[::-1][:max(1, int(np.ceil(top_ * n_in)))].mean())
            if best_ is None or v_ > best_[0]: best_ = (v_, m_)
        if best_ is not None: m_ = best_[1]; rows = rows[m_]; sc = sc[m_]; a = a[m_]
    o = np.argsort(-sc, kind="stable"); nmax = max(1, int(np.ceil(float(rk.get("ctop", rk.get("top", 0.25))) * len(rows)))); n = max(1, int(round(T_ / D)))
    if rk.get("agam"):                                           # wide strokes cost fewer bytes per point: more of them
        T_ *= min(3.0, max(0.33, (float(a[o[:nmax]].mean()) / float(rk.get("aref", 8.0))) ** float(rk["agam"]))); n = max(1, int(round(T_ / D)))
    if n <= nmax: o = o[:n]; per = D
    else: o = o[:nmax]; per = max(50.0, min(float(spec.get("max_dot", 2000.0)), T_ / nmax))
    o = np.sort(o); cx = lo[rows[o]] + hi[rows[o]] + 0.5; cy = ya + 0.9 + 2.0 * rows[o]; out = []
    for x, y, a_ in zip(cx, cy, a[o]):
        t = int(np.ceil(per / (2 * a_))); xs = np.where(np.arange(t + 1) % 2 == 0, x - a_, x + a_); out.append(np.rint(np.column_stack([xs, np.full(t + 1, y)])).astype(np.int64))
    return out


_T = {}


def thin_of(wid, th):
    """{(ya, k): (rows, p)} of the thin-row ranker for one well"""
    if _T.get("key") != (wid, th["p"]):
        _T.clear(); _T["key"] = (wid, th["p"]); _T["m"] = {}; ff = f"{th['feat']}/{wid}.npz"
        if os.path.exists(ff) and wid not in SKIP:
            z = np.load(ff); g = z["ya"].astype(np.int64) * 1000 + z["k"]; r_ = z["row"]; q_ = np.load(f"{th['p']}/{wid}.npy"); e = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
            if len(g): _T["m"] = {(int(g[x] // 1000), int(g[x] % 1000)): (r_[x:y], q_[x:y]) for x, y in zip(e[:-1], e[1:])}
    return _T["m"]


def dots_thin(w, k, ya, plen, K, rows, pr, th):
    """strokes ALONG the line for curves without sideways rows: cells of 8 ranked rows (24 rows, 48 px), the best share `top` of them is drawn back and forth"""
    lo = w["lo"][k].astype(np.float64); hi = w["hi"][k].astype(np.float64); n = len(rows) // 8
    if n < 2 or K <= 0: return []
    cells = []
    for t in range(n):
        r0, r1 = int(rows[8 * t]), int(rows[8 * t + 7]); sl = slice(r0, r1 + 1); c = lo[sl] + hi[sl] + 0.5
        if r1 - r0 > 27 or (lo[sl] < 0).any() or np.abs(np.diff(c)).max() > 8: continue
        if int(k) in _FLAG and (c.min() < _FLAG[int(k)][0] or c.max() > _FLAG[int(k)][1]): continue
        cells.append((float(pr[8 * t:8 * t + 8].mean()), np.column_stack([c, ya + 0.9 + 2.0 * np.arange(r0, r1 + 1)])))
    if len(cells) < 2: return []
    cells.sort(key=lambda t: -t[0]); m = max(2, int(np.ceil(float(th.get("top", 0.25)) * len(cells)))); cells = cells[:m]; Ls = [float(np.hypot(*np.diff(q, axis=0).T).sum()) for _, q in cells]; T_ = K * plen; out = []
    for (_, q), l in zip(cells, Ls):
        s_ = L.geom.simplify(q, 0.75); s_ = np.rint(s_).astype(np.int64); passes = max(1, int(round(T_ / sum(Ls)))); seq = [s_ if j % 2 == 0 else s_[::-1] for j in range(passes)]; pts = [seq[0]] + [x[1:] for x in seq[1:]]; out.append(np.concatenate(pts))
    return out


def alt_runs(lo0, hi0, AL, AH, a):
    """-> list of (source j, first row, last row + 1, mean support) of accepted deviating runs, and the pairwise distances"""
    p0 = lo0 >= 0; P = AL >= 0; J, R = AL.shape
    d0 = np.maximum(0, np.maximum(lo0[None] - AH, AL - hi0[None])); d0[:, ~p0] = 99
    cls = a.get("cls", "all"); fl = P & (d0 >= int(a.get("dmin", 3)))
    if cls == "abs": fl &= ~p0[None]
    elif cls == "dev": fl &= p0[None]
    if not fl.any(): return []
    dJ = np.maximum(0, np.maximum(AL[:, None] - AH[None], AL[None] - AH[:, None])); near = (dJ <= 1) & P[:, None] & P[None]
    sup = near.sum(1); cov = np.zeros((J, R), bool); out = []; Lm = int(a.get("Lmin", 4)); smin = int(a.get("smin", 2)); smax = int(a.get("smax", 99))
    order = np.argsort(-(fl & (sup >= smin)).sum(1), kind="stable")
    for j in order:
        g = fl[j] & (sup[j] >= smin) & (sup[j] <= smax) & ~cov[j]
        if not g.any(): continue
        e = np.flatnonzero(np.diff(np.r_[0, g.astype(np.int8), 0])); runs = [[x, y] for x, y in zip(e[::2], e[1::2])]
        m = [runs[0]]
        for x, y in runs[1:]:
            if x - m[-1][1] <= 2: m[-1][1] = y
            else: m.append([x, y])
        for x, y in m:
            if y - x < Lm: continue
            out.append((int(j), int(x), int(y), float(sup[j, x:y].mean())))
            cov[:, x:y] |= dJ[j][:, x:y] <= 2
    return out


_S = {}
_FLAG = {}                                                         # window being drawn: curve -> allowed x-range (track-edge strips in split mode)


def clip_x(parts, a, b):
    """polylines cut to a <= x <= b (crossing segments end on the border); strokes are kept only when they lie inside as a whole"""
    out = []
    for p in parts:
        q = np.asarray(p, float); x = q[:, 0]; ok = (x >= a) & (x <= b)
        if ok.all(): out.append(p); continue
        if len(q) > 3 and np.abs(q[:, 1] - q[0, 1]).max() < 0.5: continue                       # a horizontal stroke that touches the strip
        cur = []
        for i in range(len(q)):
            if i:
                p0, p1 = q[i - 1], q[i]; dx = p1[0] - p0[0]; t = sorted(((c - p0[0]) / dx) for c in (a, b) if dx and 0 < (c - p0[0]) / dx < 1)
                for u in t:
                    pt = p0 + u * (p1 - p0); cur.append(pt)
                    inside_after = a - 1e-6 <= (p0 + min(1.0, u + 1e-6) * (p1 - p0))[0] <= b + 1e-6
                    if not inside_after:
                        if len(cur) >= 2: out.append(np.array(cur))
                        cur = []
                    else: cur = [pt]
            if ok[i]: cur.append(q[i])
        if len(cur) >= 2: out.append(np.array(cur))
    return out


def comb_x(parts, a, b, lim=46.0, need=52.0, ta=None, tb=None):
    """polylines that keep their path outside a <= x <= b in pieces whose run beyond the border stays under lim px (a run of 50 px beyond it counts as a curve of the neighbouring
    track); a piece lying wholly beyond the border gets a level leg back across it, so that it is long enough to count for the curve's own track.  ta, tb: the path is held at these x"""
    out = []; dep = lambda t: max(0.0, a - t[0], t[0] - b)
    for p_ in parts:
        q = np.array(p_, float); x = q[:, 0]
        if ((x >= a) & (x <= b)).all(): out.append(p_); continue
        if ta is not None or tb is not None: q[:, 0] = np.clip(x, -1e18 if ta is None else ta, 1e18 if tb is None else tb)
        cur, run, free = [q[0]], 0.0, 0.0                                                       # points of the piece, length of the present run beyond the border, length inside
        for i in range(1, len(q) + 1):
            if i < len(q):
                p0, p1 = q[i - 1], q[i]; dx = p1[0] - p0[0]; ts = [0.0] + sorted(t for t in (((c - p0[0]) / dx) for c in (a, b)) if 0.0 < t < 1.0) + [1.0] if dx else [0.0, 1.0]
            else: ts = [0.0]
            for u, v in zip(ts[:-1], ts[1:]):
                s0, s1 = p0 + u * (p1 - p0), p0 + v * (p1 - p0); L_ = float(np.hypot(*(s1 - s0))); mid = (s0 + s1) / 2
                if L_ == 0.0: continue
                if dep(mid) == 0.0: cur.append(s1); run = 0.0; free += L_; continue
                go = (s1[0] - s0[0]) / L_ * (1.0 if mid[0] > b else -1.0); pos = 0.0
                while pos < L_ - 1e-9:
                    here = s0 + pos / L_ * (s1 - s0)
                    room = lim - run if free >= 2.0 else (lim - run - dep(here)) / (1.0 + max(0.0, go))             # a piece that began beyond the border must still be able to go back
                    if room >= L_ - pos: cur.append(s1); run += L_ - pos; break
                    if room >= 1.0: pos += room; run += room; here = s0 + pos / L_ * (s1 - s0); cur.append(here)
                    elif free < 2.0 and run < 2.0: pos2 = min(L_, pos + 3.0); run += pos2 - pos; pos = pos2; here = s0 + pos / L_ * (s1 - s0); cur.append(here)      # deeper than the limit allows: smallest step
                    if free < 2.0: d = dep(here); cur.append(np.array([(b - max(2.0, need - run - d)) if here[0] > b else (a + max(2.0, need - run - d)), here[1]]))
                    out.append(np.array(cur)); cur, run, free = [here], 0.0, 0.0
        if len(cur) >= 2:
            if free < 2.0 and run >= 10.0: t = cur[-1]; d = dep(t); cur.append(np.array([(b - max(2.0, need - run - d)) if t[0] > b else (a + max(2.0, need - run - d)), t[1]]))
            out.append(np.array(cur))
    return out


def rest_x(parts, a, b, lim):
    """strokes and filled stretches of a curve with a flagged strip: level strokes stay when their centre is inside; strokes along the line lose the part beyond; filled stretches are split like the curve"""
    out = []
    for p_ in parts:
        q = np.asarray(p_, float)
        if np.abs(q[:, 1] - q[0, 1]).max() < 0.5:
            if a <= (q[:, 0].min() + q[:, 0].max()) / 2 <= b: out.append(p_)
        elif (np.diff(q[:, 1]) >= 0).all() or (np.diff(q[:, 1]) <= 0).all(): out += comb_x([p_], a, b, lim)
        else: out += clip_x([p_], a, b)
    return out


def modify(wid, wi, w, cands, spec):
    st = spec.get("strip"); _FLAG.clear()
    if not st: return modify0(wid, wi, w, cands, spec)
    if _S.get("key") != (wid, st["dir"]):
        _S.clear(); _S["key"] = (wid, st["dir"]); _S["m"] = {}; f_ = f"{st['dir']}/{wid}.npy"
        if os.path.exists(f_) and wid not in SKIP:
            for ya, k, side, cut, p_ in np.load(f_).tolist():
                if p_ >= float(st["thr"]): _S["m"].setdefault((int(ya), int(k)), {})[int(side)] = cut
    REPW = st.get("rep") and spec.get("repfix") and wid in V.REPFIX.REP and (V.REPFIX.ONLY is None or wid in V.REPFIX.ONLY)
    if REPW: _S["m"] = {}                                        # scans that show the same track several times: the borders between the copies are known exactly
    if st.get("mode") == "comb":
        m_ = float(st.get("m", 6.0))
        if REPW:
            inf_ = V.REPFIX.REP[wid]; P_, x0_, nc_ = float(inf_["P"]), float(inf_["x_off"]), int(inf_["ncop"]); pad_ = float(st.get("rep_pad", 24.0)) - 26.0 + 26.0
            for c in cands:
                l_ = w["lo"][c["k"]].astype(float); h_ = w["hi"][c["k"]].astype(float); ok_ = l_ >= 0
                if not ok_.any(): continue
                b_ = int(np.floor((np.median((l_ + h_ + 0.5)[ok_]) - x0_) / P_)); g_ = {}
                if 1 <= b_ <= nc_ - 1: g_[0] = x0_ + b_ * P_ + pad_ + 2.0 - m_
                if 0 <= b_ <= nc_ - 2: g_[1] = x0_ + (b_ + 1) * P_ - pad_ - 2.0 + m_
                if g_: _S["m"][(int(w["ya"]), int(c["k"]))] = g_
        for c in cands:
            g = _S["m"].get((int(w["ya"]), int(c["k"])))
            if g: _FLAG[int(c["k"])] = (g[0] + m_ if 0 in g else -1e9, g[1] - m_ if 1 in g else 1e9)
        if st.get("keepk") == 0: _FLAG.clear()
    cands = modify0(wid, wi, w, cands, spec); _FLAG.clear()
    for c in cands:
        g = _S["m"].get((int(w["ya"]), int(c["k"])))
        if g and st.get("mode") == "comb":
            n0 = c.get("n_orig", len(c["parts"])); m_ = float(st.get("m", 6.0)); tr = float(st.get("trim", 2.5)); lo_, hi_ = (g[0] + m_ if 0 in g else -1e9), (g[1] - m_ if 1 in g else 1e9)
            c["parts"] = comb_x(c["parts"][:n0], lo_, hi_, float(st.get("lim", 46.0)), 52.0, g[0] - 26.0 + tr if 0 in g else None, g[1] + 26.0 - tr if 1 in g else None) + rest_x(c["parts"][n0:], lo_, hi_, float(st.get("lim", 46.0)))
        elif g: c["parts"] = clip_x(c["parts"], g.get(0, -1e9), g.get(1, 1e9))
    return [c for c in cands if c["parts"]]


_R2, _C2 = {}, {}


def side_load(wid, d):
    if _C2.get("key") != (wid, d):
        _C2.clear(); _C2["key"] = (wid, d); p = f"{d}/{wid}.npz"; _C2["idx"] = {}
        if os.path.exists(p) and wid not in SKIP: z = np.load(p); _C2["idx"] = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["ya"], z["k"]))}; _C2["lo"] = z["lo"]; _C2["hi"] = z["hi"]
    return _C2


def add_runs(wid, w, cands, spec, al, C, mem):
    f_ = f"{al['dir']}/{wid}.npy"; dec = dict(L.DEC); dec.update(spec.get("dec", {})); dec["tau"] = 0.5; pad = int(al.get("pad", 26))
    if mem.get("key") != (wid, al["dir"]):
        mem.clear(); mem["key"] = (wid, al["dir"]); mem["m"] = {}
        if os.path.exists(f_) and wid not in SKIP:
            for ya, k, j, x, y in np.load(f_).tolist(): mem["m"].setdefault((ya, k), {}).setdefault(j, []).append((x, y))
    for c in cands:
        got = mem["m"].get((int(w["ya"]), int(c["k"]))); i = C["idx"].get((int(w["ya"]), int(c["k"])))
        if not got or i is None: continue
        R = w["lo"].shape[1]
        for j, rr in got.items():                                # all accepted runs of one source are drawn together (neighbouring runs share their padding)
            keep = np.zeros(R, bool)
            for x, y in rr: keep[max(0, x - pad):min(R, y + pad)] = True
            q = L.wc_ident({"prob": np.ones(1, np.float32), "lo": C["lo"][i][j][None, :R], "hi": C["hi"][i][j][None, :R], "ya": w["ya"]}, keep_rows={0: keep}, **dec)
            if q: c["parts"] = c["parts"] + q[0]["parts"]
    return cands


def modify0(wid, wi, w, cands, spec):
    a = spec.get("alt"); sg = spec.get("sag"); rk = spec.get("rk"); jl = spec.get("jl")
    fl = spec.get("flip")
    if fl and cands:                                             # paths that hop between two lines row by row: when the joins of 64-256 px add more than the share r of path, they are left out
        d6 = dict(L.DEC); d6.update(spec.get("dec", {})); d6["max_jump"] = float(fl.get("mj", 64.0)); sh_ = {q["k"]: q["parts"] for q in L.wc_ident(w, **d6)}; pl = lambda t: sum(float(np.hypot(*np.diff(np.asarray(z_, float), axis=0).T).sum()) for z_ in t)
        for c in cands:
            q = sh_.get(c["k"])
            if q and len(q) > len(c["parts"]) and pl(c["parts"]) > (1.0 + float(fl["r"])) * max(1.0, pl(q)): c["parts"] = q; c["mj"] = d6["max_jump"]; c["n_orig"] = len(q)
    if jl:                                                       # gaps wider than max_jump between consecutive rows are joined where the join probability is >= thr
        if _J.get("key") != (wid, jl["dir"]):
            _J.clear(); _J["key"] = (wid, jl["dir"]); f_ = f"{jl['dir']}/{wid}.npy"; _J["by"] = {}
            for r in (np.load(f_).tolist() if os.path.exists(f_) and wid not in SKIP else []): _J["by"].setdefault((int(r[0]), int(r[1])), []).append((int(r[2]), float(r[4])))
        dec = dict(L.DEC); dec.update(spec.get("dec", {})); dec.pop("tau", None); mj = float(dec.pop("max_jump"))
        for c in cands:                                          # only curves with an accepted gap are drawn again, with that gap joined
            g = _J["by"].get((int(w["ya"]), int(c["k"])))
            if not g: continue
            acc = {r for r, p_ in g if p_ >= float(jl["thr"])}
            if not acc: continue
            k = c["k"]; rr = np.flatnonzero(w["lo"][k] >= 0); lim = np.where(np.isin(rr[:-1], list(acc)), 1e9, c.get("mj", mj))
            q = L.wc_ident({"prob": np.ones(1, np.float32), "lo": w["lo"][k][None], "hi": w["hi"][k][None], "ya": w["ya"]}, tau=0.5, max_jump=lim, **dec)
            if q: c["parts"] = q[0]["parts"]; c["n_orig"] = len(c["parts"])
    if rk:                                                       # strokes on the rows the ranker trusts most; curves without ranked rows keep the standard rule
        m = rank_of(wid, rk); f = (float(spec.get("wref", 29.0)) / max(1, spec.get("_nwin") or 29)) ** float(spec.get("wgam") or 0.0); f = min(4.0, max(0.25, f)); out = []
        if rk.get("cgam"): f = min(5.0, max(0.2, f * (float(rk.get("cref", 4.2)) / max(1, len(cands))) ** float(rk["cgam"])))     # the weight of a curve falls with the number of curves in its window
        for c in cands:
            got = m.get((int(w["ya"]), int(c["k"])))
            if got is None or len(got[0]) < int(spec.get("min_rows", 10)):
                out += _mod0(wid, wi, w, [c], spec); th = spec.get("th")
                if th:
                    t = thin_of(wid, th).get((int(w["ya"]), int(c["k"])))
                    if t is not None: c_ = out[-1]; c_["parts"] = c_["parts"] + dots_thin(w, c["k"], w["ya"], V.infer.piece_len(c_["parts"][:c_.get("n_orig", len(c_["parts"]))]), float(th["K"]) * f, t[0], t[1], th)
                continue
            plen = V.infer.piece_len(c["parts"][:c.get("n_orig", len(c["parts"]))]); sp = dict(spec); sp["K"] = float(spec["K"]) * f; th = spec.get("th"); extra = []
            if th and int(th.get("nsw", 10)) > len(got[0]):      # few sideways rows: part of the strokes goes along the line
                t = thin_of(wid, th).get((int(w["ya"]), int(c["k"])))
                if t is not None:
                    sh = 1.0 - len(got[0]) / float(th["nsw"]); extra = dots_thin(w, c["k"], w["ya"], plen, float(th["K"]) * f * sh, t[0], t[1], th)
                    if extra: sp["K"] *= 1.0 - sh
            c["parts"] = c["parts"] + dots_rank(w, c["k"], w["ya"], sp, plen, got[0], got[1], rk) + extra; out.append(c)
        cands = out
    elif sg is None:
        cands = _mod0(wid, wi, w, cands, spec)
    if sg and not rk:                                            # strokes only on rows where enough sources agree with the kept path
        C = alt_load(wid); w2 = dict(w); lo2 = w["lo"].copy(); hi2 = w["hi"].copy(); R_ = lo2.shape[1]; tol = float(sg.get("tol", 1.5)); fr = float(sg.get("frac", 0.25))
        sidx = np.array(sg["src"])
        U = {}; BAD = {}
        for c in cands:
            i = C["idx"].get((int(w["ya"]), int(c["k"])))
            if i is None: continue
            k = c["k"]; l0 = w["lo"][k].astype(np.float32); h0 = w["hi"][k].astype(np.float32); p0 = l0 >= 0
            AL = C["lo"][i][sidx, :R_].astype(np.float32); AH = C["hi"][i][sidx, :R_].astype(np.float32); P = AL >= 0
            c0 = (l0 + h0) / 2; n = (P & (np.abs((AL + AH) / 2 - c0[None]) <= np.maximum(tol, fr * (h0 - l0))[None])).sum(0)
            need = float(sg["n"]) if sg["n"] >= 1 else np.ceil(float(sg["n"]) * P.sum(0))
            bad = p0 & (n < need); m = np.rint(c0).astype(np.int16)
            if sg.get("swp") is not None:                        # real sideways move: the path's centre travels at least swp x the row's width between the rows above and below
                cp = np.r_[c0[0], c0[:-1]]; cn = np.r_[c0[1:], c0[-1]]; pp = np.r_[False, p0[:-1]]; pn = np.r_[p0[1:], False]
                cp = np.where(pp, cp, c0); cn = np.where(pn, cn, c0); bad |= p0 & (np.abs(cn - cp) < float(sg["swp"]) * (h0 - l0))
            if sg.get("conf"):                                   # rows where the source model's mask peak is less confident than cthr carry no strokes
                q = conf_of(wid, sg["conf"]).get((int(w["ya"]), int(k)))
                if q is not None and (q > 0).any():
                    cut = float(sg.get("cthr", 0.0)) * 255.0
                    if sg.get("cq"): cut = max(cut, float(np.quantile(q[:R_][p0], float(sg["cq"]))))
                    bad |= p0 & (q[:R_] < cut)
            lo2[k][bad] = m[bad]; hi2[k][bad] = m[bad]; BAD[k] = bad
            ln = np.maximum(2.0, 2.0 * (h0 - l0)); U[k] = float(ln[bad].sum() / max(1.0, ln[p0].sum()))      # share of the path on disputed rows
        w2["lo"] = lo2; w2["hi"] = hi2
        ka = spec.get("kal")
        if ka:                                                   # per-curve stroke budget: more where the models dispute more of the path, less for unlikely curves
            out = []
            for c in cands:
                u = U.get(c["k"], float(ka.get("u0", 0.1))); g0 = float(ka.get("g0", 0.05)); u0 = float(ka.get("u0", 0.1))
                m_ = ((g0 + u) / (g0 + u0)) ** float(ka.get("gam", 0.5)) * (max(c["s"], 0.05) / 0.8) ** float(ka.get("del", 0.0))
                m_ = min(float(ka.get("hi", 3.0)), max(float(ka.get("lo", 0.3)), m_)); sp = dict(spec); sp["K"] = float(spec["K"]) * m_
                out += _mod0(wid, wi, w2, [c], sp)
            cands = out
        else:
            cands = _mod0(wid, wi, w2, cands, spec)
        tg = spec.get("tg")
        if tg:                                                   # strokes along the traced line on straight pieces made of gated rows only
            f = (float(spec.get("wref", 29.0)) / max(1, spec.get("_nwin") or 29)) ** float(spec.get("wgam") or 0.0); f = min(4.0, max(0.25, f))
            for c in cands:
                k = c["k"]; b_ = BAD.get(k)
                if b_ is None: continue
                q = conf_of(wid, sg["conf"]).get((int(w["ya"]), int(k))) if sg.get("conf") else None
                g_ = b_.copy()
                if q is not None and tg.get("cq") is not None:
                    p_ = w["lo"][k] >= 0; v = q[:R_][p_]
                    if len(v): g_ |= q[:R_] < max(float(tg.get("cthr", 0.0)) * 255.0, float(np.quantile(v, float(tg["cq"]))))
                l3 = w["lo"][k].copy(); h3 = w["hi"][k].copy(); l3[g_] = -1; h3[g_] = -1
                w3 = {"lo": {k: l3}, "hi": {k: h3}}; plen = V.infer.piece_len(c["parts"][:c.get("n_orig", len(c["parts"]))])
                sp = dict(spec); sp["tan"] = dict(tg, K=float(tg["K"]) * f); c["parts"] = c["parts"] + V.dots_tan(w3, k, w["ya"], sp, plen)
    if spec.get("altl"):                                         # runs accepted by the learned selector (alt_sel.py): rows ya, k, source, first row, last row + 1
        cands = add_runs(wid, w, cands, spec, spec["altl"], alt_load(wid), _R)
        if spec.get("alt2"): cands = add_runs(wid, w, cands, spec, spec["alt2"], side_load(wid, spec["alt2"]["side"]), _R2)       # the same from the second-choice paths of the models (alt_side2.py)
        return cands
    if not a: return cands
    C = alt_load(wid); dec = dict(L.DEC); dec.update(spec.get("dec", {})); dec["tau"] = 0.5; rules = a if isinstance(a, list) else [a]
    for a, c in [(a_, c_) for c_ in cands for a_ in rules]:
        pad = int(a.get("pad", 26)); src = np.array(a["src"])
        i = C["idx"].get((int(w["ya"]), int(c["k"])))
        if i is None: continue
        lo0 = w["lo"][c["k"]].astype(np.int32); hi0 = w["hi"][c["k"]].astype(np.int32); R = len(lo0)
        AL = C["lo"][i][src, :R].astype(np.int32); AH = C["hi"][i][src, :R].astype(np.int32)
        for j, x, y, s in alt_runs(lo0, hi0, AL, AH, a):
            keep = np.zeros(R, bool); keep[max(0, x - pad):min(R, y + pad)] = True
            f = {"prob": np.ones(1, np.float32), "lo": AL[j][None].astype(np.int16), "hi": AH[j][None].astype(np.int16), "ya": w["ya"]}
            q = L.wc_ident(f, keep_rows={0: keep}, **dec)
            if q: c["parts"] = c["parts"] + q[0]["parts"]
    return cands


V.modify = modify


def run(spec, sol, base):
    t0 = time.time(); V.SPEC = spec
    with get_context("fork").Pool(8) as pool: rows = pool.map(V.build, sorted(V.KM), chunksize=2)
    bad = [w for w, js, _ in rows if js is None]
    sub = pd.DataFrame([(w, js) for w, js, _ in rows if js is not None], columns=["id", "curves"]); s = L.score_sub(sub, sol)
    s.to_frame("s").to_parquet(f"{V.RES}/{spec['tag']}.parquet"); line, _ = L.summarize(s, base, spec["tag"])
    print(line + f" | over budget {len(bad)} | raw {np.mean([len(js) for _, js, _ in rows if js is not None]) / 1e6:.2f} MB/well | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sol = L.sol_b12(); base = pd.read_parquet(f"{V.RES}/PM_K35.parquet").s
    for spec in json.loads(sys.argv[1]): run(spec, sol, base)
