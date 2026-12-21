"""L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric
(metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed.
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 variants.py '<json list of {"tag":..., "kind":..., ...}>'
Per-well results: L1_metric/res/<tag>.parquet and /workspace/scratch/dec/L1_<tag>_0.35.parquet (column s)."""
import os, sys, json, time, math
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/scratch/diag/L1_metric")
import l1lib as L
from lib import geom, infer

# other well sets (12-11: the yardstick's 925 held-out-family wells): G1_PRED dump dir, G1_TABLE / G1_COL scores, G1_IDS wells,
# G1_SOL solution parquet (id, curves, zone), G1_BASE per-well base scores (column s), G1_RES result dir
if os.environ.get("G1_PRED"):
    L.PRED = os.environ["G1_PRED"]
KM = L.load_scores(os.environ["G1_TABLE"], os.environ.get("G1_COL", "f")) if os.environ.get("G1_TABLE") else L.load_scores()
if os.environ.get("G1_IDS"):
    _ids = set(pd.read_parquet(os.environ["G1_IDS"]).id.astype(str)); KM = {k_: v_ for k_, v_ in KM.items() if k_ in _ids}
RES = os.environ.get("G1_RES", "/workspace/scratch/g1/res"); os.makedirs(RES, exist_ok=True)
SPEC = None
CHAIN = None          # (id) -> {(ya, k): ch}
ZONES = {}            # (id) -> true zone (oracle variants only)
DUPSET = None         # (id) -> set of (ya, k) to duplicate
MAXV = 4_800_000      # vertex budget per well (the metric rejects > 5,000,000)
POOF = {}             # wid -> {(ya, k): (rows, p)} learned stroke-site probabilities (spec "learned": parquet path)
JSEL = {}             # wid -> {(ya, k, part, seg): p} learned join probabilities (spec "join_sel": parquet path)


def jsel(wid, path):
    if wid not in JSEL:
        t = pd.read_parquet(path, filters=[("id", "==", wid)], columns=["ya", "k", "part", "seg", "p"])
        JSEL[wid] = {(int(a), int(b), int(c), int(d)): float(e) for a, b, c, d, e in zip(t.ya, t.k, t.part, t.seg, t.p)}
    return JSEL[wid]


def cut_joins(c, ya, table, thr, min_L=64.0):
    """Split the candidate's parts at jump segments (|dx| > 64) whose join probability is below thr."""
    out = []
    for pi, p in enumerate(c["parts"]):
        p = np.asarray(p, float)
        if len(p) < 2:
            continue
        d = np.diff(p, axis=0)
        cuts = [si for si in np.flatnonzero((np.abs(d[:, 0]) > max(64.0, min_L)) & (np.abs(d[:, 1]) <= 4.5)) if table.get((int(ya), int(c["k"]), pi, int(si)), 0.0) < thr]
        start = 0
        for si in cuts:
            if si + 1 - start >= 2:
                out.append(p[start:si + 1])
            start = si + 1
        if len(p) - start >= 2:
            out.append(p[start:])
    c["parts"] = out; c["n_orig"] = len(out)
    return c
from lib import data as _data
sys.path.insert(0, "/workspace/scratch/g1"); import repfix as REPFIX
REPFIX.load()
MODE_OF = {**dict(zip(_data.wells_table().id, _data.wells_table()["mode"])), **dict(zip(_data.test_table().id, _data.test_table()["mode"]))}
# 12-12 per-mode fusion on the scored set: wells of G1_ALT_MODES take dumps / scores from G1_ALT_PRED / G1_ALT_TABLE (G1_ALT_COL)
if os.environ.get("G1_ALT_MODES"):
    _alt_modes = set(os.environ["G1_ALT_MODES"].split(","))
    _km_alt = L.load_scores(os.environ["G1_ALT_TABLE"], os.environ.get("G1_ALT_COL", "f"))
    for _w in list(KM):
        if MODE_OF.get(_w) in _alt_modes and _w in _km_alt:
            KM[_w] = _km_alt[_w]; L.PRED_OF[_w] = os.environ["G1_ALT_PRED"]


if os.environ.get("G1_FIX_TABLE"):                                          # 12-19: single-copy run of the repeated-track wells
    _kf = L.load_scores(os.environ["G1_FIX_TABLE"], os.environ.get("G1_FIX_COL", "f"))
    for _w in list(KM):
        if _w in _kf:
            KM[_w] = _kf[_w]; L.PRED_OF[_w] = os.environ["G1_FIX_PRED"]


def poof(wid, path):
    if wid not in POOF:
        t = pd.read_parquet(path, filters=[("id", "==", wid)], columns=["ya", "k", "row", "p"])
        POOF[wid] = {(int(a), int(b)): (g.row.values, g.p.values) for (a, b), g in t.groupby(["ya", "k"])}
    return POOF[wid]


# 12-12: template familiarity of every well (training wells of other parts with the same (width, mode); test wells: all training wells)
_wt = _data.wells_table(); _tr = _wt[_wt.part != "b12"]; _famc = _tr.groupby(["W", "mode"]).size().to_dict()
FAM_OF = {}
for _i, _W, _m, _p in zip(_wt.id, _wt.W, _wt["mode"], _wt.part):
    FAM_OF[_i] = int(_famc.get((_W, _m), 0)) - (1 if _p != "b12" else 0)
for _i, _W, _m in zip(_data.test_table().id, _data.test_table().W, _data.test_table()["mode"]):
    FAM_OF[_i] = int(_famc.get((_W, _m), 0))
if os.environ.get("G1_ALL_UNF"):          # yardstick: every well of the set is unfamiliar to the model (its families were held out)
    _ids_unf = set(pd.read_parquet(os.environ["G1_IDS"]).id.astype(str)) if os.environ.get("G1_IDS") else set()
    for _i in _ids_unf:
        FAM_OF[_i] = 0


def chain_of(wid):
    return CHAIN.get(wid, {})


def centre_rows(w, k):
    lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32); ok = lo >= 0
    return lo, hi, ok


def dots_for(w, k, ya, spec, plen):
    """Inflation parts: back-and-forth horizontal strokes at the centres of selected rows of candidate k."""
    lo, hi, ok = centre_rows(w, k)
    rows = np.flatnonzero(ok)
    if len(rows) == 0:
        return []
    r0, r1 = rows[0], rows[-1]
    width = (hi[rows] - lo[rows]) * 2.0                      # decoder: isw = 2 (hi - lo) > wide (3)
    dend = np.minimum(rows - r0, r1 - rows)
    sel = np.ones(len(rows), bool)
    rtype = spec.get("rows", "sweep")
    if rtype == "sweep":
        sel &= width > 3.0
    elif rtype == "narrow":
        sel &= width <= 3.0
    elif rtype == "wide9":
        sel &= width > 9.0
    elif rtype == "sweep_lt20":
        sel &= (width > 3.0) & (width <= 20.0)
    if spec.get("rw_max") is not None:                          # 12-19: stroke rows by width band (per scan type)
        sel &= width <= float(spec["rw_max"])
    if spec.get("rw_min") is not None:
        sel &= width > float(spec["rw_min"])
    if spec.get("dend", 0):
        sel &= dend >= spec["dend"]
    if spec.get("xmargin"):                                     # skip rows near the candidate's own x-extremes (zone-edge guard)
        cxr = lo[rows] + hi[rows] + 0.5
        xmn = 2.0 * lo[rows].min() + 0.5; xmx = 2.0 * hi[rows].max() + 1.5
        sel &= (cxr - xmn >= spec["xmargin"]) & (xmx - cxr >= spec["xmargin"])
    if spec.get("iso") and spec.get("_others") is not None and len(spec["_others"]):
        oth = spec["_others"]                                   # (n, R) lo / hi of the other kept candidates of the window
        lo_o = oth[0][:, rows].astype(np.float32); hi_o = oth[1][:, rows].astype(np.float32); pres = lo_o >= 0
        dist = np.maximum(0.0, np.maximum(lo_o - hi[rows][None], lo[rows][None] - hi_o))
        sel &= ~((dist <= 4) & pres).any(0)
    band_of = None
    if spec.get("band"):                                         # G4 (12-11): thick vertical ink = wide on many consecutive rows
        bd = spec["band"]; Bn = int(bd.get("rows", 4))
        wide_all = np.zeros(len(lo), bool); wide_all[rows] = width > 3.0
        d_ = np.diff(np.r_[0, wide_all.astype(np.int8), 0]); band_all = np.zeros(len(lo), bool)
        for a_, b_ in zip(np.flatnonzero(d_ == 1), np.flatnonzero(d_ == -1)):
            if b_ - a_ >= Bn:
                band_all[a_:b_] = True
        if bd.get("mode", "narrow") == "skip":
            sel &= ~band_all[rows]
        band_of = band_all
    rows = rows[sel]; width = width[sel]
    if spec.get("learned"):
        rr, pp = poof(spec["_wid"], spec["learned"]).get((int(ya), int(k)), (np.zeros(0, int), np.zeros(0)))
        lut = dict(zip(rr.tolist(), pp.tolist()))
        pr = np.array([lut.get(int(r), 0.0) for r in rows])
        if len(pr) == 0 or pr.mean() < float(spec.get("c_min", 0.0)):
            return []
        keep = pr >= float(spec.get("p_min", 0.0))
        rows = rows[keep]; width = width[keep]; pr = pr[keep]
        if spec.get("p_pow"):                                   # widest-pick on width * p**p_pow instead of width
            width_rank = width * pr ** float(spec["p_pow"])
        else:
            width_rank = width
    else:
        width_rank = width
    if len(rows) < spec.get("min_rows", 10):
        return []
    K = float(spec.get("K", 1.0))
    if K <= 0:
        return []
    per_dot = max(50.0, min(float(spec.get("max_dot", 400.0)), K * plen / len(rows)))
    D = float(spec.get("dot_len", 50.0))
    if K * plen / len(rows) < D:                             # fewer dots of D points, spread evenly (or on the widest rows: fewer vertices)
        n_dots = max(1, int(round(K * plen / D)))
        if spec.get("pick") == "widest":
            rows = np.sort(rows[np.argsort(-width_rank, kind="stable")[:min(n_dots, len(rows))]])
        else:
            rows = rows[np.linspace(0, len(rows) - 1, min(n_dots, len(rows))).round().astype(int)]
        width = (hi[rows] - lo[rows]) * 2.0
        per_dot = D
    out = []
    cx = lo[rows] + hi[rows] + 1.0 + spec.get("sx", -0.5)      # (2lo+1 + 2hi+1)/2 + sx
    cy = ya + 0.5 + 2.0 * rows + spec.get("sy", 0.4)
    isband = band_of[rows] if band_of is not None else np.zeros(len(rows), bool)
    for x, y, wd, ib in zip(cx, cy, width, isband):
        a = float(spec.get("a", 1.0)) if spec.get("a_mode", "fixed") == "fixed" else max(1.0, min(float(spec.get("a_max", 4.0)), wd * float(spec.get("a_frac", 0.25))))
        if ib and spec["band"].get("mode", "narrow") == "vert":      # thick vertical ink: a VERTICAL stroke through the row centre
            h = float(spec["band"].get("h", 8.0))
            t = int(math.ceil(per_dot / (2 * h)))
            ys_ = np.where(np.arange(t + 1) % 2 == 0, y - h, y + h)
            st = np.column_stack([np.full(t + 1, x), ys_])
            if spec.get("stroke_nd") == 0:
                st = np.rint(st).astype(np.int64)
            out.append(st)
            continue
        if ib:
            a = min(a, float(spec["band"].get("a", 2.0)))
        t = int(math.ceil(per_dot / (2 * a)))
        xs = np.where(np.arange(t + 1) % 2 == 0, x - a, x + a)
        st = np.column_stack([xs, np.full(t + 1, y)])
        if spec.get("stroke_nd") == 0:
            st = np.rint(st).astype(np.int64)
        out.append(st)
    return out


def _straight_runs(cx, good, tol, Lmin, Lmax):
    """Pieces (i, j) of consecutive good rows whose centres stay within tol px of the chord from row i to row j
    (recursive halving from pieces of Lmax rows; pieces shorter than Lmin rows are dropped)."""
    out = []
    d = np.diff(np.r_[0, good.astype(np.int8), 0])
    stack = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        for s0 in range(a, b, Lmax):
            stack.append((s0, min(b, s0 + Lmax) - 1))
    while stack:
        i, j = stack.pop()
        if j - i + 1 < Lmin:
            continue
        t = np.arange(j - i + 1) / (j - i)
        dev = np.abs(cx[i:j + 1] - (cx[i] + t * (cx[j] - cx[i]))).max()
        if dev <= tol:
            out.append((i, j))
        else:
            m = (i + j) // 2
            stack.append((i, m)); stack.append((m + 1, j))
    return out


def dots_tan(w, k, ya, spec, plen):
    """G3 (12-11): strokes ALONG the traced line on straight pieces of narrow rows (the curve's own direction):
    every stroke vertex adds a whole piece length of counted points (a horizontal stroke adds 2a <= 32)."""
    tp = spec["tan"]
    Kt = float(tp.get("K", 0.0))
    if Kt <= 0:
        return []
    lo, hi, ok = centre_rows(w, k)
    rows = np.flatnonzero(ok)
    if len(rows) < 3:
        return []
    r0, r1 = rows[0], rows[-1]
    width = (hi - lo) * 2.0
    cx = lo + hi + 1.0 + spec.get("sx", -0.5)
    idx = np.arange(len(lo))
    dend = int(tp.get("dend", spec.get("dend", 16)))
    good = ok & (width <= float(tp.get("wmax", 3.0))) & (idx - r0 >= dend) & (r1 - idx >= dend)
    xm = float(tp.get("xmargin", spec.get("xmargin", 0.0)))
    if xm:
        xmn = 2.0 * lo[rows].min() + 0.5; xmx = 2.0 * hi[rows].max() + 1.5; cxr = lo + hi + 0.5
        good &= (cxr - xmn >= xm) & (xmx - cxr >= xm)
    runs = _straight_runs(cx, good, float(tp.get("tol", 1.0)), int(tp.get("Lmin", 8)), int(tp.get("Lmax", 64)))
    if not runs:
        return []
    sy = spec.get("sy", 0.4)
    A = np.array([[cx[i], ya + 0.5 + 2.0 * i + sy] for i, j in runs]); B = np.array([[cx[j], ya + 0.5 + 2.0 * j + sy] for i, j in runs])
    Lr = np.hypot(*(B - A).T)
    T = Kt * plen
    pts = np.minimum(T * Lr / Lr.sum(), float(tp.get("max_pts", 4000.0)))
    out = []
    for a_, b_, l_, p_ in zip(A, B, Lr, pts):
        t = int(math.ceil(p_ / max(l_, 1.0)))
        if t < 1:
            continue
        st = np.where((np.arange(t + 1) % 2 == 0)[:, None], a_[None], b_[None])
        if spec.get("stroke_nd") == 0:
            st = np.rint(st).astype(np.int64)
        out.append(st)
    return out


def dots_for_w(w, k, ya, spec, plen):
    """G1 (12-11): the same sweep-row selection as dots_for, but the K * plen extra points are spread over the selected
    rows in proportion to width**gam and drawn as long strokes (amplitude = half the row interval minus a_in px, kept
    xmargin px inside the candidate's own x-range): far fewer vertices per counted point on wide rows."""
    lo, hi, ok = centre_rows(w, k)
    rows = np.flatnonzero(ok)
    if len(rows) == 0:
        return []
    r0, r1 = rows[0], rows[-1]
    width = (hi[rows] - lo[rows]) * 2.0
    dend = np.minimum(rows - r0, r1 - rows)
    sel = width > float(spec.get("wmin", 3.0))
    if spec.get("dend", 0):
        sel &= dend >= spec["dend"]
    cxr = lo[rows] + hi[rows] + 0.5
    xmn = 2.0 * lo[rows].min() + 0.5; xmx = 2.0 * hi[rows].max() + 1.5
    xm = float(spec.get("xmargin", 0.0))
    if xm:
        sel &= (cxr - xmn >= xm) & (xmx - cxr >= xm)
    rows = rows[sel]; width = width[sel]
    if len(rows) < spec.get("min_rows", 10):
        return []
    T = float(spec.get("K", 1.0)) * plen
    wt = np.maximum(width, 1.0) ** float(spec.get("gam", 1.0))
    pts = T * wt / wt.sum()
    keep = pts >= 50.0
    if not keep.any():
        n = max(1, int(T // 50.0)); order = np.argsort(-width)[:n]
        keep = np.zeros(len(rows), bool); keep[order] = True
        pts = np.where(keep, T / keep.sum(), 0.0)
    else:
        pts = np.where(keep, T * wt / wt[keep].sum(), 0.0)
    pts = np.minimum(pts, float(spec.get("max_dot", 4000.0)))
    cx = lo[rows] + hi[rows] + 1.0 + spec.get("sx", -0.5)
    cy = ya + 0.5 + 2.0 * rows + spec.get("sy", 0.4)
    a_in = float(spec.get("a_in", 1.5)); a_max = float(spec.get("a_max", 64.0)); nd = spec.get("stroke_nd", None)
    out = []
    for x, y, wd, p, kk in zip(cx, cy, width, pts, keep):
        if not kk:
            continue
        a = max(1.0, min(a_max, wd / 2.0 - a_in))
        if xm:
            a = max(1.0, min(a, x - xmn - xm, xmx - xm - x))
        t = int(math.ceil(p / (2.0 * a)))
        xs = np.where(np.arange(t + 1) % 2 == 0, x - a, x + a)
        st = np.column_stack([xs, np.full(t + 1, y)])
        if nd is not None:
            st = np.rint(st).astype(np.int64) if int(nd) == 0 else np.round(st, int(nd))
        out.append(st)
    return out


def modify(wid, wi, w, cands, spec):
    kind = spec["kind"]
    if kind == "base":
        return cands
    if kind == "ctrl_dup_parts":                             # control: every part twice (same ratios -> same score)
        for c in cands:
            c["parts"] = c["parts"] + [p.copy() for p in c["parts"]]
        return cands
    if kind == "zone_clamp":
        return cands
    if kind == "dup":                                        # exact duplicate of selected candidates (another curve)
        sel = DUPSET.get(wid, set())
        extra = [dict(k=c["k"], s=c["s"] - 1e-7, parts=[p.copy() for p in c["parts"]]) for c in cands if (w["ya"], c["k"]) in sel]
        return cands + extra
    if kind == "infl":
        if spec.get("dedup") and MODE_OF.get(wid) in set(spec["dedup"].get("modes", ["bw"])):
            # 12-12: drop the weaker of two kept candidates when >= thr of its present rows run within tol px of the stronger one
            dd = spec["dedup"]; thr = float(dd.get("thr", 0.8)); tol = float(dd.get("tol", 4.0))
            order = sorted(range(len(cands)), key=lambda i: -cands[i]["s"]); keep_i = []
            for i in order:
                ki = cands[i]["k"]; lo_i = w["lo"][ki].astype(np.float32); hi_i = w["hi"][ki].astype(np.float32); ok_i = lo_i >= 0
                dup = False
                for j in keep_i:
                    kj = cands[j]["k"]; lo_j = w["lo"][kj].astype(np.float32); hi_j = w["hi"][kj].astype(np.float32); ok_j = lo_j >= 0
                    if ok_i.sum() == 0:
                        break
                    both = ok_i & ok_j
                    close = both & (np.abs((lo_i + hi_i) - (lo_j + hi_j)) <= tol)
                    if close.sum() >= thr * ok_i.sum():
                        dup = True; break
                if not dup:
                    keep_i.append(i)
            cands = [cands[i] for i in sorted(keep_i)]
        if spec.get("join_sel"):
            tbl = jsel(wid, spec["join_sel"])
            cands = [cut_joins(c, w["ya"], tbl, float(spec.get("join_thr", 0.5)), float(spec.get("join_min_L", 64.0))) for c in cands]
            cands = [c for c in cands if c["parts"]]
        ks = [c["k"] for c in cands]
        if spec.get("_nwin"):                                  # K scaled by the metric weight of this well and window
            f = (float(spec.get("wref", 29.0)) / max(1, spec["_nwin"])) ** float(spec.get("wgam") or 0.0)
            f *= (float(spec.get("cref", 4.0)) / max(1, len(cands))) ** float(spec.get("wdel") or 0.0)
            f = min(float(spec.get("f_hi", 4.0)), max(float(spec.get("f_lo", 0.25)), f))
            spec = dict(spec); spec["K"] = float(spec["K"]) * f
            if spec.get("tan"):
                spec["tan"] = dict(spec["tan"]); spec["tan"]["K"] = float(spec["tan"].get("K", 0.0)) * f
        if spec.get("_kmf") is not None:
            spec = dict(spec); spec["K"] = float(spec["K"]) * float(spec["_kmf"])
        for c in cands:
            n0 = c.get("n_orig", len(c["parts"]))
            plen = infer.piece_len(c["parts"][:n0])
            if spec.get("plen_mode") == "rows":                 # G5: allocate by vertical extent (2 px per present row), not path length
                plen = 2.0 * float((w["lo"][c["k"]] >= 0).sum()) * float(spec.get("plen_f", 1.0))
            elif spec.get("plen_mode") == "mix":                # geometric mean of path length and vertical extent
                plen = math.sqrt(plen * 2.0 * float((w["lo"][c["k"]] >= 0).sum())) * float(spec.get("plen_f", 1.0))
            sp = spec
            if spec.get("learned"):
                sp = dict(spec); sp["_wid"] = wid
            if spec.get("iso"):
                o = [kk for kk in ks if kk != c["k"]]
                sp = dict(sp); sp["_others"] = (w["lo"][o], w["hi"][o]) if o else None
            c["parts"] = c["parts"] + (dots_for_w if spec.get("mode") == "w" else dots_for)(w, c["k"], w["ya"], sp, plen)
            if spec.get("tan"):
                c["parts"] = c["parts"] + dots_tan(w, c["k"], w["ya"], sp, plen)
        if spec.get("ext_r"):
            r = int(spec["ext_r"]); ends = SPEC_ENDS.get(wid, {})
            for c in cands:
                key = (w["ya"], c["k"])
                if key not in ends:
                    continue
                top, bot = ends[key]
                lo, hi, ok = centre_rows(w, c["k"]); rows = np.flatnonzero(ok); R = len(lo)
                if len(rows) < 3:
                    continue
                cxs = lo + hi + 1.0 - 0.5
                n0 = c.get("n_orig", len(c["parts"])); orig = [np.asarray(p, float) for p in c["parts"][:n0]]
                if top and rows[0] >= 2:
                    rr = rows[:8]; sl = np.polyfit(rr, cxs[rr], 1)[0] if len(rr) >= 3 else 0.0
                    n = min(r, rows[0]); i = int(np.argmin([p[0, 1] for p in orig]))
                    p0 = orig[i][0]; orig[i] = np.vstack([[p0[0] - sl * n, p0[1] - 2.0 * n], orig[i]])
                if bot and rows[-1] <= R - 3:
                    rr = rows[-8:]; sl = np.polyfit(rr, cxs[rr], 1)[0] if len(rr) >= 3 else 0.0
                    n = min(r, R - 1 - rows[-1]); i = int(np.argmax([p[-1, 1] for p in orig]))
                    p1 = orig[i][-1]; orig[i] = np.vstack([orig[i], [p1[0] + sl * n, p1[1] + 2.0 * n]])
                c["parts"] = orig + c["parts"][n0:]
        return cands
    if kind == "infl_inline":                                # back-and-forth strokes inserted INSIDE the traced polyline at sweep centres
        K = float(spec.get("K", 2.0)); cap = float(spec.get("cap", 24.0)); amax = float(spec.get("a_max", 2.0)); dmin = int(spec.get("dend", 16))
        for c in cands:
            n0 = c.get("n_orig", len(c["parts"])); orig = c["parts"][:n0]
            lo = w["lo"][c["k"]]; rows = np.flatnonzero(lo >= 0); r0, r1 = rows[0], rows[-1]
            elig = []
            for pi, p in enumerate(orig):
                d = np.diff(p, axis=0)
                hz = np.flatnonzero((np.abs(d[:, 1]) < 0.25) & (np.abs(d[:, 0]) > 3.0))
                xmn = 2.0 * float(w["lo"][c["k"]][rows].min()) + 0.5; xmx = 2.0 * float(w["hi"][c["k"]][rows].max()) + 1.5
                xm = float(spec.get("xmargin", 0.0)); minp = float(spec.get("min_part", 0.0))
                if minp and float(np.hypot(*np.diff(p, axis=0).T).sum()) < minp:
                    continue
                for i in hz:
                    r = int(round((p[i, 1] - w["ya"] - 0.9) / 2.0))
                    mx = 0.5 * (p[i, 0] + p[i + 1, 0])
                    if min(r - r0, r1 - r) >= dmin and (not xm or (mx - xmn >= xm and xmx - mx >= xm)):
                        elig.append((pi, i))
            if not elig:
                continue
            plen = infer.piece_len(orig)
            per = min(cap, K * plen / len(elig))
            if per < 2.0:
                continue
            ins = {}
            for pi, i in elig:
                ins.setdefault(pi, set()).add(i)
            new = []
            for pi, p in enumerate(orig):
                if pi not in ins:
                    new.append(p); continue
                out = [p[0]]
                for i in range(len(p) - 1):
                    if i in ins[pi]:
                        a_, b_ = p[i], p[i + 1]; mid = (a_ + b_) / 2.0; sgn = 1.0 if b_[0] > a_[0] else -1.0
                        a = min(amax, abs(b_[0] - a_[0]) / 4.0); t = max(1, int(round(per / (2 * a))))
                        # near end -> (mid - a) -> (mid + a) -> ... (t legs) -> far end, all on the sweep's own line
                        pts = [mid - np.array([sgn * a, 0.0])]
                        for j in range(t):
                            pts.append(mid + np.array([sgn * a, 0.0]) if j % 2 == 0 else mid - np.array([sgn * a, 0.0]))
                        out.extend(pts)
                    out.append(p[i + 1])
                new.append(np.asarray(out))
            c["parts"] = new + c["parts"][n0:]
            c["n_orig"] = len(new)
        return cands
    if kind == "xcopy":                                      # hedge: copies of the traced line shifted by +-dx px in x (same curve)
        dx = float(spec["dx"])
        for c in cands:
            n0 = c.get("n_orig", len(c["parts"]))
            orig = c["parts"][:n0]
            c["parts"] = c["parts"] + [p + np.array([dx, 0.0]) for p in orig] + [p - np.array([dx, 0.0]) for p in orig]
        return cands
    if kind == "combo":
        for sub in spec["mods"]:
            cands = modify(wid, wi, w, cands, sub)
        return cands
    if kind == "extend":                                     # straight extension of chain ends that are not at a window border
        ch = chain_of(wid); r = int(spec["r"]); ends = SPEC_ENDS.get(wid, {})
        for c in cands:
            key = (w["ya"], c["k"])
            if key not in ends:
                continue
            top, bot = ends[key]
            lo, hi, ok = centre_rows(w, c["k"]); rows = np.flatnonzero(ok); R = len(lo)
            cxs = lo + hi + 1.0 - 0.5
            new = []
            if top and rows[0] >= 2:
                rr = rows[:8]; sl = np.polyfit(rr, cxs[rr], 1)[0] if len(rr) >= 3 else 0.0
                n = min(r, rows[0]); y0 = w["ya"] + 0.9 + 2.0 * rows[0]; x0 = cxs[rows[0]]
                new.append(np.array([[x0 - sl * n, y0 - 2.0 * n], [x0, y0]]))
            if bot and rows[-1] <= R - 3:
                rr = rows[-8:]; sl = np.polyfit(rr, cxs[rr], 1)[0] if len(rr) >= 3 else 0.0
                n = min(r, R - 1 - rows[-1]); y0 = w["ya"] + 0.9 + 2.0 * rows[-1]; x0 = cxs[rows[-1]]
                new.append(np.array([[x0, y0], [x0 + sl * n, y0 + 2.0 * n]]))
            c["parts"] = c["parts"] + new
        return cands
    raise ValueError(kind)


SPEC_ENDS = {}


def chain_ends(wid, sc, tau=0.35):
    """(ya, k) -> (is chain top end, is chain bottom end) for kept candidates."""
    t = CHAIN.get(wid)
    if t is None:
        return {}
    out = {}
    kept = [(ya, k, ch) for (ya, k), ch in t.items() if sc.get((ya, k), 0.0) >= tau]
    by = {}
    for ya, k, ch in kept:
        by.setdefault(ch, []).append((ya, k))
    for ch, lst in by.items():
        lst.sort()
        out[lst[0]] = (True, out.get(lst[0], (False, False))[1])
        out[lst[-1]] = (out.get(lst[-1], (False, False))[0], True)
    return out


def trim_rows(w, k, top, bot, r):
    lo = w["lo"][k]; ok = lo >= 0; rows = np.flatnonzero(ok); R = len(lo)
    keep = np.ones(R, bool)
    if len(rows) == 0:
        return keep
    if top and rows[0] >= 2:
        keep[rows[0]:rows[0] + r] = False
    if bot and rows[-1] <= R - 3:
        keep[max(0, rows[-1] - r + 1):rows[-1] + 1] = False
    return keep


def scale_K(spec, f):
    """A copy of the spec with every inflation strength multiplied by f (vertex budget fallback)."""
    import copy
    s = copy.deepcopy(spec)
    def walk(d):
        if d.get("kind") in ("infl", "infl_inline"):
            d["K"] = float(d.get("K", 1.0)) * f
            if d.get("tan"):
                d["tan"] = dict(d["tan"]); d["tan"]["K"] = float(d["tan"].get("K", 0.0)) * f
        for m in d.get("mods", []):
            walk(m)
    walk(s)
    return s


def build(wid):
    spec = SPEC
    if spec.get("auto_K"):
        f = 1.0
        while True:
            r = build_one(wid, scale_K(spec, f))
            if r[1] is not None or f < 0.1:
                return r
            f *= 0.5
    return build_one(wid, spec)


def build_one(wid, spec):
    ws = L.windows_of(wid, KM[wid])
    if spec.get("repfix") and wid in REPFIX.REP and (REPFIX.ONLY is None or wid in REPFIX.ONLY):                              # 12-19: repeated-track wells (g1/repfix.py)
        ws = REPFIX.apply(wid, ws, float(dict(L.DEC, **spec.get("dec", {})).get("tau", L.TAU)))
    if spec.get("wgam") is not None or spec.get("wdel") is not None:      # weight-aware strokes: the well's window count
        spec = dict(spec); spec["_nwin"] = len(ws)
    if spec["kind"] == "combo":                                             # 12-19: weight-aware strokes inside a combination
        spec = dict(spec); spec["mods"] = [dict(m, _nwin=len(ws)) if (m.get("wgam") is not None or m.get("wdel") is not None) else m for m in spec["mods"]]
    if spec.get("kmode"):                                                   # per-mode multiplier of K
        spec = dict(spec); spec["_kmf"] = float(spec["kmode"].get(MODE_OF.get(wid, "rgb"), 1.0))
    dec = dict(L.DEC); dec.update(spec.get("dec", {}))
    if spec.get("tau_unf") is not None and FAM_OF.get(wid, 99) < int(spec.get("fam_thr", 20)):     # lower keep threshold on unfamiliar templates
        dec["tau"] = float(spec["tau_unf"])
    per = []
    ends = chain_ends(wid, KM[wid]) if (spec["kind"] in ("trim", "extend") or spec.get("ext_r")) else {}
    SPEC_ENDS[wid] = ends
    for wi, w in enumerate(ws):
        kr = None
        if spec["kind"] == "trim":
            kr = {}
            for (ya, k), (top, bot) in ends.items():
                if ya == w["ya"]:
                    kr[k] = trim_rows(w, k, top, bot, int(spec["r"]))
        cands = L.wc_ident(w, keep_rows=kr, **dec)
        for c in cands:
            c["n_orig"] = len(c["parts"])
        if spec["kind"] != "trim":
            cands = modify(wid, wi, w, cands, spec)
        per.append(cands)
    curves, _ = L.pack_ident(per)
    if spec["kind"] == "zone_clamp":                         # ORACLE: vertices up to m px outside a true zone x-edge moved onto it
        zone = ZONES[wid]; m = float(spec.get("m", 3.0))
        new = []
        for c in curves:
            cc = []
            for p in c:
                p = p.copy()
                for x0, y0, x1, y1 in zone:
                    iny = (p[:, 1] >= y0) & (p[:, 1] <= y1)
                    a = iny & (p[:, 0] < x0) & (p[:, 0] >= x0 - m); p[a, 0] = x0
                    b = iny & (p[:, 0] > x1) & (p[:, 0] <= x1 + m); p[b, 0] = x1
                cc.append(p)
            new.append(cc)
        curves = new
    nv = sum(len(a) for c in curves for a in c)
    if nv > MAXV:                                             # keep the well valid: drop inflation parts of the longest curves
        return wid, None, nv
    return wid, L.mt.curves_to_json(curves, ndigits=int(spec.get('nd', 1))), nv


if __name__ == "__main__":
    specs = json.loads(sys.argv[1])
    _bp = os.environ.get("G1_BASE", f"{L.OUT}/L1_base_official.parquet")
    base = pd.read_parquet(_bp).s if os.path.exists(_bp) else None
    need_chain = any(s["kind"] in ("trim", "extend") or s.get("ext_r") for s in specs)
    if need_chain:
        t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "ch"])
        CHAIN = {wid: {(int(a), int(b)): int(c) for a, b, c in zip(g.ya, g.k, g.ch)} for wid, g in t.groupby("id")}
    sol = pd.read_parquet(os.environ["G1_SOL"]) if os.environ.get("G1_SOL") else L.sol_b12()
    ZONES = {wid: np.asarray(L.official()._parse_zone(z), float) for wid, z in zip(sol.id, sol.zone)}
    for spec in specs:
        t0 = time.time()
        SPEC = spec
        if spec["kind"] == "dup":
            d = pd.read_parquet(spec["set"])
            DUPSET = {wid: set(zip(g.ya.astype(int), g.k.astype(int))) for wid, g in d.groupby("id")}
        with get_context("fork").Pool(8) as pool:
            rows = pool.map(build, sorted(KM), chunksize=2)
        bad = [(w, nv) for w, js, nv in rows if js is None]
        nvs = np.array([nv for _, _, nv in rows])
        if bad:
            print(f"[{spec['tag']}] {len(bad)} wells over the vertex budget -> left unchanged (base frame): {bad[:5]}", flush=True)
            if os.environ.get("G1_PRED"):
                rows = [(w, js if js is not None else build_one(w, {"kind": "base", "dec": spec.get("dec", {})})[1], nv) for w, js, nv in rows]
            else:
                ref = pd.read_parquet(f"{L.OUT}/frame_best15.parquet").set_index("id").curves
                rows = [(w, js if js is not None else ref[w], nv) for w, js, nv in rows]
        sub = pd.DataFrame([(w, js) for w, js, _ in rows], columns=["id", "curves"])
        s = L.score_sub(sub, sol)
        sdf = s.to_frame("s"); sdf["raw"] = pd.Series({w_: len(js) for w_, js, _ in rows}).reindex(sdf.index).values
        sdf.to_parquet(f"{RES}/{spec['tag']}.parquet")
        if not os.environ.get("G1_PRED"):
            s.to_frame("s").to_parquet(f"/workspace/scratch/dec/G1_{spec['tag']}_0.35.parquet")
        rawb = np.array([len(js) for _, js, _ in rows], float)
        line, _ = L.summarize(s, base, spec["tag"])
        line += f" | raw {rawb.mean() / 1e6:.2f} MB/well -> test ~{rawb.mean() * 1000 * 0.92 / 1e9:.1f} GB"
        print(line + f" | vertices/well mean {nvs.mean():.0f} max {nvs.max()} | {time.time() - t0:.0f}s", flush=True)
