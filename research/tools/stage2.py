"""Second stage: keep / drop decision per window candidate (CPU, LightGBM).

The first-stage model traces well (tolerant F ~0.93 on pairs); most of the lost score is which candidates are emitted
(spurious duplicates, unannotated curves, good candidates below threshold). This stage re-scores every candidate
from features the per-window network does not see together: duplicate structure inside the window, evidence along the
chain of the same curve through neighbouring windows, geometry statistics, image mode.

  bash cpu.sh 8 tools/stage2.py table <pred_dir>            -> <pred_dir>/cands.parquet (features; labels if GT exists)
  bash cpu.sh 8 tools/stage2.py cv <pred_dir> [n_folds]     -> grouped CV by well, official metric with OOF scores
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, infer, imio, data, geom, guard, store

DEC = dict(wide=3.0, max_gap=2, max_jump=64.0, simplify=0.75, sx=-0.5, sy=0.4)
# sx / sy (2026-12-07): sub-pixel registration of the traced line against the annotation frame. The decoder placed a
# stride-2 cell at 2c + 1 and a row pair at 2r + 0.5; the kept predictions sat +0.54 px to the right of the annotations
# they pair with, and the official metric on b12 gains +0.0017 +- 0.0004 (127 wells better, 24 worse) from this shift.      # wide 4 -> 3 on 12-06: runs of two cells are swept too (+0.13 +- 0.02 pt, 183 wells better / 22 worse)
DEC.update(json.loads(os.environ.get("DEC_JSON", "{}")))          # decoder experiments: group / theta / mode / ex_min / cw
MIN_PROB = float(os.environ.get("MIN_PROB", 0.0))
FEATS = ["prob", "qual", "msc", "zfrac", "m2", "length", "rows_frac", "row0", "row1", "w_mean", "frac_wide", "x_mean", "x_std",
         "x_min", "x_max", "jitter", "n_parts", "n_p50", "n_p20", "rank", "max_other", "n_dup_hi", "maxF_hi", "n_dup_any", "maxF_any",
         "n_xover", "ch_mean", "ch_len", "ch_min", "p_prev", "p_next", "mode_id", "Wimg", "ypos", "n_cand",
         "c_r", "c_g", "c_b", "c_sat", "c_dark", "ink_frac", "c_std",
         "src", "agree_f", "agree_p", "n_agree", "maxF_hi_same",
         "trk_K", "trk_Kmax", "trk_n", "trk_n30", "trk_rank", "trk_surplus", "trk_in_topK", "trk_cover", "trk_width", "trk_Kstd",
         "ens_n", "ens_pmax", "ens_pmin", "ens_f", "ens_p0", "ens_p1", "ens_p2", "ens_p3",
         "zw_out", "zw_mean", "zw_min", "zw_edge", "zl_out", "zl_mean", "zw_frac_rng",
         "cl_loo", "cl_frac50", "cl_frac90", "cl_med", "cl_qual", "cl_zfrac", "cl_rank", "cl_topk", "cl_dup", "cl_sat", "cl_ink", "cl_wmean", "cl_jit",
         "cl_rows", "cl_xstd", "cl_pos", "cl_span",
         "cc_mean", "cc_max", "cc_lone", "cc_self", "cc_dist", "wl_nconf", "wl_empty", "wl_ncand", "wl_lowq"]
ES_FEATS = ["es", "es_ch", "es_rank", "es_dl", "es_chmin", "es_n50"]      # honest embedding classifier (tools/embscore.py), cross-fitted models only
if os.environ.get("USE_ES", "0") == "1":
    FEATS = FEATS + ES_FEATS
POL_FEATS = ["pol", "pol_dl", "pol_rank"]     # well-level policy model on chain embeddings (tools/policy.py), cross-fitted models only
if os.environ.get("USE_POL", "0") == "1":
    FEATS = FEATS + POL_FEATS
FAM_FEATS = ["fam_n", "fam_w", "fam_16"]     # template familiarity: training wells of the first-stage model with the same (width, mode) / the same width / same mode within 16 px of width
if os.environ.get("USE_FAM", "0") == "1":
    FEATS = FEATS + FAM_FEATS


def fam_counts(ids):
    """Per well: how many wells of the first-stage model's training set share its (width, mode) and its width.
    FAM_SET = "all" (every training well) or "fold:k:n" (the model was trained without fold k of n)."""
    from collections import Counter
    spec = os.environ.get("FAM_SET", "all")
    w = data.wells_table(); tr = w[w.part != "b12"]
    if spec.startswith("fold:"):
        _, k_, n_ = spec.split(":")
        tr = tr[data.fold_of(tr.id.values, int(n_)) != int(k_)]
    meta = pd.concat([w[["id", "W", "mode"]], data.test_table()[["id", "W", "mode"]]]).drop_duplicates("id").set_index("id")
    c1 = Counter(zip(tr.W, tr["mode"])); c2 = Counter(tr.W); in_tr = set(tr.id)
    wm = {m_: np.sort(g_.W.values) for m_, g_ in tr.groupby("mode")}
    a = {}; b = {}; c = {}
    for i in ids:
        Wd, mo = int(meta.loc[i, "W"]), meta.loc[i, "mode"]; own = 1 if i in in_tr else 0
        a[i] = c1.get((Wd, mo), 0) - own; b[i] = c2.get(Wd, 0) - own
        ww = wm.get(mo)
        c[i] = (int(np.searchsorted(ww, Wd + 16, "right") - np.searchsorted(ww, Wd - 16, "left")) - own) if ww is not None else 0
    fam_counts.near = c
    return a, b
MODE_ID = {"rgb": 0, "rgba": 1, "pal": 2, "bw": 3, "gray": 4}


def decode(w, k, stride=2):
    lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32)
    ok = lo >= 0
    if DEC.get("row_thr") and "rp" in w:                      # rows whose mask peak is less confident than row_thr count as absent
        ok = ok & (w["rp"][k] >= 255.0 * DEC["row_thr"])
    pl = np.where(ok, stride * lo + (stride - 1) / 2 + 0.5, geom.INF).astype(np.float32)
    ph = np.where(ok, stride * hi + (stride - 1) / 2 + 0.5, -geom.INF).astype(np.float32)
    parts = geom.rows_to_polyline(pl, ph, y0=w["ya"] + (stride - 1) / 2, wide=DEC["wide"], max_gap=DEC["max_gap"], ystep=float(stride),
                                  max_jump=DEC["max_jump"], **{k_: v_ for k_, v_ in DEC.items() if k_ in ("group", "theta", "mode", "ex_min", "cw")})
    parts = [geom.simplify(p, DEC["simplify"]) for p in parts]
    return [p for p in parts if len(p) >= 2]


def interval_overlap(lo, hi, tol=2):
    """lo, hi: (n, R) int (-1 = absent). F[i, j]: harmonic mean of the shares of rows of i / j where both exist and their
    intervals are within `tol` cells - the row-based twin of the metric's F between two candidates (fast, no KD-tree)."""
    lo = lo.astype(np.float32); hi = hi.astype(np.float32)
    pres = lo >= 0
    d = np.maximum(0.0, np.maximum(lo[None, :, :] - hi[:, None, :], lo[:, None, :] - hi[None, :, :]))
    near = pres[:, None, :] & pres[None, :, :] & (d <= tol)
    cnt = near.sum(-1).astype(np.float64)
    npres = np.maximum(1, pres.sum(-1)).astype(np.float64)
    cov = cnt / npres[:, None]
    return 2 * cov * cov.T / np.maximum(cov + cov.T, 1e-9)


def ink_features(img, lo, hi, ok, stride=2):
    """Colour / stroke statistics of the image under a candidate: the darkest pixel of a 3x2 patch at the interval centre
    of every 4th present row. Returns mean ink colour (r, g, b in 0..1), saturation, darkness, share of rows that hit
    ink (dashed / dotted strokes hit less), and the colour spread along the curve."""
    v = np.flatnonzero(ok)[::4]
    if len(v) == 0:
        return dict(c_r=1.0, c_g=1.0, c_b=1.0, c_sat=0.0, c_dark=0.0, ink_frac=0.0, c_std=0.0)
    H, W = img.shape[:2]
    y = np.clip(stride * v, 0, H - 2)
    x = np.clip(np.rint(stride * (lo[v] + hi[v]) / 2.0 + 0.5).astype(np.int64), 1, W - 2)
    patch = np.stack([img[y + dy, x + dx] for dy in (0, 1) for dx in (-1, 0, 1)], 1).astype(np.float32)     # (n, 6, 3)
    lum = patch.min(2)                                                                                        # darkest channel
    j = lum.argmin(1)
    px = patch[np.arange(len(v)), j] / 255.0
    ink = lum.min(1) < 200
    if ink.any():
        c = px[ink].mean(0); sd = float(px[ink].std(0).mean())
    else:
        c = px.mean(0); sd = 0.0
    mx, mn = float(c.max()), float(c.min())
    return dict(c_r=float(c[0]), c_g=float(c[1]), c_b=float(c[2]), c_sat=(mx - mn) / max(mx, 1e-6), c_dark=1.0 - mx,
                ink_frac=float(ink.mean()), c_std=sd)


ZNAMES = ("zw_out", "zw_mean", "zw_min", "zw_edge", "zl_out", "zl_mean", "zw_frac_rng")


def zone_profiles(ws, half=4):
    """Zone head pooled over the well. The zone's x-range belongs to a whole depth section, a single window sees only a
    piece of the curves that define it. Returns (well profile (Wz,), per-window local profile (n, Wz)) or (None, None)."""
    zs = [w.get("zcol") for w in ws]
    if not zs or any(z is None for z in zs) or len(set(len(z) for z in zs)) != 1 or len(zs[0]) == 0:
        return None, None
    Z = np.stack(zs).astype(np.float32)
    well = Z.mean(0)
    cs = np.concatenate([np.zeros((1, Z.shape[1]), np.float32), np.cumsum(Z, 0)])
    n = len(Z); i = np.arange(n); a = np.maximum(0, i - half); b = np.minimum(n, i + half + 1)
    loc = (cs[b] - cs[a]) / (b - a)[:, None]
    return well, loc


def zone_features(xc, zw, zl):
    """xc: x (px) of the candidate at its present rows. zw / zl: well and local column profiles at stride 8."""
    if zw is None or len(xc) == 0:
        return {n_: np.nan for n_ in ZNAMES}
    j = np.clip((xc / 8.0).astype(np.int64), 0, len(zw) - 1)
    a = zw[j]; b = zl[j]
    inside = zw >= 0.5
    edges = np.flatnonzero(inside[1:] != inside[:-1]) + 1
    xm = float(xc.mean()) / 8.0
    de = float(np.abs(edges - xm).min()) * 8.0 if len(edges) else 4000.0
    sign = 1.0 if inside[int(np.clip(xm, 0, len(zw) - 1))] else -1.0
    lo_, hi_ = int(np.clip(xc.min() / 8.0, 0, len(zw) - 1)), int(np.clip(xc.max() / 8.0, 0, len(zw) - 1))
    return dict(zw_out=float((a < 0.5).mean()), zw_mean=float(a.mean()), zw_min=float(a.min()), zw_edge=sign * min(de, 4000.0),
                zl_out=float((b < 0.5).mean()), zl_mean=float(b.mean()), zw_frac_rng=float(inside[lo_:hi_ + 1].mean()))


def ens_features(w, k):
    """Merged dumps (several models / views): per-member scores of the candidate. Single dumps: neutral values."""
    if "ens_p" not in w:
        p = float(w["prob"][k])
        return dict(ens_n=1.0, ens_pmax=p, ens_pmin=p, ens_f=1.0, ens_p0=p, ens_p1=p, ens_p2=p, ens_p3=p)
    e = np.asarray(w["ens_p"][k], np.float32)
    d = dict(ens_n=float((e > 0).sum()), ens_pmax=float(e.max()), ens_pmin=float(e.min()), ens_f=float(w["ens_f"][k]))
    for j in range(4):
        d[f"ens_p{j}"] = float(e[j]) if j < len(e) else float(e.mean())
    return d


def add_track_features(rows, W):
    """Well-level count consistency. The number of curves in a track is (almost) constant along a well, so the count seen
    in the other windows tells how many candidates of a track should survive in this one.
    Tracks = connected x-intervals of the confident candidates' core ranges over the whole well."""
    names = ("trk_K", "trk_Kmax", "trk_n", "trk_n30", "trk_rank", "trk_surplus", "trk_in_topK", "trk_cover", "trk_width", "trk_Kstd")
    for r in rows:
        for n_ in names:
            r[n_] = 0.0
        r["trk"] = -1
    if not rows:
        return
    xc = np.array([r["x_mean"] * W for r in rows]); sd = np.array([r["x_std"] for r in rows])
    xa = np.maximum(np.array([r["x_min"] * W for r in rows]), xc - 2 * sd - 4); xb = np.minimum(np.array([r["x_max"] * W for r in rows]), xc + 2 * sd + 4)
    pr = np.array([r["prob"] for r in rows]); ya = np.array([r["ya"] for r in rows])
    conf = pr >= 0.5
    if not conf.any():
        return
    iv = sorted(zip(xa[conf].tolist(), xb[conf].tolist()))
    tracks = []
    for a, b in iv:
        if tracks and a <= tracks[-1][1] + 6:
            tracks[-1][1] = max(tracks[-1][1], b)
        else:
            tracks.append([a, b])
    tr = np.array(tracks)
    mid = (tr[:, 0] + tr[:, 1]) / 2
    inside = (xc[:, None] >= tr[None, :, 0] - 6) & (xc[:, None] <= tr[None, :, 1] + 6)
    t_of = np.where(inside.any(1), inside.argmax(1), np.abs(xc[:, None] - mid[None, :]).argmin(1))
    wins = np.unique(ya); nwin = len(wins)
    for t in range(len(tr)):
        ix = np.flatnonzero(t_of == t)
        if len(ix) == 0:
            continue
        cnt50 = {}; cnt30 = {}
        for i in ix:
            if pr[i] >= 0.5: cnt50[ya[i]] = cnt50.get(ya[i], 0) + 1
            if pr[i] >= 0.3: cnt30[ya[i]] = cnt30.get(ya[i], 0) + 1
        vals = np.array(list(cnt50.values())) if cnt50 else np.zeros(1)
        K = float(np.median(vals)); Kmax = float(vals.max()); Kstd = float(vals.std()); cover = len(cnt50) / max(1, nwin)
        by_w = {}
        for i in ix:
            by_w.setdefault(ya[i], []).append(i)
        for y, lst in by_w.items():
            lst = sorted(lst, key=lambda i: -pr[i])
            for rk, i in enumerate(lst):
                r = rows[i]
                r["trk_K"] = K; r["trk_Kmax"] = Kmax; r["trk_n"] = float(cnt50.get(y, 0)); r["trk_n30"] = float(cnt30.get(y, 0)); r["trk_rank"] = float(rk)
                r["trk_surplus"] = float(cnt50.get(y, 0)) - K; r["trk_in_topK"] = float(rk < K); r["trk_cover"] = cover
                r["trk_width"] = float(tr[t, 1] - tr[t, 0]); r["trk_Kstd"] = Kstd; r["trk"] = int(t)


def add_cover_features(rows, W, n_windows):
    """The zone is a set of tracks, and predictions outside it are ignored. A candidate that is alone in its x-range over
    the whole well (no confident curve of another chain ever shares it) is therefore either free (its track is not
    annotated) or the one annotated curve of a track the first stage misjudged - never an extra curve next to annotated
    ones. cc_* measure how much of the candidate's x-range other chains' confident candidates cover, over the well."""
    for r in rows:
        r["cc_mean"] = r["cc_max"] = r["cc_lone"] = r["cc_self"] = r["cc_dist"] = np.nan
        r["wl_nconf"] = r["wl_empty"] = r["wl_ncand"] = r["wl_lowq"] = np.nan
    if not rows:
        return
    # well-level context: how many confident curves does this well show per window, how often none at all
    ya_ = np.array([r["ya"] for r in rows]); pr_ = np.array([r["prob"] for r in rows]); ql_ = np.array([r["qual"] for r in rows])
    wins_ = np.unique(ya_)
    ncf = np.array([((ya_ == y) & (pr_ >= 0.5)).sum() for y in wins_], np.float64)
    nlq = np.array([((ya_ == y) & (pr_ < 0.5) & (ql_ >= 0.8)).sum() for y in wins_], np.float64)       # well-traced curves the model does not believe in
    wl = dict(wl_nconf=float(ncf.sum() / max(1, n_windows)), wl_empty=float(1.0 - (ncf > 0).sum() / max(1, n_windows)), wl_ncand=float(len(rows) / max(1, n_windows)),
              wl_lowq=float(nlq.sum() / max(1, n_windows)))
    for r in rows:
        r.update(wl)
    nb = int(np.ceil(W / 8.0)) + 2
    xc = np.array([r["x_mean"] * W for r in rows]); sd = np.array([r["x_std"] for r in rows])
    xa = np.maximum(np.array([r["x_min"] * W for r in rows]), xc - 2 * sd - 4); xb = np.minimum(np.array([r["x_max"] * W for r in rows]), xc + 2 * sd + 4)
    a = np.clip((xa / 8).astype(np.int64), 0, nb - 1); b = np.clip((xb / 8).astype(np.int64), 0, nb - 1)
    pr = np.array([r["prob"] for r in rows]); ya = np.array([r["ya"] for r in rows]); ch = np.array([r.get("ch", -1) for r in rows])
    conf = pr >= 0.5
    by_w = {}
    for i in np.flatnonzero(conf):
        by_w.setdefault(ya[i], []).append(i)
    tot = np.zeros(nb); own = {}
    for y, ix in by_w.items():
        c = np.zeros(nb, bool)
        for i in ix:
            c[a[i]: b[i] + 1] = True
        tot += c
        for c_ in set(int(ch[i]) for i in ix if ch[i] >= 0):       # cover of this window without the chain's own members
            c2 = np.zeros(nb, bool)
            for i in ix:
                if ch[i] != c_:
                    c2[a[i]: b[i] + 1] = True
            if c_ not in own:
                own[c_] = np.zeros(nb)
            own[c_] += c.astype(np.float64) - c2
    nw = float(max(1, n_windows))
    any_other = tot > 0
    idx_cov = np.flatnonzero(any_other)
    for i, r in enumerate(rows):
        o = own.get(int(ch[i])) if ch[i] >= 0 else None
        prof = (tot - o) if o is not None else tot
        seg = prof[a[i]: b[i] + 1] / nw
        r["cc_mean"] = float(seg.mean()); r["cc_max"] = float(seg.max()); r["cc_lone"] = float(seg.max() < 0.03)
        r["cc_self"] = float((o[a[i]: b[i] + 1] / nw).mean()) if o is not None else 0.0
        mid = 0.5 * (a[i] + b[i])
        r["cc_dist"] = float(np.abs(np.flatnonzero(prof > 0.03 * nw) - mid).min() * 8.0) if (prof > 0.03 * nw).any() else 4000.0


CL_NAMES = ("cl_loo", "cl_frac50", "cl_frac90", "cl_med", "cl_qual", "cl_zfrac", "cl_rank", "cl_topk", "cl_dup", "cl_sat", "cl_ink", "cl_wmean", "cl_jit",
            "cl_rows", "cl_xstd", "cl_pos", "cl_span")


def add_chain_features(rows, n_windows):
    """One physical curve is annotated along the whole section or not at all: pool the evidence over its chain.
    cl_loo = mean logit of the OTHER windows of the chain (the candidate's own score is not in it)."""
    for r in rows:
        for n_ in CL_NAMES:
            r[n_] = np.nan
    by = {}
    for i, r in enumerate(rows):
        if r.get("ch", -1) >= 0:
            by.setdefault(r["ch"], []).append(i)
    for ch, ix in by.items():
        p = np.clip(np.array([rows[i]["prob"] for i in ix], np.float64), 1e-4, 1 - 1e-4); lg = np.log(p / (1 - p))
        n = len(ix); sm = lg.sum()
        get = lambda k: float(np.mean([rows[i][k] for i in ix]))
        agg = dict(cl_frac50=float((p >= 0.5).mean()), cl_frac90=float((p >= 0.9).mean()), cl_med=float(np.median(lg)), cl_qual=get("qual"), cl_zfrac=get("zfrac"),
                   cl_rank=get("rank"), cl_topk=get("trk_in_topK"), cl_dup=get("n_dup_hi"), cl_sat=get("c_sat"), cl_ink=get("ink_frac"), cl_wmean=get("w_mean"),
                   cl_jit=get("jitter"), cl_rows=get("rows_frac"), cl_xstd=get("x_std"), cl_span=float(n) / max(1, n_windows))
        order = np.argsort([rows[i]["ya"] for i in ix])
        for rank_, j in enumerate(order):
            i = ix[j]
            rows[i].update(agg)
            rows[i]["cl_loo"] = float((sm - lg[j]) / (n - 1)) if n > 1 else np.nan
            rows[i]["cl_pos"] = rank_ / max(1, n - 1)


def well_table(args):
    pred, wid, meta = args
    try:
        ws = infer.load_dump(f"{pred}/{wid}.npz")
        st = store.open_store(wid)
        m = mt.M()
        has_gt = os.path.exists(f"/workspace/rogii/work/ann/npz/{wid}.npz") and meta.get("gt", True)
        if has_gt:
            curves, zone = imio.load_ann(wid)
            zone = np.asarray(zone, float)
            G_all = m._Parts(mt.to_arrays(curves))
            zwin = {int(ya): zc for ya, zc in mt.windows(zone)}
        ids, nch = infer.link_chains_overlap(ws, tau_link=0.0)          # through the rows both windows saw; edge continuity for old dumps
        zw_prof, zl_prof = zone_profiles(ws)
        # chain statistics
        lg_sum = np.zeros(nch); lg_min = np.full(nch, 9.0); cnt = np.zeros(nch)
        for w, cid in zip(ws, ids):
            p = np.clip(w["prob"].astype(np.float64), 1e-4, 1 - 1e-4); l = np.log(p / (1 - p))
            mk = cid >= 0
            np.add.at(lg_sum, cid[mk], l[mk]); np.add.at(cnt, cid[mk], 1); np.minimum.at(lg_min, cid[mk], l[mk])
        cid2prob = [dict(zip(cid.tolist(), w["prob"].tolist())) for w, cid in zip(ws, ids)]
        rows = []
        for wi, (w, cid) in enumerate(zip(ws, ids)):
            R = w["lo"].shape[1] if len(w["prob"]) else 0
            cand = []
            for k in range(len(w["prob"])):
                ok = w["lo"][k] >= 0
                if ok.sum() < 6:
                    continue
                parts = decode(w, k)
                L = infer.piece_len(parts) if parts else 0.0
                if L < 50:
                    continue
                arr = mt.to_arrays([parts])
                if not arr:
                    continue
                sp = m._Sampled(*m._sample_curve(arr[0]))
                cand.append((k, parts, sp, L, ok))
            if not cand:
                continue
            n = len(cand)
            img = st.crop(w["ya"], w["yb"], 0, st.W)
            probs = np.array([w["prob"][c[0]] for c in cand])
            order = np.argsort(-probs)
            ks = [c[0] for c in cand]
            Fcc = interval_overlap(w["lo"][ks], w["hi"][ks]) if n > 1 else np.ones((1, 1))
            srcs = np.asarray(w["src"])[ks].astype(np.int64)
            xr = np.array([[c[2].pts[:, 0].min(), c[2].pts[:, 0].max()] for c in cand])
            # labels (score-ordered greedy one-to-one against the annotation, exactly the metric's clipping)
            paired = np.full(n, np.nan); bestF = np.full(n, np.nan); counted = np.zeros(n, bool); ng_win = np.nan
            if has_gt and w["ya"] in zwin:
                zc = zwin[w["ya"]]
                G = G_all.window(zc)
                ng_win = float(len(G))
                prep = [m._prepare_sampled([c[2]], zc) for c in cand]
                idx = [i for i in range(n) if prep[i] is not None]
                counted[idx] = True
                if G and idx:
                    F, _, _ = mt.f_matrix(G, [prep[i] for i in idx])
                    taken = np.zeros(len(G), bool)
                    paired[idx] = 0.0
                    bestF[idx] = F.max(1)
                    for j in sorted(range(len(idx)), key=lambda t: -probs[idx[t]]):
                        f = np.where(taken, 0.0, F[j])
                        g = int(f.argmax())
                        if f[g] >= 0.5:
                            taken[g] = True; paired[idx[j]] = 1.0
                elif idx:
                    paired[idx] = 0.0 if G else np.nan; bestF[idx] = 0.0
            for i, (k, parts, sp, L, ok) in enumerate(cand):
                lo = w["lo"][k][ok].astype(np.float32); hi = w["hi"][k][ok].astype(np.float32)
                c = (lo + hi) * 0.5; wd = (hi - lo)
                v = np.flatnonzero(ok)
                hi_mask = probs > probs[i]
                fo = Fcc[i].copy(); fo[i] = 0.0
                xo = (np.minimum(xr[:, 1], xr[i, 1]) - np.maximum(xr[:, 0], xr[i, 0])) / max(1.0, xr[i, 1] - xr[i, 0])
                ch = cid[k]
                oth = srcs != srcs[i]                      # candidates of the other views (multi-view inference)
                fa = fo * oth
                ja = int(fa.argmax()) if oth.any() else -1
                same_hi = hi_mask & ~oth
                rows.append(dict(
                    src=int(srcs[i]), agree_f=float(fa[ja]) if ja >= 0 else 0.0, agree_p=float(probs[ja]) if ja >= 0 and fa[ja] >= 0.5 else 0.0,
                    n_agree=int((fa >= 0.5).sum()), maxF_hi_same=float((fo * same_hi).max()) if n > 1 else 0.0,
                    id=wid, ya=w["ya"], k=int(k), gi=int(w["gi"][k]) if "gi" in w else -1, prob=float(probs[i]), qual=float(w["qual"][k]), msc=float(w["msc"][k]),
                    zfrac=float(w["zfrac"][k]), m2=float(1 - w["mult"][k][0]) if w["mult"].shape[1] > 1 else 0.0,
                    length=L, rows_frac=float(ok.mean()), row0=float(v[0] / R), row1=float(v[-1] / R), w_mean=float(wd.mean()),
                    frac_wide=float((wd > 2).mean()), x_mean=float(2 * c.mean() / meta["W"]), x_std=float(2 * c.std()),
                    x_min=float(2 * lo.min() / meta["W"]), x_max=float(2 * hi.max() / meta["W"]),
                    jitter=float(np.abs(np.diff(c)).mean()) if len(c) > 1 else 0.0, n_parts=len(parts),
                    n_p50=int((probs >= 0.5).sum()), n_p20=int((probs >= 0.2).sum()), rank=int((probs > probs[i]).sum()),
                    max_other=float(np.delete(probs, i).max()) if n > 1 else 0.0,
                    n_dup_hi=int(((fo >= 0.5) & hi_mask).sum()), maxF_hi=float((fo * hi_mask).max()) if n > 1 else 0.0,
                    n_dup_any=int((fo >= 0.5).sum()), maxF_any=float(fo.max()) if n > 1 else 0.0,
                    n_xover=int((np.delete(xo, i) > 0.5).sum()) if n > 1 else 0,
                    ch_mean=float(lg_sum[ch] / max(1, cnt[ch])) if ch >= 0 else 0.0, ch_len=float(cnt[ch]) if ch >= 0 else 0.0,
                    ch_min=float(lg_min[ch]) if ch >= 0 else 0.0,
                    p_prev=float(cid2prob[wi - 1].get(int(ch), 0.0)) if wi > 0 and ch >= 0 else 0.0,
                    p_next=float(cid2prob[wi + 1].get(int(ch), 0.0)) if wi + 1 < len(ws) and ch >= 0 else 0.0,
                    mode_id=MODE_ID.get(meta["mode"], 0), Wimg=meta["W"], ypos=float(w["ya"] / max(1, meta["H"])), n_cand=n,
                    paired=paired[i], bestF=bestF[i], counted=bool(counted[i]), ng_win=ng_win,
                    ch=int(ch), dup_k=int(ks[int(np.argmax(np.where((fo >= 0.5) & hi_mask, probs, -1.0)))]) if ((fo >= 0.5) & hi_mask).any() else -1,
                    **ens_features(w, k),
                    **zone_features(2.0 * c + 1.0, zw_prof, zl_prof[wi] if zl_prof is not None else None),
                    **ink_features(img, w["lo"][k].astype(np.float32), w["hi"][k].astype(np.float32), ok)))
        st.close()
        add_track_features(rows, meta["W"])
        add_chain_features(rows, len(ws))
        add_cover_features(rows, meta["W"], len(ws))
        nsc = len(set(r["ya"] for r in rows if r["ng_win"] == r["ng_win"] and r["ng_win"] > 0))
        for r in rows:
            r["nw_sc"] = float(nsc)
        return rows
    except Exception:
        import traceback
        return [dict(id=wid, err=traceback.format_exc()[-500:])]


def load_table(pred, name="cands.parquet"):
    """Candidate table of a dump + (if tools/embscore.py has run) the embedding classifier's score and its context."""
    d = pd.read_parquet(f"{pred}/{name}")
    fa, fb = fam_counts(d.id.unique())
    d["fam_n"] = d.id.map(fa).astype(np.float64); d["fam_w"] = d.id.map(fb).astype(np.float64); d["fam_16"] = d.id.map(fam_counts.near).astype(np.float64)
    for c_ in ES_FEATS + POL_FEATS:
        d[c_] = np.nan
    ptag = os.environ.get("POL_TAG", "pol")
    if os.path.exists(f"{pred}/{ptag}.parquet"):
        e = pd.read_parquet(f"{pred}/{ptag}.parquet").set_index(["id", "ya", "k"])[ptag]
        d["pol"] = e.reindex(pd.MultiIndex.from_frame(d[["id", "ya", "k"]])).values
        pc = np.clip(d.prob.values.astype(np.float64), 1e-4, 1 - 1e-4); ec = np.clip(d.pol.values.astype(np.float64), 1e-4, 1 - 1e-4)
        d["pol_dl"] = np.log(ec / (1 - ec)) - np.log(pc / (1 - pc))
        d["pol_rank"] = d.groupby(["id", "ya"]).pol.rank(ascending=False, method="first") - 1
    if os.path.exists(f"{pred}/es.parquet"):
        e = pd.read_parquet(f"{pred}/es.parquet").set_index(["id", "ya", "k"]).es
        d["es"] = e.reindex(pd.MultiIndex.from_frame(d[["id", "ya", "k"]])).values
        s_ = d.es.astype(np.float64)
        has = (d.ch >= 0) & s_.notna()
        g = d[has].assign(_s=s_[has]).groupby(["id", "ch"])._s
        sm = g.transform("sum"); ct = g.transform("count"); mn = g.transform("min")
        d.loc[has, "es_ch"] = np.where(ct > 1, (sm - s_[has]) / np.maximum(ct - 1, 1), np.nan)      # the OTHER windows of the chain
        d.loc[has, "es_chmin"] = mn
        d["es_rank"] = d.groupby(["id", "ya"]).es.rank(ascending=False, method="first") - 1
        pc = np.clip(d.prob.values.astype(np.float64), 1e-4, 1 - 1e-4); ec = np.clip(s_.values, 1e-4, 1 - 1e-4)
        d["es_dl"] = np.log(ec / (1 - ec)) - np.log(pc / (1 - pc))
        d["es_n50"] = (s_ >= 0.5).groupby([d.id, d.ya]).transform("sum").values
    return d


def build_table(pred, part=None):
    """part = (i, n): only every n-th well starting at i, written to cands.part<i>of<n>.parquet (several processes share a table)."""
    wells = pd.concat([data.wells_table()[["id", "W", "H", "mode"]], data.test_table()[["id", "W", "H", "mode"]]]).set_index("id")
    ids = sorted(f[:-4] for f in os.listdir(pred) if f.endswith(".npz") and ".part" not in f)
    if part is not None:
        order = sorted(ids, key=lambda i: -int(wells.loc[i, "H"]))           # balance the parts by scan height
        ids = sorted(order[part[0]::part[1]])
    jobs = [(pred, i, dict(W=int(wells.loc[i, "W"]), H=int(wells.loc[i, "H"]), mode=wells.loc[i, "mode"])) for i in ids]
    with get_context("fork").Pool(8) as pool:
        res = pool.map(well_table, jobs, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d.columns and d.err.notna().any():
        print("ERRORS", int(d.err.notna().sum())); print(d[d.err.notna()].err.iloc[0]); d = d[d.err.isna()].drop(columns=["err"])
    d.to_parquet(f"{pred}/cands.parquet" if part is None else f"{pred}/cands.part{part[0]}of{part[1]}.parquet")
    return d


_CUTS = {}


def _cuts_of(wid):
    """Seam rows of a well from DEC["cut_file"] (parquet: id, y, x0, x1[, score]); DEC["cut_min"] = minimum score."""
    f = DEC["cut_file"]
    if f not in _CUTS:
        t = pd.read_parquet(f)
        if "score" in t.columns and DEC.get("cut_min") is not None:
            t = t[t.score >= DEC["cut_min"]]
        xw = bool(DEC.get("cut_x", True))
        _CUTS[f] = {i: [(float(r.y), float(r.x0) if xw else None, float(r.x1) if xw else None) for r in g.itertuples()] for i, g in t.groupby("id")}
    return _CUTS[f].get(wid)


def well_curves(pred, wid, g, col, tau, use_mult=False, mult_tau=0.5, zmin=0.0, tau_end=None):
    """Submission curves of one well when candidate scores come from column `col` of its candidate table.
    tau_end: after scoring, cut kept candidates at predicted annotation ends (end-point head)."""
    ws = infer.load_dump(f"{pred}/{wid}.npz")
    km = {(int(r.ya), int(r.k)): float(getattr(r, col)) for r in g.itertuples()} if g is not None else {}
    out = []
    rc = DEC.get("recolor"); rb = DEC.get("ribbon"); st = store.open_store(wid) if (rc or rb) else None
    cuts = _cuts_of(wid) if DEC.get("cut_file") else None
    for w in ws:
        p = np.array([km.get((w["ya"], k), 0.0) for k in range(len(w["prob"]))], np.float32)
        w2 = dict(w); w2["prob"] = p
        if tau_end is not None:
            w2, _ = infer.split_at_ends(w2, tau_end=tau_end)
        if cuts:                                               # section seams: candidates that run through one are split there
            cw = [c_ for c_ in cuts if w["ya"] < c_[0] < w["yb"]]
            if cw:
                w2, _ = infer.split_at_rows(w2, cw, tau=min(tau, 0.2))
        if rc and int((p >= tau).sum()) >= int(rc.get("min_kept", 2)):          # bundles: re-deal the rows among the strands by ink colour
            img = st.crop(w["ya"], min(st.H, w["yb"]), 0, st.W)
            w2, _ = infer.recolor_bundles(w2, tau, img, **{k_: v_ for k_, v_ in rc.items() if k_ != "min_kept"})
        if rb is not None and int((p >= tau).sum()) >= int(rb.get("min_members", 3)):   # ribbons: follow every strand's colour at full resolution
            img = st.crop(w["ya"], min(st.H, w["yb"]), 0, st.W)
            w2, _ = infer.track_ribbons(w2, tau, img, **rb)
        out.append(infer.window_curves(w2, tau=tau, use_mult=use_mult, mult_tau=mult_tau, zmin=zmin, **{k: v for k, v in DEC.items() if k not in ("recolor", "ribbon", "cut_file", "cut_min", "cut_x")}))
    if st is not None:
        st.close()
    return infer.pack(out)[:300]


def _wc_job(a):
    pred, wid, g, col, tau, kw = a
    return wid, mt.curves_to_json(well_curves(pred, wid, g, col, tau, **kw))


def score_with(pred, table, col, tau, sol, pool=None, **kw):
    """Official metric when candidate scores are replaced by `col` of the table."""
    by = {wid: g[["ya", "k", col]] for wid, g in table.groupby("id")}
    jobs = [(pred, wid, by[wid], col, tau, kw) for wid in sorted(by)]
    rows = pool.map(_wc_job, jobs, chunksize=4) if pool is not None else [_wc_job(j) for j in jobs]
    sub = pd.DataFrame(rows, columns=["id", "curves"])
    mean, pw = mt.score_frames(sol[sol.id.isin(sub.id)], sub, n_jobs=8)
    return mean, pw


L2_FEATS = ["s2", "c2_mean", "c2_loo", "c2_min", "c2_max", "c2_n", "c2_frac50", "c2_prev", "c2_next", "t2_K", "t2_n", "t2_rank", "t2_in_topK",
            "t2_surplus", "w2_n50", "w2_rank", "d2_s2", "d2_diff", "well_n50_mean", "well_s2_mean"]


def level2_features(d, col="s2"):
    """Second pass: the first-pass score of a candidate seen in context - along its chain through the well, inside its
    track (count consistency with first-pass scores instead of raw scores), inside its window, against the stronger
    candidate it overlaps. Computed from the candidate table alone."""
    d = d.copy()
    s = d[col].astype(np.float64).fillna(0.0)
    d["_s"] = s; d["_c50"] = (s >= 0.5).astype(np.float64)
    # chain
    hasch = d.ch >= 0
    g = d[hasch].groupby(["id", "ch"])["_s"]
    agg = g.agg(["sum", "count", "min", "max"]); a50 = d[hasch].groupby(["id", "ch"])["_c50"].mean()
    key = pd.MultiIndex.from_frame(d[["id", "ch"]])
    sm = agg["sum"].reindex(key).values; ct = agg["count"].reindex(key).values
    d["c2_mean"] = np.where(hasch, sm / np.maximum(ct, 1), s)
    d["c2_loo"] = np.where(hasch & (ct > 1), (sm - s) / np.maximum(ct - 1, 1), np.nan)
    d["c2_min"] = np.where(hasch, agg["min"].reindex(key).values, s); d["c2_max"] = np.where(hasch, agg["max"].reindex(key).values, s)
    d["c2_n"] = np.where(hasch, ct, 1.0); d["c2_frac50"] = np.where(hasch, a50.reindex(key).values, d["_c50"])
    # same chain in the previous / next window
    look = d[hasch].groupby(["id", "ch", "ya"])["_s"].max()
    for name, dy in (("c2_prev", -1600), ("c2_next", 1600)):
        k2 = pd.MultiIndex.from_arrays([d.id, d.ch, d.ya + dy])
        d[name] = np.where(hasch, look.reindex(k2).values, np.nan)
    # track
    cnt = d.groupby(["id", "trk", "ya"])["_c50"].sum()
    K = cnt[cnt > 0].groupby(level=[0, 1]).median()
    kt = pd.MultiIndex.from_frame(d[["id", "trk"]]); kty = pd.MultiIndex.from_frame(d[["id", "trk", "ya"]])
    d["t2_K"] = K.reindex(kt).fillna(0.0).values; d["t2_n"] = cnt.reindex(kty).values
    d["t2_rank"] = d.groupby(["id", "trk", "ya"])["_s"].rank(ascending=False, method="first").values - 1
    d["t2_in_topK"] = (d.t2_rank < d.t2_K).astype(np.float64); d["t2_surplus"] = d.t2_n - d.t2_K
    # window
    d["w2_n50"] = d.groupby(["id", "ya"])["_c50"].transform("sum"); d["w2_rank"] = d.groupby(["id", "ya"])["_s"].rank(ascending=False, method="first") - 1
    # the stronger candidate this one overlaps
    byk = d.set_index(["id", "ya", "k"])["_s"]
    kk = pd.MultiIndex.from_arrays([d.id, d.ya, d.dup_k])
    ds = byk.reindex(kk).values
    d["d2_s2"] = np.where(d.dup_k >= 0, ds, np.nan); d["d2_diff"] = d.d2_s2 - s
    # well
    wn = d.groupby(["id", "ya"])["_c50"].sum().groupby(level=0).mean()
    d["well_n50_mean"] = d.id.map(wn); d["well_s2_mean"] = d.id.map(d.groupby("id")["_s"].mean())
    return d.drop(columns=["_s", "_c50"])


def metric_weights(t):
    """Weight of a candidate's keep / drop decision in the competition score: a window counts 1 / (scored windows of the
    well) and inside it a wrong decision moves the score by about 1 / (annotated curves + 1). Normalised to mean 1."""
    w = 1.0 / np.maximum(1.0, t.nw_sc.fillna(1.0).values) / (np.maximum(0.0, t.ng_win.fillna(1.0).values) + 1.0)
    return w / w.mean()


LGB = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=5.0, n_jobs=8, verbose=-1)


def extra_rows():
    """12-20: candidates of further unseen labelled wells (S2_EXTRA = merged dump folders, comma-separated) for the training of the second stage; S2_BADW = list of wells whose annotation
    does not belong to the scan (never trained on)."""
    bad = set(open(os.environ["S2_BADW"]).read().split()) if os.environ.get("S2_BADW") else set()
    xs = [load_table(q) for q in os.environ.get("S2_EXTRA", "").split(",") if q]
    xs = [x[x.counted & x.paired.notna() & ~x.id.isin(bad)] for x in xs]
    return (pd.concat(xs, ignore_index=True).assign(dom=1.0) if xs else None), bad                 # dom: 1 = candidates of another model on further wells, 0 = the model's own


if __name__ == "__main__":
    cmd, pred = sys.argv[1], sys.argv[2]
    t0 = time.time()
    if cmd == "table":
        d = build_table(pred)
        c = d[d.counted]
        print(f"{d.id.nunique()} wells, {len(d)} candidates, counted by the metric {len(c)}, paired share {c.paired.mean():.3f}, {time.time() - t0:.0f}s")
    elif cmd == "tpart":                                   # stage2.py tpart <pred_dir> <i> <n>
        i, n = int(sys.argv[3]), int(sys.argv[4])
        d = build_table(pred, (i, n))
        print(f"part {i}/{n}: {d.id.nunique() if len(d) else 0} wells, {len(d)} candidates, {time.time() - t0:.0f}s")
    elif cmd == "tmerge":                                  # stage2.py tmerge <pred_dir> <n>
        n = int(sys.argv[3])
        d = pd.concat([pd.read_parquet(f"{pred}/cands.part{i}of{n}.parquet") for i in range(n)], ignore_index=True).sort_values(["id", "ya", "k"]).reset_index(drop=True)
        n_dump = len([f for f in os.listdir(pred) if f.endswith(".npz") and ".part" not in f])
        assert d.id.nunique() <= n_dump
        d.to_parquet(f"{pred}/cands.parquet")
        c = d[d.counted]
        print(f"{d.id.nunique()} wells (dump files {n_dump}), {len(d)} candidates, counted by the metric {len(c)}, paired share {c.paired.mean():.3f}, {time.time() - t0:.0f}s")
    elif cmd == "cv":
        import lightgbm as lgb
        from sklearn.model_selection import GroupKFold
        nf = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        skw = dict(use_mult=True) if (len(sys.argv) > 4 and sys.argv[4] == "mult") else {}     # emit multiplicity copies of kept candidates
        d = load_table(pred) if os.path.exists(f"{pred}/cands.parquet") else build_table(pred)
        wells = data.wells_table()
        tr = d[d.counted & d.paired.notna()].reset_index(drop=True)
        d["s2"] = np.nan
        oof = np.zeros(len(tr)); imp = np.zeros(len(FEATS))
        gkf = GroupKFold(n_splits=nf)
        P2 = {**LGB, **json.loads(os.environ.get("S2_PARAMS", "{}"))}          # model size from the environment (pipelines)
        XT, BADW = extra_rows()
        FEATS = FEATS + (["dom"] if XT is not None and os.environ.get("S2_FLAG") == "1" else []); d["dom"] = 0.0; tr["dom"] = 0.0; imp = np.zeros(len(FEATS))
        for f, (a, b) in enumerate(gkf.split(tr, tr.paired, tr.id)):
            mdl = lgb.LGBMClassifier(**P2)
            if XT is None and not BADW:
                mdl.fit(tr.loc[a, FEATS], tr.loc[a, "paired"])
            else:
                q = tr.loc[a]; q = q[~q.id.isin(BADW)]; nq = len(q); q = pd.concat([q[FEATS + ["paired"]], XT[FEATS + ["paired"]]], ignore_index=True) if XT is not None else q
                sw = np.ones(len(q)); sw[nq:] = float(os.environ.get("S2_XW", 1.0)); mdl.fit(q[FEATS], q["paired"], sample_weight=sw)
            oof[b] = mdl.predict_proba(tr.loc[b, FEATS])[:, 1]
            imp += mdl.booster_.feature_importance("gain")
            # candidates of the held-out wells that the metric does not count still need a score at test time
            te_ids = set(tr.loc[b, "id"])
            mk = d.id.isin(te_ids)
            d.loc[mk, "s2"] = mdl.predict_proba(d.loc[mk, FEATS])[:, 1]
        from sklearn.metrics import roc_auc_score, log_loss
        print(f"candidates {len(tr)} | paired share {tr.paired.mean():.3f} | AUC prob {roc_auc_score(tr.paired, tr.prob):.4f} -> stage2 {roc_auc_score(tr.paired, oof):.4f}"
              f" | logloss prob {log_loss(tr.paired, np.clip(tr.prob, 1e-4, 1 - 1e-4)):.4f} -> {log_loss(tr.paired, np.clip(oof, 1e-4, 1 - 1e-4)):.4f}")
        print("top features by gain:", ", ".join(f"{FEATS[i]}:{imp[i] / imp.sum():.3f}" for i in np.argsort(-imp)[:14]))
        if os.environ.get("S2_OUT"):                         # only the out-of-fold scores, under another table name
            d.to_parquet(f"{pred}/{os.environ['S2_OUT']}"); print(f"done {time.time() - t0:.0f}s"); sys.exit(0)
        parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
        sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
        mode = wells.set_index("id")["mode"]
        res = {}
        pool = get_context("fork").Pool(8)
        for col, taus in (("prob", (0.4, 0.5, 0.6)), ("s2", (0.3, 0.35, 0.4, 0.45, 0.5, 0.6))):
            for tau in taus:
                mean, pw = score_with(pred, d, col, tau, sol, pool=pool, **skw)
                s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
                rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
                res[(col, tau)] = s
                print(f"[{col} tau={tau}] mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index), flush=True)
        def _rew(sr):
            by_ = sr.groupby(mode.loc[sr.index]).mean()
            return sum(data.TEST_MODE_P[k] * by_[k] for k in by_.index) / sum(data.TEST_MODE_P[k] for k in by_.index)
        best_p = max((k for k in res if k[0] == "prob"), key=lambda k: _rew(res[k])); best_s = max((k for k in res if k[0] == "s2"), key=lambda k: _rew(res[k]))
        diff = res[best_s] - res[best_p]
        print(f"paired per-well gain of stage 2 ({best_s} vs {best_p}): {diff.mean():+.4f} +- {diff.std() / np.sqrt(len(diff)):.4f} (wells improved {int((diff > 0.002).sum())}, worse {int((diff < -0.002).sum())})")
        pool.close(); pool.join()
        d.to_parquet(f"{pred}/cands_s2.parquet")
        pd.DataFrame({f"{c}_{t}": v for (c, t), v in res.items()}).to_parquet(f"{pred}/s2_perwell.parquet")
        json.dump(dict(best_tau=float(best_s[1]), cv_mean=float(res[best_s].mean()), base_mean=float(res[best_p].mean()), cv_reweighted=float(_rew(res[best_s])),
                       base_reweighted=float(_rew(res[best_p])), base_tau=float(best_p[1])), open(f"{pred}/s2_cv.json", "w"))
        print(f"BEST s2 tau {best_s[1]}: mean {res[best_s].mean():.4f} reweighted {_rew(res[best_s]):.4f} | raw tau {best_p[1]}: mean {res[best_p].mean():.4f} reweighted {_rew(res[best_p]):.4f}")
    elif cmd == "cvx":
        # does extra second-stage training data help? stage2.py cvx <val_pred_dir> <extra_pred_dir> [n_folds]
        # Extra = candidates of TRAINING wells (in-sample for the first stage). Judged out-of-fold on the held-out wells.
        import lightgbm as lgb
        from sklearn.model_selection import GroupKFold
        from sklearn.metrics import roc_auc_score
        extra_dir = sys.argv[3]; nf = int(sys.argv[4]) if len(sys.argv) > 4 else 5
        d = load_table(pred)
        x = load_table(extra_dir) if os.path.exists(f"{extra_dir}/cands.parquet") else build_table(extra_dir)
        xt = x[x.counted & x.paired.notna()].reset_index(drop=True); xt0 = xt
        wells = data.wells_table()
        tr = d[d.counted & d.paired.notna()].reset_index(drop=True)
        print(f"held-out: {tr.id.nunique()} wells, {len(tr)} candidates, paired {tr.paired.mean():.3f}, AUC of prob {roc_auc_score(tr.paired, tr.prob):.4f} | "
              f"extra: {xt.id.nunique()} wells, {len(xt)} candidates, paired {xt.paired.mean():.3f}, AUC of prob {roc_auc_score(xt.paired, xt.prob):.4f}", flush=True)
        variants = json.loads(sys.argv[5]) if len(sys.argv) > 5 else [["val", 0.0, {}], ["val+extra", 1.0, {}], ["val+extra w0.4", 0.4, {}], ["extra only", -1.0, {}],
                                                                        ["val+extra big", 1.0, {"n_estimators": 900, "num_leaves": 31, "min_child_samples": 60}]]
        folds = list(GroupKFold(n_splits=nf).split(tr, tr.paired, tr.id))
        parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
        sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
        mode = wells.set_index("id")["mode"]; res = {}
        pool = get_context("fork").Pool(8)
        for name, wx, kw in variants:
            kw = dict(kw); wt = kw.pop("wt", None); wpow = kw.pop("wpow", 1.0); xnoise = kw.pop("xnoise", 0.0); iw = kw.pop("iw", False)
            col = "sx"; d[col] = np.nan; oof = np.zeros(len(tr))
            xt = xt0.copy()
            if xnoise > 0:      # in-sample class scores are sharper than held-out ones: blur them (logit noise) before the second stage learns from them
                rs = np.random.default_rng(0); pc = np.clip(xt.prob.values.astype(np.float64), 1e-4, 1 - 1e-4)
                xt["prob"] = 1.0 / (1.0 + np.exp(-(np.log(pc / (1 - pc)) + rs.normal(0, xnoise, len(xt)))))
                print(f"   [{name}] AUC of the blurred class score on training wells: {roc_auc_score(xt.paired, xt.prob):.4f}", flush=True)
            mw_tr = metric_weights(tr) ** wpow if wt == "metric" else np.ones(len(tr)); mw_x = metric_weights(xt) ** wpow if wt == "metric" else np.ones(len(xt))
            for a, b in folds:
                if wx < 0:
                    X, y, sw = xt[FEATS], xt.paired, mw_x
                elif wx == 0:
                    X, y, sw = tr.loc[a, FEATS], tr.loc[a, "paired"], mw_tr[a]
                else:
                    X = pd.concat([tr.loc[a, FEATS], xt[FEATS]]); y = pd.concat([tr.loc[a, "paired"], xt.paired]); sw = np.r_[mw_tr[a], mw_x * wx]
                    if iw:      # importance weights: training-well candidates that look like held-out candidates (given their label) count more
                        dom = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=8, verbose=-1)
                        DF = ["prob", "qual", "msc", "rank", "max_other", "n_p50", "ch_mean", "cl_loo", "cl_frac50", "maxF_hi", "n_dup_hi", "trk_in_topK"]
                        Xd = pd.concat([tr.loc[a, DF].assign(y_=tr.loc[a, "paired"].values), xt[DF].assign(y_=xt.paired.values)])
                        dom.fit(Xd, np.r_[np.ones(len(a)), np.zeros(len(xt))])
                        pd_ = np.clip(dom.predict_proba(xt[DF].assign(y_=xt.paired.values))[:, 1], 1e-3, 1 - 1e-3)
                        r_ = pd_ / (1 - pd_) * (len(xt) / len(a)); r_ = np.clip(r_ / r_.mean(), 0.1, 10.0)
                        sw = np.r_[mw_tr[a], mw_x * wx * r_]
                mdl = lgb.LGBMClassifier(**{**LGB, **kw}).fit(X, y, sample_weight=sw)
                oof[b] = mdl.predict_proba(tr.loc[b, FEATS])[:, 1]
                mk = d.id.isin(set(tr.loc[b, "id"])); d.loc[mk, col] = mdl.predict_proba(d.loc[mk, FEATS])[:, 1]
            best = None
            for tau in (0.3, 0.35, 0.4, 0.45):
                mean, pw = score_with(pred, d, col, tau, sol, pool=pool)
                sr = pd.Series(pw).dropna(); by = sr.groupby(mode.loc[sr.index]).mean()
                rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
                if best is None or rew > best[0]: best = (rew, tau, mean, by, sr)
            rew, tau, mean, by, sr = best; res[name] = sr
            summary = locals().get("summary", {}); summary[name] = dict(tau=float(tau), mean=float(mean), reweighted=float(rew), by_mode={k: float(by[k]) for k in by.index})
            json.dump(summary, open(f"{pred}/sx_cv.json", "w"))
            print(f"[{name}] AUC {roc_auc_score(tr.paired, oof):.4f} | best tau {tau} | mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index), flush=True)
            d[f"s_{name}"] = d[col]
        base = res[variants[0][0]]
        for name in list(res)[1:]:
            df = res[name] - base
            bym = df.groupby(mode.loc[df.index]).mean()
            rw = sum(data.TEST_MODE_P[k] * bym[k] for k in bym.index) / sum(data.TEST_MODE_P[k] for k in bym.index)
            print(f"  {name} vs {variants[0][0]}: plain {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f} | reweighted {rw:+.4f} | wells better {int((df > 0.002).sum())}, worse {int((df < -0.002).sum())} | by mode " + " ".join(f"{k}:{bym[k]:+.4f}" for k in bym.index))
        pool.close(); pool.join()
        d.drop(columns=["sx"]).to_parquet(f"{pred}/cands_sx.parquet")
    elif cmd == "ends":
        # does cutting kept candidates at predicted annotation ends help? stage2.py ends <pred_dir> <table.parquet> <col> <tau> [json taus]
        tab, col, tau = sys.argv[3], sys.argv[4], float(sys.argv[5])
        tes = json.loads(sys.argv[6]) if len(sys.argv) > 6 else [0.3, 0.5, 0.7]
        d = pd.read_parquet(f"{pred}/{tab}")
        wells = data.wells_table(); mode = wells.set_index("id")["mode"]
        parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
        sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
        pool = get_context("fork").Pool(8); base = None; best = (None, -1.0)
        for te in [None] + tes:
            mean, pw = score_with(pred, d, col, tau, sol, pool=pool, tau_end=te)
            sr = pd.Series(pw).dropna(); by = sr.groupby(mode.loc[sr.index]).mean()
            rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
            if base is None: base = sr; base_rew = rew
            df = sr - base
            if te is None or rew > max(best[1], base_rew + 0.0005): best = (te, rew)        # a cut must pay at least 0.05 pt
            print(f"[tau_end={te}] mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index)
                  + (f" | vs no cut {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f} (wells better {int((df > 0.002).sum())}, worse {int((df < -0.002).sum())})" if te is not None else ""), flush=True)
        pool.close(); pool.join()
        json.dump(dict(best_tau_end=best[0], reweighted=best[1]), open(f"{pred}/ends_cv.json", "w"))
    elif cmd == "cv2":
        # second pass on top of the out-of-fold first-pass scores (cands_s2.parquet): stage2.py cv2 <pred_dir> [n_folds]
        import lightgbm as lgb
        from sklearn.model_selection import GroupKFold
        from sklearn.metrics import roc_auc_score
        nf = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        d = level2_features(pd.read_parquet(f"{pred}/cands_s2.parquet"))
        F2 = FEATS + L2_FEATS
        wells = data.wells_table()
        tr = d[d.counted & d.paired.notna()].reset_index(drop=True)
        d["s3"] = np.nan; oof = np.zeros(len(tr)); imp = np.zeros(len(F2))
        for f, (a, b) in enumerate(GroupKFold(n_splits=nf).split(tr, tr.paired, tr.id)):
            mdl = lgb.LGBMClassifier(**LGB).fit(tr.loc[a, F2], tr.loc[a, "paired"])
            oof[b] = mdl.predict_proba(tr.loc[b, F2])[:, 1]; imp += mdl.booster_.feature_importance("gain")
            mk = d.id.isin(set(tr.loc[b, "id"])); d.loc[mk, "s3"] = mdl.predict_proba(d.loc[mk, F2])[:, 1]
        print(f"AUC first pass {roc_auc_score(tr.paired, tr.s2):.4f} -> second pass {roc_auc_score(tr.paired, oof):.4f}")
        print("top features by gain:", ", ".join(f"{F2[i]}:{imp[i] / imp.sum():.3f}" for i in np.argsort(-imp)[:14]))
        parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
        sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
        mode = wells.set_index("id")["mode"]; res = {}
        pool = get_context("fork").Pool(8)
        for col, taus in (("s2", (0.3, 0.35, 0.4)), ("s3", (0.3, 0.35, 0.4, 0.45, 0.5))):
            for tau in taus:
                mean, pw = score_with(pred, d, col, tau, sol, pool=pool)
                sr = pd.Series(pw).dropna(); by = sr.groupby(mode.loc[sr.index]).mean()
                rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
                res[(col, tau)] = sr
                print(f"[{col} tau={tau}] mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index), flush=True)
        b2 = max((k for k in res if k[0] == "s2"), key=lambda k: res[k].mean()); b3 = max((k for k in res if k[0] == "s3"), key=lambda k: res[k].mean())
        diff = res[b3] - res[b2]
        print(f"paired per-well gain of the second pass ({b3} vs {b2}): {diff.mean():+.4f} +- {diff.std() / np.sqrt(len(diff)):.4f} (wells improved {int((diff > 0.002).sum())}, worse {int((diff < -0.002).sum())})")
        pool.close(); pool.join()
        d.to_parquet(f"{pred}/cands_s3.parquet")
    elif cmd == "fit":
        # stage2.py fit <val_pred_dir> <model_out.txt>: train on every labelled candidate of the validation dump
        # stage2.py fit <val_pred_dir> <model_out.txt> [extra_pred_dir | -] [json lightgbm params]
        import lightgbm as lgb
        out = sys.argv[3]
        extra = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
        kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
        d = load_table(pred) if os.path.exists(f"{pred}/cands.parquet") else build_table(pred)
        tr = d[d.counted & d.paired.notna()]
        if extra:
            x = load_table(extra) if os.path.exists(f"{extra}/cands.parquet") else build_table(extra)
            tr = pd.concat([tr, x[x.counted & x.paired.notna()]], ignore_index=True)
        XT, BADW = extra_rows()
        FEATS = FEATS + (["dom"] if XT is not None and os.environ.get("S2_FLAG") == "1" else []); tr = tr.assign(dom=0.0)
        if BADW: tr = tr[~tr.id.isin(BADW)]
        nq = len(tr)
        if XT is not None: tr = pd.concat([tr, XT], ignore_index=True)
        kw = dict(kw); wt = kw.pop("wt", None); wpow = kw.pop("wpow", 1.0)
        if os.environ.get("S2_SUB"):                         # learning curve: a share of the wells (hash of the id)
            fr = float(os.environ["S2_SUB"]); hh = data.fold_of(tr.id.values, 1000, salt="s2sub")
            tr = tr[hh < fr * 1000].reset_index(drop=True)
        mdl = lgb.LGBMClassifier(**{**LGB, **kw}).fit(tr[FEATS], tr.paired, sample_weight=(metric_weights(tr) ** wpow if wt == "metric" else (np.r_[np.ones(nq), np.full(len(tr) - nq, float(os.environ.get("S2_XW", 1.0)))] if XT is not None else None)))
        mdl.booster_.save_model(out)
        json.dump(dict(feats=FEATS, n=len(tr), wells=int(tr.id.nunique()), src=pred, extra=extra, params=kw, wt=wt, wpow=wpow), open(out + ".json", "w"))
        print(f"fitted on {len(tr)} candidates of {tr.id.nunique()} wells -> {out}")
    elif cmd == "apply":
        # stage2.py apply <pred_dir> <model.txt>: features for a dump without labels (test) + stage-2 scores
        import lightgbm as lgb
        bst = lgb.Booster(model_file=sys.argv[3])
        d = load_table(pred) if os.path.exists(f"{pred}/cands.parquet") else build_table(pred)
        mf = json.load(open(sys.argv[3] + ".json")).get("feats", FEATS) if os.path.exists(sys.argv[3] + ".json") else FEATS
        if "dom" in mf: d["dom"] = 0.0
        d["s2"] = bst.predict(d[mf])
        d.to_parquet(f"{pred}/{sys.argv[4] if len(sys.argv) > 4 else 'cands_s2.parquet'}")       # optional output name
        print(f"scored {len(d)} candidates of {d.id.nunique()} wells; mean s2 {d.s2.mean():.3f}, share >= 0.4: {(d.s2 >= 0.4).mean():.3f}")
    print(f"done {time.time() - t0:.0f}s")
