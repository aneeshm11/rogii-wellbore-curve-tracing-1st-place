"""L1 helpers: the production decode of submission 15 (stage2.well_curves with DEC defaults) re-implemented with candidate
identity, so that post-processing variants can be applied per (window, candidate) and scored with the official metric.
Nothing under /workspace/rogii/work is modified; production modules are only imported."""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import infer, geom, mt, data
import stage2

OUT = "/workspace/scratch/diag/L1_metric"
PRED = "/workspace/scratch/diag/shared/best_val"
TAU = 0.35
DEC = dict(stage2.DEC)
assert DEC == dict(wide=3.0, max_gap=2, max_jump=64.0, simplify=0.75, sx=-0.5, sy=0.4), DEC


def wc_ident(w, tau=TAU, stride=2, wide=3.0, max_gap=2, min_len=50.0, min_rows=6, simplify=0.75, max_jump=64.0, sx=-0.5, sy=0.4,
             keep_rows=None, sweep_pad=0.0, band_rows=None):
    """infer.window_curves on the production path (use_mult False, group None, ...) but returning the candidate index.
    keep_rows: optional dict k -> boolean mask over rows (rows set False are treated as absent).
    sweep_pad: rows that are already sweeps (2 (hi - lo) > wide) are widened by this many px on both sides (0 = production)."""
    out = []
    sc = w["prob"]
    for k in np.flatnonzero(sc >= tau):
        lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32)
        ok = lo >= 0
        if keep_rows is not None and k in keep_rows:
            ok = ok & keep_rows[k]
        if ok.sum() < min_rows:
            continue
        pl = np.where(ok, stride * lo + (stride - 1) / 2 + 0.5, geom.INF).astype(np.float32)
        ph = np.where(ok, stride * hi + (stride - 1) / 2 + 0.5, -geom.INF).astype(np.float32)
        if sweep_pad:
            isw0 = ok & ((ph - pl) > wide)
            pl = np.where(isw0, pl - sweep_pad, pl).astype(np.float32); ph = np.where(isw0, ph + sweep_pad, ph).astype(np.float32)
        pp = geom.rows_to_polyline(pl, ph, y0=w["ya"] + (stride - 1) / 2, wide=wide, max_gap=max_gap, ystep=float(stride),
                                   max_jump=max_jump, frac=0.5, margin=1.0, band_rows=band_rows, group=None, theta=0.5, mode="group",
                                   ex_min=4.0, cw=2, blob_trim=0, blob_min=4)
        pp = [geom.simplify(p, simplify) for p in pp]
        pp = [p for p in pp if len(p) >= 2]
        if sx or sy:
            pp = [p + np.array([sx, sy], p.dtype) for p in pp]
        if not pp or infer.piece_len(pp) < min_len:
            continue
        pp = geom.split_long(pp)
        out.append(dict(k=int(k), s=float(sc[k]), parts=pp))
    return out


def load_scores(path=f"{PRED}/fused.parquet", col="f"):
    t = pd.read_parquet(path, columns=["id", "ya", "k", col])
    return {wid: {(int(a), int(b)): float(c) for a, b, c in zip(g.ya, g.k, g[col])} for wid, g in t.groupby("id")}


PRED_OF = {}          # 12-12: optional per-well dump directory (per-mode fusions); wells not listed use PRED


def windows_of(wid, km):
    """The dump windows of a well with the fused score in 'prob' (as stage2.well_curves does)."""
    ws = infer.load_dump(f"{PRED_OF.get(wid, PRED)}/{wid}.npz")
    out = []
    for w in ws:
        p = np.array([km.get((w["ya"], k), 0.0) for k in range(len(w["prob"]))], np.float32)
        w2 = dict(w); w2["mult_raw"] = w["mult"]; w2["prob"] = p
        out.append(w2)
    return out


def pack_ident(per_window, max_curves=300):
    """infer.pack on lists of dicts (s, parts): the j-th best piece of every window goes to curve j. Returns the curves
    and, per window, the curve index of every emitted candidate (same stable sort as infer.pack)."""
    n = min(max_curves, max((len(v) for v in per_window), default=0))
    curves = [[] for _ in range(n)]
    where = []
    for lst in per_window:
        order = sorted(range(len(lst)), key=lambda i: -lst[i]["s"])[:n]
        wmap = {}
        for j, i in enumerate(order):
            curves[j].extend(lst[i]["parts"])
            wmap[i] = j
        where.append(wmap)
    keep = [i for i, c in enumerate(curves) if c]
    remap = {old: new for new, old in enumerate(keep)}
    where = [{i: remap[j] for i, j in wm.items()} for wm in where]
    return [curves[i] for i in keep][:300], where


def to_json(curves):
    return mt.curves_to_json(curves, ndigits=1)


def official():
    return mt.M()


def sol_b12():
    return pd.read_parquet(os.environ.get("SOL_PATH", f"{OUT}/sol_b12.parquet"))


def score_sub(sub, sol=None, n_jobs=8):
    """Official per-well scores (metric.score_per_well, default window 1600) -> pd.Series."""
    if sol is None:
        sol = sol_b12()
    sol = sol[sol.id.isin(sub.id)].reset_index(drop=True)
    pw = official().score_per_well(sol, sub, "id", n_jobs=n_jobs)
    return pd.Series(pw, dtype=float).dropna()


def summarize(s, ref=None, label=""):
    """mean / reweighted; if ref is given: paired plain and reweighted differences with standard errors (rib_pair logic)."""
    w = data.wells_table().set_index("id"); mode = w["mode"].reindex(s.index); P = data.TEST_MODE_P
    by = s.groupby(mode).mean()
    rew = sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
    line = f"{label:40s} mean {s.mean():.4f} rew {rew:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in by.items())
    if ref is not None:
        ids = s.index.intersection(ref.index); a = ref[ids]; b = s[ids]; m = mode.reindex(ids)
        n_m = m.value_counts(); wt = np.array([P[x] / n_m[x] for x in m]); wt = wt / wt.sum()
        d = (b - a); dm = float((d * wt).sum()); se_w = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum()))
        line += (f" || plain {d.mean() * 100:+.3f} +- {d.std() / np.sqrt(len(d)) * 100:.3f} pt | rew {dm * 100:+.3f} +- {se_w * 100:.3f} pt"
                 f" | better {int((d > 0.002).sum())} worse {int((d < -0.002).sum())}")
    return line, rew


def gt_curves(cell):
    """Annotation cell -> list of curves (list of (n,2) arrays), as the metric parses it."""
    return official()._parse_curves(cell, ValueError, "gt")


def json_curves(cell):
    return official()._parse_curves(cell, ValueError, "pred")
