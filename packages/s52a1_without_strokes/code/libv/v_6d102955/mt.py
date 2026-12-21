import os, sys, json, math, importlib.util
import numpy as np
from . import guard

_METRIC = None


def M():
    global _METRIC
    if _METRIC is None:
        spec = importlib.util.spec_from_file_location("rogii_metric", os.path.join(os.environ["RG_DATA"], "metric.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["rogii_metric"] = m
        spec.loader.exec_module(m)
        _METRIC = m
    return _METRIC


def to_arrays(curves):
    out = []
    for c in curves:
        parts = [np.asarray(a, float) for a in c if len(a) >= 2]
        if parts:
            out.append(parts)
    return out


def curves_to_json(curves, ndigits=None):
    if ndigits is None:
        ndigits = int(os.environ.get("SUB_NDIGITS", 0))
    rows = []
    for c in curves:
        cur = []
        for a in c:
            if len(a) < 2:
                continue
            if cur:
                cur.append(None)
            a = np.asarray(a)
            cur.extend(np.rint(a).astype(np.int64).tolist() if ndigits == 0 else np.round(a, ndigits).tolist())
        if cur:
            rows.append(cur)
    return json.dumps(rows, separators=(",", ":"))


def windows(zone, chunk=1600):
    zone = np.asarray(zone, float)
    for ya in np.arange(math.floor(zone[:, 1].min() / chunk) * chunk, zone[:, 3].max(), chunk):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + chunk)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc):
            yield float(ya), zc


def f_matrix(G, P):
    m = M()
    from scipy.spatial import cKDTree
    n_g, n_p = len(G), len(P)
    gl = np.array([len(c.pts) for c in G]); pl = np.array([len(c.pts) for c in P])
    tg = cKDTree(np.concatenate([c.pts for c in G])); tp = cKDTree(np.concatenate([c.pts for c in P]))
    reach = m.TAU + 1e-9
    g_of = np.repeat(np.arange(n_g), gl); p_of = np.repeat(np.arange(n_p), pl)
    mm = tp.sparse_distance_matrix(tg, reach, output_type="ndarray")
    i, j = mm["i"], mm["j"]
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
    u = np.unique(j * n_p + p_of[i])
    rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    tot = prec + rec
    F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0)
    return F, prec, rec


def well_detail(gt_curves, pred_curves, zone, chunk=1600):
    m = M()
    from scipy.optimize import linear_sum_assignment
    zone = np.asarray(zone, float)
    G_all, P_all = m._Parts(to_arrays(gt_curves)), m._Parts(to_arrays(pred_curves))
    out = []
    for ya, zc in windows(zone, chunk):
        G = G_all.window(zc)
        if not G:
            continue
        P = P_all.window(zc)
        d = dict(ya=ya, n_g=len(G), n_p=len(P), glen=float(sum(len(c.pts) for c in G)))
        if not P:
            d.update(score=0.0, pairs=0, missed=len(G), spurious=0, sumF=0.0, F=np.zeros((0, len(G))), r=[], c=[])
        else:
            F, prec, rec = f_matrix(G, P)
            Ft = F.copy(); Ft[Ft < m.PAIR_F_MIN] = 0.0
            r, c = linear_sum_assignment(-Ft)
            ok = Ft[r, c] >= m.PAIR_F_MIN
            pairs = int(ok.sum()); missed = len(G) - pairs; spur = len(P) - pairs
            sumF = float(Ft[r, c][ok].sum())
            d.update(score=sumF / (pairs + 0.5 * missed + 0.5 * spur), pairs=pairs, missed=missed, spurious=spur, sumF=sumF,
                     F=F, prec=prec, rec=rec, r=r[ok].tolist(), c=c[ok].tolist())
        out.append(d)
    return out


def well_score(gt_curves, pred_curves, zone, chunk=1600):
    return M().score_well(to_arrays(gt_curves), to_arrays(pred_curves), np.asarray(zone, float), False, chunk)


def score_frames(sol, sub, n_jobs=8, chunk=1600):
    n_jobs = max(1, min(int(n_jobs), guard.MAX_CORES))
    pw = M().score_per_well(sol, sub, "id", chunk=chunk, n_jobs=n_jobs)
    vals = [v for v in pw.values() if v is not None]
    return float(np.mean(vals)), pw
