"""edge selector: window-wise p against p pooled over the well for the same track edge (same side, cut within 12 px).  value = first-order points of leaving flagged strips out (out of fold)"""
import sys, os, numpy as np
X = "/workspace/scratch/fx"; src = open(f"{X}/strip_tab5.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C_ = [ns["COLS"].index(c) for c in ("range", "slen", "room")]
def load(tab, pd_):
    R = []
    for f in sorted(os.listdir(f"{X}/{tab}")):
        if not f.endswith(".npz"): continue
        d = np.load(f"{X}/{tab}/{f}"); Z, m = d["X"], d["m"]; k = (Z[:, C_[0]] >= 104) & (Z[:, C_[1]] >= 40) & (Z[:, C_[2]] >= 30); Z, m = Z[k], m[k]; q = np.load(f"{X}/{pd_}/{f[:-4]}.npy"); assert len(q) == len(m), (f, len(q), len(m)); R.append((f[:-4], m, q[:, 4], Z[:, C_[1]]))
    return R
def pool(m, p, s):
    out = np.zeros((len(m), 4))
    for side in (0, 1):
        a = np.flatnonzero(m[:, 2] == side)
        if len(a) == 0: continue
        o = a[np.argsort(m[a, 3])]; x = m[o, 3]; g = np.concatenate([[0], np.cumsum(np.diff(x) > 8)])
        for j in np.unique(g):
            r = o[g == j]; w = s[r]; nwin = len(np.unique(m[r, 0])); out[r, 0] = (p[r] * w).sum() / w.sum(); out[r, 1] = np.median(p[r]); out[r, 2] = nwin; out[r, 3] = np.quantile(p[r], .8)
    return out
for tab, pd_, n, nm in (("strip_tab_x09", "strip_x09cv", 1499, "1,499 new wells"), ("strip_tab5v", "strip_x1", 415, "b12")):
    R = load(tab, pd_); v, P, Q, W = [], [], [], []
    for i, (w, m, p, s) in enumerate(R): net = np.where(np.isfinite(m[:, 4]), m[:, 4], 0.); v.append(net); P.append(p); Q.append(pool(m, p, s)); W.append(np.full(len(p), i))
    v, P, Q, W = map(np.concatenate, (v, P, Q, W)); v = v * 415 / n; neg = np.where(v < 0, v * .4, v); print(nm, "| strips", len(v), "perfect", round(v[v > 0].sum(), 3))
    def show(t, q):
        r = []
        for c in (.1, .15, .2, .25, .3, .4): m = q >= c; w = np.bincount(W[m], neg[m], minlength=len(R)); r.append(f"{c}: {neg[m].sum():+.3f} (+-{np.sqrt(((w - w.mean()) ** 2).sum()):.3f})")
        print(f"  {t:34s} " + " | ".join(r))
    show("window alone", P)
    for a in (.3, .5, .7, 1.): show(f"{a:.1f} x pooled mean + rest own", a * Q[:, 0] + (1 - a) * P)
    show("pooled median", Q[:, 1]); show("max(own, pooled mean)", np.maximum(P, Q[:, 0])); show("min(own, pooled mean) x 1.5", 1.5 * np.minimum(P, Q[:, 0])); show("geometric mean", np.sqrt(P * Q[:, 0]))
