"""contact sheet of the worst wells of a labelled frame: scan | our kept curves (green matched, red spurious) | annotation (blue matched, orange missed); window with the median score among the losing ones
  viz_cen.py <out png> <cols> <rows per tile> <wid> ...        (frame by env SOL_PATH, G1_PRED, G1_TABLE, G1_COL)"""
import sys, math; O, NC, RW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); ID = sys.argv[4:]; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd, cv2
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import rowdiag as D
from lib import store
V, L, M = D.V, D.L, D.M; DEC = dict(D.DEC); DEC.update(max_jump=256.0, max_gap=8, tau=0.35); sol = L.sol_b12().set_index("id")
def tile(wid):
    G_all = M._Parts(M._parse_curves(sol.curves[wid], ValueError, "gt")); zone = np.asarray(M._parse_zone(sol.zone[wid]), float); ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}; st = store.open_store(wid); H, W = st.shape[:2]; R = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        c_ = L.wc_ident(ws[int(ya)], **DEC) if int(ya) in ws else []; P = [(c, M._prepare_sampled([M._Sampled(*M._sample_curve([np.asarray(a, float) for a in c["parts"] if len(a) >= 2]))], zc)) for c in c_]; P = [(c, p) for c, p in P if p is not None]; F = np.array([[M._pair_f(p, g) for g in G] for _, p in P]) if P else np.zeros((0, len(G))); r, q = lsa(-F) if len(P) else (np.zeros(0, int), np.zeros(0, int)); ok = F[r, q] >= .5 if len(P) else np.zeros(0, bool); n = ok.sum(); Dn = n + .5 * (len(G) - n) + .5 * (len(P) - n); R.append((F[r, q][ok].sum() / Dn if Dn else 0., int(ya), G, P, set(r[ok].tolist()), set(q[ok].tolist()), c_, zc))
    s = np.array([x[0] for x in R]); o = np.argsort(s); S, ya, G, P, mp, mg, c_, zc = R[o[len(o) // 2] if s.mean() < .6 else o[len(o) // 5]]; y = np.concatenate([g.pts[:, 1] for g in G]); y0 = int(np.clip(np.median(y) - RW // 2, ya, max(ya, ya + 1600 - RW))); im = st.rows(y0, min(H, y0 + RW)); st.close(); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]; im = im.copy(); pale = cv2.addWeighted(im, .35, np.full_like(im, 255), .65, 0); a, b = pale.copy(), pale.copy()
    for x0, _, x1, _ in zc: a[:, max(0, int(x0)):int(x1)] = (a[:, max(0, int(x0)):int(x1)] * .85 + np.array([200, 255, 200]) * .15).astype(np.uint8)
    inz = {id(c) for c, _ in P}; lw = max(2, W // 500)
    for c in c_:
        i = next((i for i, (d, _) in enumerate(P) if d is c), None); col = (170, 170, 170) if i is None else ((0, 150, 0) if i in mp else (0, 0, 230))
        for p in c["parts"]: p = np.asarray(p, float); cv2.polylines(a, [np.rint(p - [0, y0]).astype(np.int32).reshape(-1, 1, 2)], False, col, lw, cv2.LINE_AA)
    for j, g in enumerate(G):
        p = g.pts[(g.pts[:, 1] >= y0) & (g.pts[:, 1] < y0 + RW)]
        for u in p[::1]: cv2.circle(b, (int(u[0]), int(u[1] - y0)), max(1, lw // 2), (220, 90, 20) if j in mg else (0, 130, 255), -1)
    t = np.concatenate([im, np.zeros((im.shape[0], 6, 3), np.uint8), a, np.zeros((im.shape[0], 6, 3), np.uint8), b], 1); w_ = int(1900 / NC); t = cv2.resize(t, (w_, max(1, int(t.shape[0] * w_ / t.shape[1]))), interpolation=cv2.INTER_AREA); lab = f"{wid} S {s.mean():.2f} W{W} nw{len(R)} y{y0} annotated {len(G)} ours {len(P)}"; cv2.putText(t, lab, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(t, lab, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 180), 1, cv2.LINE_AA); return t
if __name__ == "__main__":
    with get_context("fork").Pool(min(6, len(ID))) as pool: T = pool.map(tile, ID, chunksize=1)
    rows = []
    for i in range(0, len(T), NC):
        t = T[i:i + NC]; h = max(x.shape[0] for x in t); t = [cv2.copyMakeBorder(x, 0, h - x.shape[0] + 5, 0, 5, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for x in t]
        while len(t) < NC: t.append(np.full_like(t[0], 60))
        rows.append(np.concatenate([cv2.resize(x, (t[0].shape[1], t[0].shape[0])) if x.shape != t[0].shape else x for x in t], 1))
    im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
