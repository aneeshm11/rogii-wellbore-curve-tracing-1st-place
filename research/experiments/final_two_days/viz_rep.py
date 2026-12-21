"""repeated-track scans under a spec: scan | our curves as submitted (green matched, red counted and unmatched, grey ignored) | annotation:  viz_rep.py <out> <cols> <rows> '<spec>' <wid> ..."""
import sys, json, math; O, NC, RW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); SP = json.loads(sys.argv[4]); ID = sys.argv[5:]; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import numpy as np, cv2
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import fastscore as FS
from lib import store
V, M = FS.V, FS.M; FS.prep(); V.SPEC = SP
def tile(wid):
    _, cur, _ = V.build(wid); cur = [c for c in cur if c]; c_, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c_, ValueError, "gt")); zone = np.asarray(M._parse_zone(z), float); P_all = [M._Sampled(*M._sample_curve([np.asarray(p, float) for p in c if len(p) >= 2])) for c in cur]; R = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        P = [(i, M._prepare_sampled([p], zc)) for i, p in enumerate(P_all) if p.ys[-1] >= ya and p.ys[0] < ya + 1600]; P = [(i, p) for i, p in P if p is not None]; F = np.array([[M._pair_f(p, g) for g in G] for _, p in P]) if P else np.zeros((0, len(G))); r, q = lsa(-F) if len(P) else (np.zeros(0, int), np.zeros(0, int)); ok = F[r, q] >= .5 if len(P) else np.zeros(0, bool); n = ok.sum(); Dn = n + .5 * (len(G) - n) + .5 * (len(P) - n); R.append((F[r, q][ok].sum() / Dn if Dn else 0., int(ya), G, {P[a][0] for a in r[ok]}, {P[a][0] for a in range(len(P))}, set(q[ok].tolist()), zc))
    s = np.array([x[0] for x in R]); S, ya, G, mp, cn, mg, zc = R[np.argsort(s)[len(s) // 3]]; y = np.concatenate([g.pts[:, 1] for g in G]); y0 = int(np.clip(np.median(y) - RW // 2, ya, max(ya, ya + 1600 - RW))); st = store.open_store(wid); H, W = st.shape[:2]; im = st.rows(y0, min(H, y0 + RW)); st.close(); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]; im = im.copy(); pale = cv2.addWeighted(im, .35, np.full_like(im, 255), .65, 0)
    for x0, _, x1, _ in zc: pale[:, max(0, int(x0)):int(x1)] = (pale[:, max(0, int(x0)):int(x1)] * .85 + np.array([200, 255, 200]) * .15).astype(np.uint8)
    a, b = pale.copy(), pale.copy(); lw = max(2, W // 500)
    for i, c in enumerate(cur):
        col = (0, 150, 0) if i in mp else ((0, 0, 230) if i in cn else (165, 165, 165))
        for p in c:
            p = np.asarray(p, float)
            if len(p) >= 2 and p[:, 1].max() >= y0 and p[:, 1].min() < y0 + RW: cv2.polylines(a, [np.rint(p - [0, y0]).astype(np.int32).reshape(-1, 1, 2)], False, col, lw, cv2.LINE_AA)
    for j, g in enumerate(G):
        for u in g.pts[(g.pts[:, 1] >= y0) & (g.pts[:, 1] < y0 + RW)]: cv2.circle(b, (int(u[0]), int(u[1] - y0)), max(1, lw // 2), (220, 90, 20) if j in mg else (0, 130, 255), -1)
    t = np.concatenate([im, np.zeros((im.shape[0], 6, 3), np.uint8), a, np.zeros((im.shape[0], 6, 3), np.uint8), b], 1); w_ = int(1900 / NC); t = cv2.resize(t, (w_, max(1, int(t.shape[0] * w_ / t.shape[1]))), interpolation=cv2.INTER_AREA); lab = f"{wid} S {s.mean():.2f} (here {S:.2f}) y{y0} annotated {len(G)} counted {len(cn)}"; cv2.putText(t, lab, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(t, lab, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 180), 1, cv2.LINE_AA); return t
if __name__ == "__main__":
    with get_context("fork").Pool(min(6, len(ID))) as pool: T = pool.map(tile, ID, chunksize=1)
    rows = []
    for i in range(0, len(T), NC):
        t = T[i:i + NC]; h = max(x.shape[0] for x in t); t = [cv2.copyMakeBorder(x, 0, h - x.shape[0] + 5, 0, 5, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for x in t]
        while len(t) < NC: t.append(np.full_like(t[0], 60))
        rows.append(np.concatenate(t, 1))
    im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
