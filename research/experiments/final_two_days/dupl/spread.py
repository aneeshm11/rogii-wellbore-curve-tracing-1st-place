"""where the sector bundle spreads most:  spread.py <out> <n rows> <scale> <wid> ...   left raw, right raw + annotated curves (one colour each, numbered by x order)"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd, cv2, importlib.util
from lib import store
sp = importlib.util.spec_from_file_location("official_metric", "/workspace/rogii/data/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
O, N, SC = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); W_ = pd.read_parquet("/workspace/scratch/fx/dupl/wells.parquet"); ims = []
COL = [(0, 0, 230), (230, 120, 0), (0, 160, 0), (200, 0, 200), (0, 170, 230), (120, 60, 0), (90, 90, 90), (0, 90, 255), (180, 180, 0)]
for wid in sys.argv[4:]:
    p = W_.loc[wid, "part"]; d = pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}).set_index("id").loc[wid]; C = M._parse_curves(d.curves, ValueError, "gt"); z = np.asarray(M._parse_zone(d.zone), float)
    Y = np.arange(int(z[:, 1].min()), int(z[:, 3].max())); X = []
    for c in C:
        x = np.full(len(Y), np.nan)
        for piece in c:
            q = np.asarray(piece, float)
            if len(q) < 2: continue
            o = np.argsort(q[:, 1], kind="stable"); m = (Y >= q[:, 1].min()) & (Y <= q[:, 1].max()); x[m] = np.interp(Y[m], q[o, 1], q[o, 0])
        X.append(x)
    X = np.array(X); cz = [a for a in z if 740 <= a[0] <= 800 and 1080 <= a[2] <= 1130]; a0, a1 = (cz[0][0], cz[0][2]) if cz else (760, 1110); S = [i for i in range(len(X)) if a0 <= np.nanmedian(X[i]) <= a1]; XS = X[S]
    ok = np.isfinite(XS).all(0); s = np.sort(XS, 0); gap = np.where(ok, np.minimum(np.diff(s, axis=0), 12).sum(0), 0); k = N; cs = np.convolve(gap, np.ones(k), "valid"); y0 = int(Y[0] + cs.argmax()); xs = XS[:, y0 - Y[0]:y0 - Y[0] + N]; xl, xr = int(np.nanmin(xs)) - 12, int(np.nanmax(xs)) + 12; xr = min(xr, xl + 190)
    st = store.open_store(wid); im = st.rows(y0, y0 + N)[:, max(0, xl):xr, ::-1].copy(); st.close(); big = cv2.resize(im, None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST); ov = cv2.addWeighted(big, .45, np.full_like(big, 255), .55, 0)
    for j, i in enumerate(np.argsort([np.nanmean(x) for x in xs])):
        pts = np.stack([(xs[i] - xl + .5) * SC, (np.arange(N) + .5) * SC], 1); pts = pts[np.isfinite(pts).all(1)]; cv2.polylines(ov, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, COL[j % 9], 2, cv2.LINE_AA)
    for b, t in ((big, f"{wid} y {y0} x {xl}"), (ov, f"{len(S)} annotated")): cv2.putText(b, t, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
    ims.append(np.concatenate([big, np.zeros((big.shape[0], 4, 3), np.uint8), ov], 1))
h = max(i.shape[0] for i in ims); ims = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for i in ims]; im = np.concatenate(ims, 1); s = min(1, 2400 / im.shape[1]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im; cv2.imwrite(O, im); print(O, im.shape)
