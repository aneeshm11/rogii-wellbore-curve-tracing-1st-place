"""CPU: three panels for one metric window of a held-out well: raw scan | annotation + zone | second-stage decisions.
  python tools/viz_pred.py <pred_dir> <table.parquet> <col> <tau> <well> <ya> [scale] [rows]
Right panel: green = kept and paired, red = kept and NOT paired (spurious), blue = dropped although it would pair,
grey dotted = dropped and unannotated (only if score >= 0.05)."""
import os, sys
import numpy as np, pandas as pd, cv2
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools"); sys.path.insert(0, "/workspace/rogii/work/eda")
from lib import infer, imio, store
import stage2, viz

pred, tab, col, tau, wid, ya = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], int(sys.argv[6])
scale = float(sys.argv[7]) if len(sys.argv) > 7 else 0.6
rows = int(sys.argv[8]) if len(sys.argv) > 8 else 1600
d = pd.read_parquet(tab); d = d[(d.id == wid) & (d.ya == ya)]
ws = {w["ya"]: w for w in infer.load_dump(f"{pred}/{wid}.npz")}
st = store.open_store(wid); img = st.crop(ya, min(st.H, ya + rows), 0, st.W); st.close()
curves, zone = imio.load_ann(wid)
a = viz.overlay(img, curves, zone, ya)
b = img.copy()
w = ws.get(ya)
txt = []
if w is not None:
    for r in d.sort_values(col).itertuples():
        s = float(getattr(r, col)); k = int(r.k)
        parts = stage2.decode(w, k)
        kept = s >= tau; paired = (r.paired == 1.0)
        if kept: colr = (0, 170, 0) if paired else (230, 0, 0)
        elif paired: colr = (0, 0, 230)
        else: colr = (150, 150, 150)
        if not kept and not paired and s < 0.05: continue
        for p in parts:
            q = p.copy(); q[:, 1] -= ya
            cv2.polylines(b, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, colr, 2 if kept or paired else 1, cv2.LINE_AA)
        if kept or paired:
            p0 = parts[0][len(parts[0]) // 2]
            cv2.putText(b, f"{s:.2f}/{r.prob:.2f}", (int(p0[0]) + 4, int(p0[1] - ya)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colr, 2)
sep = np.full((img.shape[0], 8, 3), 0, np.uint8)
o = np.concatenate([img, sep, a, sep, b], 1)
if scale != 1.0:
    o = cv2.resize(o, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
out = f"/workspace/scratch/viz/{wid}_{ya}.png"
cv2.imwrite(out, o[:, :, ::-1])
print(out, o.shape, "| candidates", len(d), "| kept", int((d[col] >= tau).sum()), "| annotated in window", d.ng_win.iloc[0] if len(d) else None)
