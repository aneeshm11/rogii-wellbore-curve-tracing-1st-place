"""Test well, one window: scan with the candidates of the fused pipeline drawn by score (green >= 0.6 kept for sure,
orange 0.35-0.6 kept but unsure, red 0.2-0.35 dropped but unsure, grey < 0.2).  python viz_test.py <well> <ya> [scale]"""
import sys; sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools')
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from lib import infer, store
import stage2
wid, ya = sys.argv[1], int(sys.argv[2]); sc = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
Z = '/workspace/scratch/fs/s16_fuse3/mtest/d'
t = pd.read_parquet(Z + '/fused.parquet', columns=['id', 'ya', 'k', 'f']); t = t[(t.id == wid) & (t.ya == ya)]
w = {w_['ya']: w_ for w_ in infer.load_dump(f'{Z}/{wid}.npz')}[ya]
st = store.open_store(wid); img = st.crop(ya, min(st.H, ya + 1600), 0, st.W); st.close()
o = Image.fromarray((255 - (255 - img.astype(np.float32)) * 0.55).astype(np.uint8)); b = Image.fromarray(img.copy())
dr = ImageDraw.Draw(o); lines = []
for r in t.sort_values('f').itertuples():
    parts = stage2.decode(w, int(r.k))
    col = (0, 160, 0) if r.f >= 0.6 else (255, 140, 0) if r.f >= 0.35 else (230, 0, 0) if r.f >= 0.2 else (150, 150, 150)
    for p in parts:
        pts = [(float(x), float(y - ya)) for x, y in p]
        if len(pts) >= 2: dr.line(pts, fill=col, width=2 if r.f >= 0.2 else 1)
    if r.f >= 0.2 and parts:
        p0 = parts[0][0]; dr.text((float(p0[0]) + 3, float(p0[1] - ya) + 3), f'{r.f:.2f}', fill=col)
    lines.append(round(float(r.f), 2))
out = Image.new('RGB', (b.width * 2 + 10, b.height), (255, 255, 255)); out.paste(b, (0, 0)); out.paste(o, (b.width + 10, 0))
if sc != 1.0: out = out.resize((int(out.width * sc), int(out.height * sc)), Image.LANCZOS)
p = f'/workspace/scratch/viz/test_{wid}_{ya}.png'; out.save(p); print(p, out.size, '| candidate scores:', sorted(lines, reverse=True))
