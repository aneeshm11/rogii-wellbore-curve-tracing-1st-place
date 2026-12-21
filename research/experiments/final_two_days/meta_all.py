"""file-level and layout-level properties of every scan: TIFF tags, size, first / last row with ink, top margin, vertical grid period"""
import sys, os, glob; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from PIL import Image
from lib import store
Image.MAX_IMAGE_PIXELS = None
def one(p):
    w = os.path.basename(p)[:-4]; o = dict(id=w, dir=os.path.basename(os.path.dirname(p)), fsize=os.path.getsize(p), mtime=os.path.getmtime(p))
    try:
        a = Image.open(p); t = a.tag_v2; o.update(W=a.size[0], H=a.size[1], tmode=a.mode, rps=t.get(278), comp=t.get(259), pred=t.get(317), pc=t.get(284), xres=str(t.get(282)), runit=t.get(296), sw=str(t.get(305)), ntag=len(t), extra=str(t.get(338)), tags=",".join(str(k) for k in sorted(t.keys())), order=a.tag_v2.prefix.decode("latin1") if hasattr(a.tag_v2, "prefix") else "", ff=a.tag_v2.get(266)); a.close()
        st = store.open_store(w); H, W = st.shape[:2]; im = st.rows(0, min(H, 4000)); g = im.min(2); k = (g < 170).mean(1); r = np.flatnonzero(k > .002); o["top"] = int(r[0]) if len(r) else 4000; r = np.flatnonzero(k > .02); o["top2"] = int(r[0]) if len(r) else 4000; im = st.rows(max(0, H - 3000), H); k = (im.min(2) < 170).mean(1); r = np.flatnonzero(k > .002); o["bot"] = int(len(k) - 1 - r[-1]) if len(r) else 3000; r = np.flatnonzero(k > .02); o["bot2"] = int(len(k) - 1 - r[-1]) if len(r) else 3000
        y0 = H // 2 // 8 * 8; im = st.rows(max(0, y0 - 8192), min(H, y0 + 8192)); st.close(); p_ = (im.min(2) < 170).mean(1).astype(np.float32); q = p_ - np.convolve(p_, np.ones(41) / 41, "same"); q = np.clip(q, 0, None); q -= q.mean(); n = 1 << 17; f = np.abs(np.fft.rfft(q, n)) ** 2; lo, hi = n // 420, n // 12; i = lo + int(np.argmax(f[lo:hi])); c = (np.arange(i - 2, i + 3) * f[i - 2:i + 3]).sum() / f[i - 2:i + 3].sum(); o["T"] = float(n / c); o["Tpw"] = float(f[i] / f[lo:hi].sum())
    except Exception as e: o["err"] = repr(e)[:100]
    return o
if __name__ == "__main__":
    D = "/workspace/rogii/data"; F = sorted(glob.glob(f"{D}/train_images_*/*.tif") + glob.glob(f"{D}/test_images_*/*.tif"))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, F, chunksize=8)
    d = pd.DataFrame(r); d.to_parquet("/workspace/scratch/fx/meta_all.parquet"); print(len(d), "scans | errors", int(d["err"].notna().sum()) if "err" in d else 0); print(d.tags.value_counts().head(8).to_string()); print(d.groupby(d.dir.str[:5]).rps.describe().to_string())
