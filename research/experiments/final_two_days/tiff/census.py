"""12-19: census of the raw TIFF structure of every scan (train + test): pages / IFDs, shapes, and all header tags."""
import os, sys, glob, json, numpy as np, pandas as pd, tifffile
from multiprocessing import get_context
DATA = "/workspace/rogii/data"


def one(path):
    wid = os.path.basename(path)[:-4]; part = os.path.basename(os.path.dirname(path))
    out = dict(id=wid, part=part, fsize=os.path.getsize(path))
    try:
        with tifffile.TiffFile(path) as tf:
            out["n_pages"] = len(tf.pages); out["n_series"] = len(tf.series); out["byteorder"] = tf.byteorder; out["bigtiff"] = int(tf.is_bigtiff)
            shapes = []
            for i, p in enumerate(tf.pages):
                if i >= 6:
                    break
                shapes.append((int(p.imagelength), int(p.imagewidth)))
            out["page_shapes"] = json.dumps(shapes)
            p = tf.pages[0]
            out.update(H=int(p.imagelength), W=int(p.imagewidth), photometric=p.photometric.name, compression=p.compression.name, bits=str(p.bitspersample),
                       spp=int(p.samplesperpixel), planar=p.planarconfig.name if p.planarconfig else "", tiled=int(p.is_tiled), rps=int(p.rowsperstrip or 0), n_strips=len(p.dataoffsets))
            tags = {}
            for t in p.tags.values():
                v = t.value
                if isinstance(v, (bytes, bytearray)):
                    v = f"<{len(v)} bytes>"
                elif isinstance(v, (tuple, list, np.ndarray)) and len(v) > 8:
                    v = f"<{len(v)} values>"
                tags[f"{t.code}:{t.name}"] = str(v)[:120]
            out["tags"] = json.dumps(tags)
            def tv(code):
                t = p.tags.get(code); return None if t is None else t.value
            xr, yr = tv(282), tv(283)
            def ratio(v):
                try:
                    return float(v[0]) / float(v[1]) if isinstance(v, (tuple, list)) else float(v)
                except Exception:
                    return np.nan
            out.update(orientation=tv(274), xres=ratio(xr) if xr is not None else np.nan, yres=ratio(yr) if yr is not None else np.nan, resunit=str(tv(296)),
                       xpos=str(tv(286)), ypos=str(tv(287)), software=str(tv(305))[:60], datetime=str(tv(306))[:30], descr=str(tv(270))[:80], docname=str(tv(269))[:60],
                       pagenum=str(tv(297)), subfile=str(tv(254)), extras=str(tv(338)), fillorder=str(tv(266)))
    except Exception as e:
        out["err"] = repr(e)[:200]
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(f"{DATA}/train_images_*/*.tif") + glob.glob(f"{DATA}/test_images_*/*.tif"))
    print(len(files), "files", flush=True)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, files, chunksize=16)
    T = pd.DataFrame(res)
    T.to_parquet("/workspace/scratch/fx/tiff/census.parquet")
    print("errors:", int(T.err.notna().sum()) if "err" in T else 0)
    T["test"] = T.part.str.startswith("test")
    for c in ("n_pages", "n_series", "orientation", "photometric", "compression", "bits", "spp", "planar", "tiled", "resunit", "subfile", "extras", "fillorder", "pagenum", "bigtiff", "byteorder"):
        print(f"\n{c}:"); print(T.groupby("test")[c].value_counts(dropna=False).unstack(0).fillna(0).astype(int).head(14).to_string())
    T["res_ratio"] = T.yres / T.xres
    print("\nresolution tags: present", int(T.xres.notna().sum()), "| xres != yres:", int(((T.xres - T.yres).abs() > 1e-6).sum()))
    print(T[T.xres.notna()].groupby("test").apply(lambda g: g[["xres", "yres"]].round(2).value_counts().head(12)).to_string()[:1800])
    allt = {}
    for s in T.tags.dropna():
        for k in json.loads(s):
            allt[k] = allt.get(k, 0) + 1
    print("\nall tag codes present (count of files):"); print(sorted(allt.items(), key=lambda x: -x[1]))
