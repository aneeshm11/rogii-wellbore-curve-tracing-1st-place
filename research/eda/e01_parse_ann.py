"""EDA 01: parse train_curves_bXX.csv -> compact per-well npz + per-well / per-curve statistics tables.

Outputs (under work/ann):
  npz/<id>.npz      pts int32 (N,2) [x,y] all parts concatenated; part_len int32; part_curve int32; zone float32 (Z,4)
  wells.parquet     one row per well (image header info, zone info, counts)
  curves.parquet    one row per annotated curve (geometry statistics)
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context

DATA = "/workspace/rogii/data"
OUT = "/workspace/rogii/work/ann"
os.makedirs(f"{OUT}/npz", exist_ok=True)


def tiff_info(path):
    import tifffile
    try:
        with tifffile.TiffFile(path) as t:
            p = t.pages[0]
            shp = p.shape
            return dict(H=int(shp[0]), W=int(shp[1]), C=int(shp[2]) if len(shp) > 2 else 1, dtype=str(p.dtype),
                        compr=p.compression.name, photo=p.photometric.name, rps=int(p.rowsperstrip or 0),
                        fsize=os.path.getsize(path), npages=len(t.pages))
    except Exception as e:
        return dict(H=-1, W=-1, C=-1, dtype="ERR", compr=repr(e)[:60], photo="", rps=0, fsize=os.path.getsize(path), npages=0)


def do_batch(b):
    tag = f"b{b:02d}"
    t0 = time.time()
    df = pd.read_csv(f"{DATA}/train_curves_{tag}.csv", dtype={"id": str})
    wells, curves = [], []
    for wid, cj, zj in zip(df["id"], df["curves"], df["zone"]):
        cs = json.loads(cj)
        zone = np.asarray(json.loads(zj), np.float64).reshape(-1, 4)
        info = tiff_info(f"{DATA}/train_images_{tag}/{wid}.tif")
        pts_all, part_len, part_curve = [], [], []
        for k, c in enumerate(cs):
            parts, cur = [], []
            for p in c:
                if p is None:
                    if cur: parts.append(cur)
                    cur = []
                else:
                    cur.append(p)
            if cur: parts.append(cur)
            n_null = sum(p is None for p in c)
            arrs = [np.asarray(p, np.float64).reshape(-1, 2) for p in parts]
            P = np.concatenate(arrs) if arrs else np.zeros((0, 2))
            is_int = bool(np.all(P == np.rint(P))) if len(P) else True
            for a in arrs:
                pts_all.append(a); part_len.append(len(a)); part_curve.append(k)
            if len(P) == 0:
                curves.append(dict(id=wid, part=tag, k=k, n_pts=0)); continue
            # geometry statistics
            length = 0.0; n_up = 0; max_adx = 0.0; dys = []; n_single = 0
            njump50 = njump150 = 0; hlen = 0.0
            for a in arrs:
                if len(a) < 2:
                    n_single += 1; continue
                dx = np.diff(a[:, 0]); dy = np.diff(a[:, 1])
                seg = np.hypot(dx, dy)
                length += float(seg.sum()); n_up += int((dy < 0).sum())
                max_adx = max(max_adx, float(np.abs(dx).max()))
                dys.append(dy)
                slope = np.abs(dx) / np.maximum(np.abs(dy), 1e-9)
                njump50 += int(((np.abs(dx) >= 50) & (slope >= 10)).sum())
                njump150 += int(((np.abs(dx) >= 150) & (slope >= 10)).sum())
                hlen += float(seg[slope >= 3].sum())
            dys = np.concatenate(dys) if dys else np.zeros(0)
            # gap rows between consecutive parts
            gaps = [arrs[i + 1][0, 1] - arrs[i][-1, 1] for i in range(len(arrs) - 1)]
            gapdx = [abs(arrs[i + 1][0, 0] - arrs[i][-1, 0]) for i in range(len(arrs) - 1)]
            # zone membership of the vertices
            inside = np.zeros(len(P), bool); best = -1; bestn = 0
            for zi, (x0, y0, x1, y1) in enumerate(zone):
                m = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
                inside |= m
                if m.sum() > bestn: bestn = int(m.sum()); best = zi
            curves.append(dict(
                id=wid, part=tag, k=k, n_pts=len(P), n_parts=len(arrs), n_null=n_null, n_single=n_single, is_int=is_int,
                xmin=P[:, 0].min(), xmax=P[:, 0].max(), ymin=P[:, 1].min(), ymax=P[:, 1].max(),
                xmean=P[:, 0].mean(), xstd=P[:, 0].std(), length=length, n_up=n_up, max_adx=max_adx,
                dy_min=float(dys.min()) if len(dys) else np.nan, dy_med=float(np.median(dys)) if len(dys) else np.nan,
                dy_max=float(dys.max()) if len(dys) else np.nan, dy_zero=int((dys == 0).sum()) if len(dys) else 0,
                njump50=njump50, njump150=njump150, hlen=hlen,
                gap_sum=float(np.sum(gaps)) if gaps else 0.0, gap_max=float(np.max(gaps)) if gaps else 0.0,
                gap_min=float(np.min(gaps)) if gaps else 0.0, gapdx_max=float(np.max(gapdx)) if gapdx else 0.0,
                frac_in_zone=float(inside.mean()), zone_idx=best, zone_frac_best=bestn / len(P)))
        pts = np.concatenate(pts_all) if pts_all else np.zeros((0, 2))
        np.savez(f"{OUT}/npz/{wid}.npz", pts=np.rint(pts).astype(np.int32), part_len=np.asarray(part_len, np.int32),
                 part_curve=np.asarray(part_curve, np.int32), zone=zone.astype(np.float32), n_curves=np.int32(len(cs)))
        zw = zone[:, 2] - zone[:, 0]; zh = zone[:, 3] - zone[:, 1]
        wells.append(dict(id=wid, part=tag, n_curves=len(cs), n_zone=len(zone), zone=zj,
                          zone_ymin=zone[:, 1].min(), zone_ymax=zone[:, 3].max(), zone_xmin=zone[:, 0].min(), zone_xmax=zone[:, 2].max(),
                          zone_area=float((zw * zh).sum()), zone_w_min=zw.min(), zone_w_max=zw.max(), json_mb=len(cj) / 1e6, **info))
    print(f"{tag}: {len(df)} wells, {len(curves)} curves, {time.time() - t0:.0f}s", flush=True)
    return wells, curves


if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(6) as pool:
        res = pool.map(do_batch, range(1, 13), chunksize=1)
    wells = pd.DataFrame([w for r in res for w in r[0]])
    curves = pd.DataFrame([c for r in res for c in r[1]])
    wells.to_parquet(f"{OUT}/wells.parquet"); curves.to_parquet(f"{OUT}/curves.parquet")
    print("wells", wells.shape, "curves", curves.shape, f"{time.time() - t0:.0f}s")
    # test image headers
    import glob
    from concurrent.futures import ThreadPoolExecutor
    tp = sorted(glob.glob(f"{DATA}/test_images_0[12]/*.tif"))
    with ThreadPoolExecutor(8) as ex:
        infos = list(ex.map(tiff_info, tp))
    test = pd.DataFrame([dict(id=os.path.basename(p)[:-4], folder=os.path.basename(os.path.dirname(p)), **i) for p, i in zip(tp, infos)])
    test.to_parquet(f"{OUT}/test_wells.parquet")
    print("test", test.shape, f"{time.time() - t0:.0f}s")
