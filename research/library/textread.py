"""Printed text on the scans (curve names, scale labels) read with the open-source reader easyocr (public pretrained weights).

GPU job for the GPU host process (same conventions as infer.main / ribbon.main):
  cfg: wells = [well id, ...], out_dir, win (1600), overlap (64), max_win (windows per well, evenly spaced when a well has more),
       y_from_zone (True: only the annotated depth range +- pad_rows, for labelled wells), pad_rows (3200), cores, need_gpu_gb
One parquet per well: id, y0, y1, x0, x1 (scan pixels), conf, text.   Nothing leaves the machine.
OpenCV is used by the reader: run this job in a host that does NOT fork data-loader workers afterwards."""
import os, sys, time, traceback
import numpy as np


def main(cfg):
    from . import guard, store
    from . import train as train_mod
    out_dir = cfg["out_dir"]; os.makedirs(out_dir, exist_ok=True)
    log = train_mod.Logger(f"{out_dir}/textread.log")
    try:
        cores = guard.limit_cpu(cfg.get("cores", 4))
        ok, info = guard.preflight(need_ram_gb=8, need_gpu_gb=cfg.get("need_gpu_gb", 6), verbose=False)
        log(f"=== textread start | {len(cfg['wells'])} wells | cores {cores}")
        log("preflight", info, "OK" if ok else "NOT OK")
        if not ok:
            raise RuntimeError(f"preflight failed: {info}")
        sys.path.insert(0, cfg.get("pylibs", "/workspace/scratch/pylibs"))
        import cv2
        cv2.setNumThreads(1)
        import torch, pandas as pd
        torch.set_num_threads(2)
        import easyocr
        rd = easyocr.Reader(["en"], gpu=cfg.get("device", "cuda") != "cpu", model_storage_directory=cfg.get("models", "/workspace/scratch/ocr/models"),
                            download_enabled=False, verbose=False)
        log("reader ready")
        WIN = int(cfg.get("win", 1600)); OV = int(cfg.get("overlap", 64)); MAXW = int(cfg.get("max_win", 60)); PADR = int(cfg.get("pad_rows", 3200))
        from_zone = bool(cfg.get("y_from_zone", False))
        if from_zone:
            from . import data
        t0 = time.time(); nwin = 0; nbox = 0; nw = 0
        for wid in cfg["wells"]:
            outp = f"{out_dir}/{wid}.parquet"
            if os.path.exists(outp):
                continue
            rows = []
            with store.open_store(wid) as st:
                H, W = int(st.H), int(st.W); ya, yb = 0, H
                if from_zone:
                    z = np.asarray(data.Ann(wid).zone, float).reshape(-1, 4)
                    if len(z):
                        ya = int(max(0, z[:, 1].min() - PADR)); yb = int(min(H, z[:, 3].max() + PADR))
                starts = list(range(ya, max(ya + 1, yb - OV), WIN))
                if len(starts) > MAXW:
                    starts = [starts[int(round(i))] for i in np.linspace(0, len(starts) - 1, MAXW)]
                for y0 in starts:
                    img = st.crop(y0, min(H, y0 + WIN + OV), 0, W)
                    if img.shape[0] < 32:
                        continue
                    res = rd.readtext(np.ascontiguousarray(img), detail=1, paragraph=False, min_size=8, text_threshold=0.6, low_text=0.35, mag_ratio=1.0,
                                      canvas_size=4096, batch_size=32)
                    nwin += 1
                    for box, txt, conf in res:
                        xs = [float(p[0]) for p in box]; ys = [float(p[1]) for p in box]
                        rows.append((wid, y0 + min(ys), y0 + max(ys), min(xs), max(xs), float(conf), str(txt)))
            d = pd.DataFrame(rows, columns=["id", "y0", "y1", "x0", "x1", "conf", "text"])
            d.to_parquet(outp + ".part"); os.replace(outp + ".part", outp)
            nbox += len(d); nw += 1
            if nw % 10 == 0:
                log(f"{nw}/{len(cfg['wells'])} wells, {nwin} windows, {nbox} text boxes, {time.time() - t0:.0f}s, gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G"
                    if torch.cuda.is_available() else f"{nw} wells")
        log(f"=== done {nw} wells, {nwin} windows, {nbox} text boxes in {time.time() - t0:.0f}s")
        open(f"{out_dir}/DONE", "w").write("ok")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())
