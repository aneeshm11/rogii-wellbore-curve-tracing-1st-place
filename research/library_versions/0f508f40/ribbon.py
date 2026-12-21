"""Ribbon specialist, step 0: run a model on NARROW crops around a bundle of curves, zoomed sideways (zero-shot test of
whether single strands become separable when a strand is several mask cells wide).

GPU job for the GPU host process (same conventions as infer.main):
  cfg: ckpt, out_dir, crops = [[well, ya, x0, x1], ...], zooms = [1, 3], keep_p, cores, need_gpu_gb
Per crop and zoom one npz: prob (n,), lo / hi (n, 800) in stride-2 cells of the ZOOMED crop, msc, qual, x0, x1, ya, zoom.
Zoomed pixel u' <-> scan pixel x:  x = x0 + (u' + 0.5) / zoom - 0.5 ; mask cell c covers u' = 2c, 2c + 1."""
import os, math, time, traceback
import numpy as np
import torch
from . import guard, store, infer
from . import train as train_mod

PAD = 32; WIN = 1600


def zoom_crop(st, ya, x0, x1, zoom):
    img = st.crop(ya - PAD, ya - PAD + WIN + 2 * PAD, x0, x1)                 # (1664, w, 3), white outside the scan
    z = np.repeat(img, zoom, axis=1) if zoom > 1 else img
    Wz = z.shape[1]; Wc = int(math.ceil(Wz / 32) * 32)
    if Wc > Wz:
        z = np.concatenate([z, np.full((z.shape[0], Wc - Wz, 3), 255, np.uint8)], 1)
    return np.ascontiguousarray(z)


def bucket_crop(st, ya, x0, x1, zoom, buckets):
    """As in training (data.RibbonData): the crop is bucket / zoom scan pixels wide, centred on the ribbon, real image
    around it. Returns the zoomed crop and the scan x of its left edge."""
    need = zoom * (x1 - x0); Wc = next((b for b in buckets if need <= b), buckets[-1]); Ws = Wc // zoom
    cx0 = int(round((x0 + x1) / 2 - Ws / 2))
    img = st.crop(ya - PAD, ya - PAD + WIN + 2 * PAD, cx0, cx0 + Ws)
    return np.ascontiguousarray(np.repeat(img, zoom, axis=1)), cx0


def main_zs(cfg):
    out_dir = cfg["out_dir"]; os.makedirs(out_dir, exist_ok=True)
    log = train_mod.Logger(f"{out_dir}/ribbon.log")
    try:
        cores = guard.limit_cpu(cfg.get("cores", 4))
        torch.set_num_threads(2)
        ok, info = guard.preflight(need_ram_gb=10, need_gpu_gb=cfg.get("need_gpu_gb", 12), verbose=False)
        log(f"=== ribbon start | {len(cfg['crops'])} crops | zooms {cfg.get('zooms', [1, 3])} | cores {cores}")
        log("preflight", info, "OK" if ok else "NOT OK")
        if not ok:
            raise RuntimeError(f"preflight failed: {info}")
        dev = torch.device(cfg.get("device", "cuda:0"))
        s = torch.load(cfg["ckpt"], map_location="cpu")
        tcfg = dict(train_mod.DEFAULT); tcfg.update(s["cfg"])
        model = train_mod.build_model(tcfg, pretrained=False)
        missing = model.load_state_dict(s["ema"], strict=False)
        model.has_zone = not any(k.startswith("zone_head") for k in missing.missing_keys)
        model.has_end = False
        model.to(dev).eval().to(memory_format=torch.channels_last)
        log(f"model from {cfg['ckpt']} step {s.get('step')}")
        keep_p = float(cfg.get("keep_p", 0.05)); t0 = time.time(); n = 0
        with torch.no_grad():
            for (wid, ya, x0, x1) in cfg["crops"]:
                ya, x0, x1 = int(ya), int(x0), int(x1)
                with store.open_store(wid) as st:
                    for zoom in cfg.get("zooms", [1, 3]):
                        outp = f"{out_dir}/{wid}_{ya}_{x0}_z{zoom}.npz"
                        if os.path.exists(outp):
                            continue
                        if cfg.get("bucket"):
                            z, cx0 = bucket_crop(st, ya, x0, x1, int(zoom), tuple(cfg.get("buckets", (288, 480, 672, 864, 1056))))
                        else:
                            z = zoom_crop(st, ya, x0, x1, int(zoom)); cx0 = x0
                        x = torch.from_numpy(z[None]).to(dev).permute(0, 3, 1, 2).float().div_(255.0).contiguous(memory_format=torch.channels_last)
                        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            out = model(x, aux=False)
                        cls, masks, mlog, qlog = out["outs"][-1]
                        red = infer._reduce(masks[0], torch.sigmoid(cls.float())[0], torch.softmax(mlog.float(), -1)[0], torch.sigmoid(qlog.float())[0],
                                            None, PAD // 2, WIN // 2, keep_p)
                        if red is None:
                            np.savez_compressed(outp, prob=np.zeros(0, np.float32), lo=np.zeros((0, WIN // 2), np.int16), hi=np.zeros((0, WIN // 2), np.int16),
                                                msc=np.zeros(0, np.float32), qual=np.zeros(0, np.float32), x0=x0, x1=x1, ya=ya, zoom=zoom, cx0=cx0)
                        else:
                            np.savez_compressed(outp, prob=red[0], lo=red[1], hi=red[2], msc=red[3], qual=red[5], x0=x0, x1=x1, ya=ya, zoom=zoom, cx0=cx0)
                        del out, x
                n += 1
                if n % 50 == 0:
                    log(f"{n}/{len(cfg['crops'])} crops, {time.time() - t0:.0f}s")
        log(f"=== done {n} crops in {time.time() - t0:.0f}s")
        open(f"{out_dir}/DONE", "w").write("ok")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())


def _load_model(cfg, dev, log):
    s = torch.load(cfg["ckpt"], map_location="cpu")
    tcfg = dict(train_mod.DEFAULT); tcfg.update(s["cfg"])
    model = train_mod.build_model(tcfg, pretrained=False)
    missing = model.load_state_dict(s["ema"], strict=False)
    model.has_zone = not any(k.startswith("zone_head") for k in missing.missing_keys)
    model.has_end = not any(k.startswith("end_head") for k in missing.missing_keys) and tcfg.get("w_end", 0) > 0     # as infer.main
    model.to(dev).eval().to(memory_format=torch.channels_last)
    log(f"model from {cfg['ckpt']} step {s.get('step')} | zone head {model.has_zone} | end head {model.has_end}")
    return model


def main_batched(cfg):
    """Trained specialist on many ribbon crops: crops grouped by bucket width, loaded by a few threads, one npz per crop
    (`<out_dir>/<well>/<ya>_<x0>_<x1>.npz`): prob, lo, hi (n, 800; stride-2 cells of the ZOOMED crop), msc, qual, plo, phi
    (context rows above / below the window, 16 + 16), rowp (per-row peak confidence), cx0 (scan x of the crop's left
    edge), x0, x1, ya, zoom.   scan x of the centre of an interval:  cx0 + (lo + hi + 1) / zoom - 0.5"""
    import pandas as pd
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    out_dir = cfg["out_dir"]; os.makedirs(out_dir, exist_ok=True)
    log = train_mod.Logger(f"{out_dir}/ribbon.log")
    try:
        cores = guard.limit_cpu(cfg.get("cores", 6))
        torch.set_num_threads(2)
        ok, info = (True, "skipped (CPU smoke run)") if cfg.get("no_preflight") else guard.preflight(need_ram_gb=12, need_gpu_gb=cfg.get("need_gpu_gb", 16), verbose=False)
        zoom = int(cfg.get("zoom", 3)); buckets = tuple(cfg.get("buckets", (288, 480, 672, 864, 1056)))
        if cfg.get("crops_table"):
            t = pd.read_parquet(cfg["crops_table"]); crops = [(r.id, int(r.ya), int(r.x0), int(r.x1)) for r in t.itertuples()]
        else:
            crops = [(c[0], int(c[1]), int(c[2]), int(c[3])) for c in cfg["crops"]]
        log(f"=== ribbon (batched) start | {len(crops)} crops | zoom {zoom} | cores {cores}")
        log("preflight", info, "OK" if ok else "NOT OK")
        if not ok:
            raise RuntimeError(f"preflight failed: {info}")
        dev = torch.device(cfg.get("device", "cuda:0"))
        model = _load_model(cfg, dev, log)
        keep_p = float(cfg.get("keep_p", 0.05)); px_budget = int(cfg.get("px_budget", 3 * 1664 * 1728))
        todo = [c for c in crops if not os.path.exists(f"{out_dir}/{c[0]}/{c[1]}_{c[2]}_{c[3]}.npz")]
        def bucket(c):
            need = zoom * (c[3] - c[2]); return next((b for b in buckets if need <= b), buckets[-1])
        groups = {}
        for c in todo:
            groups.setdefault(bucket(c), []).append(c)
        batches = []
        for b, lst in sorted(groups.items()):
            lst.sort(key=lambda c: (c[0], c[1])); bs = max(1, px_budget // ((WIN + 2 * PAD) * b))
            batches += [(b, lst[i:i + bs]) for i in range(0, len(lst), bs)]
        log(f"{len(todo)} crops to do in {len(batches)} batches | per bucket { {b: len(l) for b, l in sorted(groups.items())} }")

        def load(batch):
            b, lst = batch; imgs = []; cx = []
            for (wid, ya, x0, x1) in lst:
                with store.open_store(wid) as st:
                    z, cx0 = bucket_crop(st, ya, x0, x1, zoom, (b,)); Hs = int(st.H)
                imgs.append(z); cx.append((cx0, (min(ya + WIN, Hs) - ya + 1) // 2))      # mask rows of this window (the last window of a scan is short)
            return np.stack(imgs), cx

        t0 = time.time(); n = 0; nb = 0
        with ThreadPoolExecutor(max_workers=max(1, len(cores) - 1)) as ex, torch.no_grad():
            pend = deque(); it = iter(batches)
            def feed():
                while len(pend) < 6:
                    bt = next(it, None)
                    if bt is None:
                        return
                    pend.append((bt, ex.submit(load, bt)))
            feed()
            while pend:
                (b, lst), fut = pend.popleft(); imgs, cxs = fut.result(); feed()
                x = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float().div_(255.0).contiguous(memory_format=torch.channels_last)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = model(x, aux=False)
                cls, masks, mlog, qlog = out["outs"][-1]
                pr = torch.sigmoid(cls.float()); mp = torch.softmax(mlog.float(), -1); ql = torch.sigmoid(qlog.float())
                zmap = None; emap = None                                   # exactly as infer.predict_well
                if out.get("zone") is not None and model.has_zone:
                    zmap = torch.nn.functional.interpolate(out["zone"].float(), size=masks.shape[-2:], mode="bilinear", align_corners=False) > 0
                if out.get("end") is not None and model.has_end:
                    emap = torch.nn.functional.max_pool2d(torch.sigmoid(out["end"].float()), (1, 5), 1, (0, 2))
                for j, (wid, ya, x0, x1) in enumerate(lst):
                    os.makedirs(f"{out_dir}/{wid}", exist_ok=True); outp = f"{out_dir}/{wid}/{ya}_{x0}_{x1}.npz"
                    cx0j, Rj = cxs[j]
                    red = infer._reduce(masks[j], pr[j], mp[j], ql[j], zmap[j, 0] if zmap is not None else None, PAD // 2, Rj, keep_p,
                                        emap[j, 0] if emap is not None else None)
                    if red is None:
                        np.savez_compressed(outp, prob=np.zeros(0, np.float32), lo=np.zeros((0, Rj), np.int16), hi=np.zeros((0, Rj), np.int16),
                                            msc=np.zeros(0, np.float32), qual=np.zeros(0, np.float32), plo=np.zeros((0, PAD), np.int16), phi=np.zeros((0, PAD), np.int16),
                                            mult=np.zeros((0, mp.shape[-1]), np.float16), zfrac=np.zeros(0, np.float32), endr=np.zeros((0, Rj), np.uint8),
                                            rowp=np.zeros((0, Rj), np.uint8), x0=x0, x1=x1, ya=ya, zoom=zoom, cx0=cx0j)
                    else:
                        np.savez_compressed(outp, prob=red[0], lo=red[1], hi=red[2], msc=red[3], mult=red[4].astype(np.float16), qual=red[5], zfrac=red[6], endr=red[7],
                                            plo=red[8], phi=red[9], rowp=red[11], x0=x0, x1=x1, ya=ya, zoom=zoom, cx0=cx0j)
                n += len(lst); nb += 1
                del out, x, masks
                if nb % 50 == 0:
                    log(f"{n}/{len(todo)} crops, {time.time() - t0:.0f}s, gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G" if dev.type == "cuda" else f"{n}/{len(todo)} crops")
        log(f"=== done {n} crops in {time.time() - t0:.0f}s")
        open(f"{out_dir}/DONE", "w").write("ok")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())


def main(cfg):
    if cfg.get("jobs"):                                   # several crop lists one after the other (one model load each; never side by side)
        for sub in cfg["jobs"]:
            c = dict(cfg); c.pop("jobs"); c.update(sub); main_batched(c)
        return
    return main_batched(cfg) if cfg.get("bucket") else main_zs(cfg)
