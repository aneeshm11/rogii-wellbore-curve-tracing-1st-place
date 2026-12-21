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


def main(cfg):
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
                        z = zoom_crop(st, ya, x0, x1, int(zoom))
                        x = torch.from_numpy(z[None]).to(dev).permute(0, 3, 1, 2).float().div_(255.0).contiguous(memory_format=torch.channels_last)
                        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            out = model(x, aux=False)
                        cls, masks, mlog, qlog = out["outs"][-1]
                        red = infer._reduce(masks[0], torch.sigmoid(cls.float())[0], torch.softmax(mlog.float(), -1)[0], torch.sigmoid(qlog.float())[0],
                                            None, PAD // 2, WIN // 2, keep_p)
                        if red is None:
                            np.savez_compressed(outp, prob=np.zeros(0, np.float32), lo=np.zeros((0, WIN // 2), np.int16), hi=np.zeros((0, WIN // 2), np.int16),
                                                msc=np.zeros(0, np.float32), qual=np.zeros(0, np.float32), x0=x0, x1=x1, ya=ya, zoom=zoom)
                        else:
                            np.savez_compressed(outp, prob=red[0], lo=red[1], hi=red[2], msc=red[3], qual=red[5], x0=x0, x1=x1, ya=ya, zoom=zoom)
                        del out, x
                n += 1
                if n % 50 == 0:
                    log(f"{n}/{len(cfg['crops'])} crops, {time.time() - t0:.0f}s")
        log(f"=== done {n} crops in {time.time() - t0:.0f}s")
        open(f"{out_dir}/DONE", "w").write("ok")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())
