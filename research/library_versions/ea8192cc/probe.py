"""GPU probe: peak memory and speed of train / inference steps at several input sizes (synthetic input).
Used before a real run to size batches under the shared-GPU memory cap."""
import os, time, gc, json, traceback
import torch
from . import guard, targets, loss as loss_mod, train as train_mod


def main(cfg):
    out = cfg["out"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log = train_mod.Logger(out)
    try:
        guard.limit_cpu(4)
        dev = torch.device("cuda:0")
        if cfg.get("gpu_frac"):
            torch.cuda.set_per_process_memory_fraction(float(cfg["gpu_frac"]), 0)
        used, total = guard.gpu_mem_gb()
        log(f"=== probe | physical gpu {guard.phys_gpu()} used {used:.1f}/{total:.1f} GB | torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
        tcfg = dict(train_mod.DEFAULT); tcfg.update(cfg.get("model", {}))
        model = train_mod.build_model(tcfg, pretrained=False).to(dev).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        for (B, H, W, K) in cfg["shapes"]:
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                x = torch.rand(B, 3, H, W, device=dev).contiguous(memory_format=torch.channels_last)
                ys = torch.arange(H, device=dev).float()
                lohi = torch.stack([torch.stack([100 + 60 * k + 20 * torch.sin(ys / 30 + k), 101 + 60 * k + 20 * torch.sin(ys / 30 + k)], -1) for k in range(K)])[None].repeat(B, 1, 1, 1)
                gt = targets.rasterize(lohi, W, hw=1.0, vdil=0, stride=2)
                zm = torch.ones(B, 1, H // 2, W // 2, dtype=torch.bool, device=dev)
                nk = torch.full((B,), K, device=dev)
                model.train(); ts = []; ph = [0.0, 0.0, 0.0]
                for it in range(cfg.get("iters", 4)):
                    t0 = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = model(x)
                    torch.cuda.synchronize(); t1 = time.time()
                    l, st = loss_mod.set_loss(o["outs"], o["sem"], gt, nk, zm, aux_pool=cfg.get("aux_pool", 1), dup_f=cfg.get("dup_f"))
                    l = l + loss_mod.zone_loss(o["zone"], zm)
                    torch.cuda.synchronize(); t2 = time.time()
                    opt.zero_grad(set_to_none=True); l.backward(); opt.step()
                    torch.cuda.synchronize(); ts.append(time.time() - t0)
                    if it > 0:
                        ph[0] += t1 - t0; ph[1] += t2 - t1; ph[2] += time.time() - t2
                n_ = max(1, cfg.get("iters", 4) - 1)
                log(f"   phases per step: forward {ph[0] / n_:.3f}s loss {ph[1] / n_:.3f}s backward+step {ph[2] / n_:.3f}s")
                tr_mem = torch.cuda.max_memory_allocated() / 2**30; tr_res = torch.cuda.max_memory_reserved() / 2**30
                del o, l; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                model.eval(); ti = []
                with torch.no_grad():
                    for it in range(3):
                        t0 = time.time()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            o = model(x, aux=False)
                        torch.cuda.synchronize(); ti.append(time.time() - t0)
                inf_mem = torch.cuda.max_memory_allocated() / 2**30
                log(f"B={B} {H}x{W} K={K}: train {min(ts[1:]):.3f}s/it ({B / min(ts[1:]):.1f} img/s) peak alloc {tr_mem:.1f}G reserved {tr_res:.1f}G | "
                    f"infer {min(ti[1:]):.3f}s ({B / min(ti[1:]):.1f} img/s) peak {inf_mem:.1f}G")
                del o, x, gt, zm, lohi
            except Exception as e:
                log(f"B={B} {H}x{W}: FAILED {repr(e)[:160]}")
                gc.collect(); torch.cuda.empty_cache()
        log("=== probe done")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())
        raise
    finally:
        model = None; opt = None
        guard.release_cores()
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
