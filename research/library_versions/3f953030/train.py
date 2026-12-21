"""Training loop for CurveFormer. Runs as a job inside the shared GPU host process (a thread of that process), so:
  * no reliance on sys.argv / __main__, no spawn-based multiprocessing (fork only, workers never touch CUDA);
  * all logging goes to files in the run directory;
  * a STOP file in the run directory (or the watchdog) ends the run cleanly; checkpoints are atomic.
"""
import os, sys, json, time, math, copy, gc, traceback
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from . import guard, data, targets, store, loss as loss_mod, model as model_mod

DEFAULT = dict(
    exp="dev", run_dir=None, seed=0,
    # data
    val_part="b12", crop_h=1024, px_budget=4 * 1024 * 1728, workers=8, blend=0.7, max_bs=12,
    # model
    backbone="convnext_tiny", n_query=48, dec_layers=6, enc_layers=2, mask_dim=64, drop_path=0.1, abs_pos=True,
    # targets
    hw=1.0, vdil=0, stride=2,
    # optimisation
    steps=20000, lr=1.5e-4, bb_mult=0.5, wd=0.05, warmup=500, clip=1.0, ema=0.999, amp="bf16", accum=1,
    gpu_frac=None, cudnn_benchmark=False,
    # loss
    w_cls=2.0, w_bce=2.0, w_dice=5.0, w_noobj=0.5, w_sem=1.0, w_row=1.0, w_mult=1.0, dup_iou=0.85, max_mult=8, w_qual=1.0, aux_pool=1, dup_f=None, w_zone=1.0, coarse_aux=False, band=0, w_end=0.0,
    # augmentation
    p_gray=0.08, p_bw=0.05, scale=None, p_scale=0.5,
    # bookkeeping
    log_every=50, ckpt_every=1000, val_every=2000, val_batches=40, cores=10, init=None, resume=True,
)


class Logger:
    def __init__(self, path):
        self.path = path

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        with open(self.path, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + s + "\n")


def save_atomic(obj, path):
    tmp = path + ".part"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return (step + 1) / cfg["warmup"]
    t = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def build_model(cfg, pretrained=True):
    return model_mod.CurveFormer(backbone=cfg["backbone"], pretrained=pretrained, n_query=cfg["n_query"],
                                 dec_layers=cfg["dec_layers"], enc_layers=cfg["enc_layers"], mask_dim=cfg["mask_dim"],
                                 drop_path=cfg["drop_path"], abs_pos_enc=cfg["abs_pos"], mask_stride=cfg["stride"],
                                 max_mult=cfg["max_mult"], coarse_aux=cfg.get("coarse_aux", False))


def prep_batch(batch, cfg, dev, train=True, gen=None):
    img = batch["img"].to(dev, non_blocking=True)
    lohi = batch["lohi"].to(dev, non_blocking=True); zone = batch["zone"].to(dev, non_blocking=True)
    nk = batch["nk"].to(dev); nz = batch["nz"].to(dev)
    ends = batch["ends"].to(dev, non_blocking=True)
    if train:
        x, lohi, zone, ends = targets.augment(img, lohi, zone, p_flip=cfg.get("p_flip", 0.5), p_vflip=cfg.get("p_vflip", 0.5), p_perm=cfg.get("p_perm", 0.5),
                                               p_jit=cfg.get("p_jit", 0.5), p_gray=cfg["p_gray"], p_bw=cfg["p_bw"], gen=gen, ends=ends,
                                               p_scan=cfg.get("p_scan", 0.0), p_dash=cfg.get("p_dash", 0.0))
    else:
        x = img.permute(0, 3, 1, 2).float() / 255.0
    H, W = x.shape[-2:]
    gt = targets.rasterize(lohi, W, hw=cfg["hw"], vdil=cfg["vdil"], stride=cfg["stride"])
    zm = targets.zone_mask(zone, nz, H, W, stride=cfg["stride"])
    prep_batch.ends = targets.end_map(ends, H, W, stride=cfg["stride"]) if cfg.get("w_end", 0) > 0 else None
    return x.contiguous(memory_format=torch.channels_last), gt, nk, zm


def main(cfg_in):
    cfg = dict(DEFAULT); cfg.update(cfg_in)
    run = cfg["run_dir"]; os.makedirs(run, exist_ok=True)
    log = Logger(f"{run}/train.log")
    wd_ = None
    try:
        cores = guard.limit_cpu(cfg["cores"])
        torch.set_num_threads(2)
        log(f"=== {cfg['exp']} start | cores {cores} | pid {os.getpid()}")
        json.dump(cfg, open(f"{run}/cfg.json", "w"), indent=1)
        on_gpu = str(cfg.get("device", "cuda:0")).startswith("cuda")
        ok, info = guard.preflight(need_ram_gb=30, need_gpu_gb=cfg.get("need_gpu_gb", 12) if on_gpu else None, verbose=False)
        log("preflight", info, "OK" if ok else "NOT OK")
        if not ok:
            raise RuntimeError(f"preflight failed: {info}")
        wd_ = guard.Watchdog(cfg["exp"], log_path=f"{run}/watch.jsonl", every=5.0, gpu_index="auto" if on_gpu else None, stop_file=f"{run}/STOP")
        torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
        dev = torch.device(cfg.get("device", "cuda:0"))
        torch.backends.cudnn.benchmark = bool(cfg["cudnn_benchmark"])
        if cfg["gpu_frac"] and on_gpu:                       # hard cap for this process: the GPU is shared with other users
            torch.cuda.set_per_process_memory_fraction(float(cfg["gpu_frac"]), 0)
            log(f"gpu memory cap: {float(cfg['gpu_frac']) * torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

        wells = data.wells_table()
        have = set(f[:-4] for f in os.listdir(store.ROOT) if f.endswith(".rgz"))
        if (~wells.id.isin(have)).any():
            log(f"WARNING: {int((~wells.id.isin(have)).sum())} wells are not in the store yet and are skipped")
            wells = wells[wells.id.isin(have)].reset_index(drop=True)
        tr = wells[wells.part != cfg["val_part"]].reset_index(drop=True) if cfg["val_part"] else wells
        va = wells[wells.part == cfg["val_part"]].reset_index(drop=True) if cfg["val_part"] else wells.iloc[:0]
        if cfg.get("min_agree"):                         # label noise: annotation that does not lie on ink (EDA 06)
            ag = pd.read_parquet("/workspace/rogii/work/eda/out/e06_agree.parquet").set_index("id").agree
            bad = set(ag[ag < cfg["min_agree"]].index)
            n0 = len(tr); tr = tr[~tr.id.isin(bad)].reset_index(drop=True)
            log(f"dropped {n0 - len(tr)} training wells with annotation/ink agreement < {cfg['min_agree']}")
        if cfg.get("exclude_ids"):                       # held-out template families (yardstick): never trained on
            ex = set(pd.read_parquet(cfg["exclude_ids"]).id.astype(str))
            n0 = len(tr); tr = tr[~tr.id.isin(ex)].reset_index(drop=True)
            log(f"excluded {n0 - len(tr)} training wells listed in {os.path.basename(cfg['exclude_ids'])} ({len(ex)} ids)")
        if cfg.get("fold") is not None:                  # cross-fitted first stage: this model never sees the wells of fold k
            fk, fn = cfg["fold"]
            n0 = len(tr); tr = tr[data.fold_of(tr.id.values, int(fn)) != int(fk)].reset_index(drop=True)
            log(f"cross-fit: fold {fk} of {fn} held out -> {len(tr)} of {n0} training wells")
        n_real = len(tr)
        if cfg.get("pseudo"):                            # self-training: pseudo-annotated (test) wells join the training set
            from . import imio
            imio.PSEUDO_ROOTS.append(cfg["pseudo"] + "/npz")
            pw = pd.read_parquet(cfg["pseudo"] + "/wells.parquet")
            pw = pw[pw.id.isin(have) & (pw.clean_frac >= cfg.get("pseudo_min_clean", 0.5))].copy()
            pw["ann_root"] = cfg["pseudo"] + "/npz"       # explicit source: never the real annotation of a held-out well
            assert not set(pw.id) & set(tr.id), "pseudo-annotated wells must not be training wells"
            tr = pd.concat([tr, pw], ignore_index=True)
            log(f"pseudo-annotated wells added: {len(pw)} ({pw['mode'].value_counts().to_dict()})")
        if cfg.get("debug_wells"):                       # overfit / smoke tests: a few narrow wells
            dw = cfg["debug_wells"]
            tr = tr[tr.W <= dw.get("max_w", 10**9)].sort_values("id").head(dw.get("n", 8)).reset_index(drop=True)
        log(f"train wells {len(tr)} | val wells {len(va)}")
        if cfg.get("boost_part"):
            bw_ = data.mode_weights(tr, cfg["blend"]) * tr.part.map(lambda q: float(cfg["boost_part"].get(q, 1.0))).values
            for q in cfg["boost_part"]:
                log(f"sampling boost: part {q}: {int((tr.part == q).sum())} wells get {float(bw_[(tr.part == q).values].sum() / bw_.sum()):.1%} of the draws")

        model = build_model(cfg, pretrained=cfg.get("pretrained", True)).to(dev).to(memory_format=torch.channels_last)
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.param_groups(cfg["lr"], cfg["bb_mult"], cfg["wd"]), betas=(0.9, 0.999))
        base_lrs = [g["lr"] for g in opt.param_groups]
        step = 0
        ck = f"{run}/last.pt"
        if cfg["resume"] and os.path.exists(ck):
            s = torch.load(ck, map_location="cpu")
            model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); step = s["step"]
            log(f"resumed from step {step}")
        elif cfg["init"]:
            s = torch.load(cfg["init"], map_location="cpu")
            missing = model.load_state_dict(s["ema"], strict=False); ema.load_state_dict(model.state_dict())
            log(f"init from {cfg['init']}: {missing}")
        log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
        amp_dtype = torch.bfloat16 if cfg["amp"] == "bf16" else torch.float16

        rb = cfg.get("ribbon")
        if rb:                                           # strand specialist: zoomed crops around bundles of annotated curves
            rt = pd.read_parquet(rb["table"]); zr = int(rb.get("zoom", 3))
            # held-out wells never train the specialist, not even through pseudo-labels (their real crops are the validation set)
            rtr = rt[rt.id.isin(set(tr.id)) & ~rt.id.isin(set(va.id))].reset_index(drop=True); rva = rt[rt.id.isin(set(va.id))].reset_index(drop=True)
            if rb.get("pseudo_table"):                   # self-training: bundle crops of pseudo-annotated TEST wells (column ann_root)
                rp = pd.read_parquet(rb["pseudo_table"]); rp = rp[~rp.id.isin(set(va.id)) & ~rp.id.isin(set(rtr.id))]
                rtr = pd.concat([rtr, rp], ignore_index=True)
                log(f"ribbon self-training: {len(rp)} pseudo crops in {rp.id.nunique()} wells added")
            if "ann_root" in rva.columns:
                rva = rva[~rva.ann_root.astype(str).str.len().gt(0)].reset_index(drop=True)
            log(f"ribbon mode: zoom {zr} | train crops {len(rtr)} in {rtr.id.nunique()} wells | val crops {len(rva)} in {rva.id.nunique()} wells")
            rcol = pd.read_parquet(rb["colors"]) if rb.get("colors") else None; pcol = float(rb.get("p_color", 0.0)); pemp = float(rb.get("p_empty", 0.15))
            msh = float(rb.get("min_share", 0.45)); hld = float(rb.get("hl_dim", 0.0))
            if rcol is not None:
                log(f"ribbon colour mode: p_color {pcol} p_empty {pemp} min_share {msh} highlight dim {hld} | curve-windows with a colour {len(rcol)} (share >= 0.45: {(rcol.share >= 0.45).mean():.3f})")
            loader = data.make_ribbon_loader(rtr, cfg["crop_h"], cfg["px_budget"], steps=cfg["steps"] - step, workers=cfg["workers"],
                                             seed=cfg["seed"] + step, max_bs=cfg["max_bs"], pin=on_gpu, zoom=zr, colors=rcol, p_color=pcol, p_empty=pemp,
                                             min_share=msh, hl_dim=hld)
        else:
            loader = data.make_loader(tr, cfg["crop_h"], cfg["px_budget"], steps=cfg["steps"] - step, workers=cfg["workers"],
                                      seed=cfg["seed"] + step, blend=cfg["blend"], max_bs=cfg["max_bs"], pin=on_gpu,
                                      scale=tuple(cfg["scale"]) if cfg.get("scale") else None, p_scale=cfg.get("p_scale", 0.5),
                                      fam_blend=cfg.get("fam_blend", 0.0), boost=cfg.get("boost_part"), mode_boost=cfg.get("mode_boost"))
            if cfg.get("mode_boost"):
                mw_ = data.mode_weights(tr, cfg["blend"]) * tr["mode"].map(lambda m: float(cfg["mode_boost"].get(m, 1.0))).values
                log("mode boost " + str(cfg["mode_boost"]) + ": draw shares " + ", ".join(f"{m}:{mw_[(tr['mode'] == m).values].sum() / mw_.sum():.1%}" for m in sorted(tr["mode"].unique())))
        val_batches = []
        if len(va) and cfg["val_every"]:
            if rb:
                rva = data.ribbon_table(rva, zr)
                vds = data.RibbonData(rva, cfg["crop_h"], zoom=zr, colors=rcol, p_color=pcol, p_empty=pemp, min_share=msh, hl_dim=hld)
                vs = data.BucketSampler(rva, cfg["crop_h"], cfg["px_budget"], weights=None, seed=1234, steps=cfg["val_batches"],
                                        buckets=data.ribbon_buckets(zr), max_bs=cfg["max_bs"])
            else:
                vds = data.CropData(va, cfg["crop_h"])
                vs = data.BucketSampler(va, cfg["crop_h"], cfg["px_budget"], weights=data.mode_weights(va, 1.0), seed=1234,
                                        steps=cfg["val_batches"], max_bs=cfg["max_bs"])
            val_items = list(iter(vs))
        gen = torch.Generator(device=dev); gen.manual_seed(cfg["seed"] + step)
        pretrained = cfg.get("pretrained", True)

        def validate(net):
            net.eval(); agg = {}; n = 0
            with torch.no_grad():
                for items in val_items:
                    b = data.collate([vds[it] for it in items])
                    x, gt, nk, zm = prep_batch(b, cfg, dev, train=False)
                    with torch.autocast(dev.type, dtype=amp_dtype, enabled=on_gpu):
                        out = net(x, aux=False)
                    l, st = loss_mod.set_loss(out["outs"], out["sem"], gt, nk, zm, cfg["w_cls"], cfg["w_bce"], cfg["w_dice"], cfg["w_noobj"], cfg["w_sem"], w_row=cfg["w_row"], w_mult=cfg["w_mult"], dup_iou=cfg["dup_iou"], w_qual=cfg["w_qual"], aux_pool=cfg["aux_pool"], dup_f=cfg["dup_f"], band=cfg["band"])
                    st["loss"] = float(l)
                    zt = F.adaptive_avg_pool2d(zm.float(), out["zone"].shape[-2:]) > 0.5
                    zp = out["zone"].float() > 0
                    st["zone_iou"] = float((zt & zp).sum()) / max(1.0, float((zt | zp).sum()))
                    for k, v in st.items():
                        agg[k] = agg.get(k, 0.0) + v
                    n += 1
            return {k: v / n for k, v in agg.items()}

        t0 = time.time(); t_data = 0.0; tl = time.time(); acc = {}; nacc = 0; seen = 0; gnorm = 0.0; n_oom = 0
        model.train(); opt.zero_grad(set_to_none=True)
        for batch in loader:
            t_data += time.time() - tl
            if wd_.stop.is_set():
                log("STOP:", wd_.reason); break
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_at(step, cfg)
            try:
                x, gt, nk, zm = prep_batch(batch, cfg, dev, train=True, gen=gen)
                mp = None
                if cfg.get("mp_k", 0) > 0:                 # mask-piloted queries: up to mp_k annotated curves per image
                    Kq = int(cfg["mp_k"]); Bn = gt.shape[0]
                    mp_t = torch.zeros(Bn, Kq, gt.shape[2], gt.shape[3], device=dev); mp_v = torch.zeros(Bn, Kq, dtype=torch.bool, device=dev)
                    for bi in range(Bn):
                        gg = gt[bi, : int(nk[bi])].float() * zm[bi, 0].float()[None]
                        ix = torch.nonzero(gg.flatten(1).sum(1) >= 12).flatten()
                        if len(ix):
                            ix = ix[torch.randperm(len(ix), device=dev, generator=gen)[:Kq]]
                            mp_t[bi, : len(ix)] = gg[ix]; mp_v[bi, : len(ix)] = True
                    mp = dict(masks=mp_t, valid=mp_v)
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=on_gpu):
                    out = model(x, mp=mp)
                l, st = loss_mod.set_loss(out["outs"], out["sem"], gt, nk, zm, cfg["w_cls"], cfg["w_bce"], cfg["w_dice"], cfg["w_noobj"], cfg["w_sem"], w_row=cfg["w_row"], w_mult=cfg["w_mult"], dup_iou=cfg["dup_iou"], w_qual=cfg["w_qual"], aux_pool=cfg["aux_pool"], dup_f=cfg["dup_f"], band=cfg["band"])
                if cfg["w_zone"] > 0:
                    lz = loss_mod.zone_loss(out["zone"], zm); l = l + cfg["w_zone"] * lz; st["loss_zone"] = float(lz.detach())
                if cfg["w_end"] > 0:
                    le = loss_mod.end_loss(out["end"], prep_batch.ends, zm); l = l + cfg["w_end"] * le; st["loss_end"] = float(le.detach())
                if mp is not None:
                    lmp = loss_mod.mp_loss(out["mp_outs"], mp["masks"], mp["valid"], zm, cfg["w_bce"], cfg["w_dice"], cfg["w_row"], cfg["w_cls"])
                    l = l + cfg.get("w_mp", 1.0) * lmp; st["loss_mp"] = float(lmp.detach())
                if not torch.isfinite(l):
                    log(f"non-finite loss at step {step}; batch skipped", st)
                    opt.zero_grad(set_to_none=True); step += 1; tl = time.time(); continue
                (l / cfg["accum"]).backward()
            except torch.OutOfMemoryError:
                n_oom += 1
                log(f"OOM at step {step} (batch {tuple(batch['img'].shape)}, K {int(batch['nk'].max())}); skipped [{n_oom}]")
                out = l = x = gt = zm = mp = None
                opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
                if n_oom > 50:
                    raise
                step += 1; tl = time.time(); continue
            if (step + 1) % cfg["accum"] == 0:
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]))
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    k = (step + 1) // cfg["accum"]
                    d = min(cfg["ema"], (1 + k) / (10 + k))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            step += 1; seen += x.shape[0]
            st["loss"] = float(l.detach()); st["gnorm"] = gnorm
            out = l = None                                 # release the graph (validation / next batch need the memory)
            for k, v in st.items():
                acc[k] = acc.get(k, 0.0) + v
            nacc += 1
            if step % cfg["log_every"] == 0:
                el = time.time() - t0
                m = {k: v / nacc for k, v in acc.items()}
                log(f"step {step}/{cfg['steps']} loss {m['loss']:.3f} cls {m['loss_cls']:.3f} bce {m['loss_bce']:.3f} dice {m['loss_dice']:.3f} row {m['loss_row']:.3f} mult {m['loss_mult']:.3f} "
                    f"sem {m['loss_sem']:.3f} zone {m.get('loss_zone', 0):.3f} end {m.get('loss_end', 0):.3f} mp {m.get('loss_mp', 0):.2f} good {m['n_match_good'] / max(1, m['n_gt']):.2f} F {m['f_sum'] / max(1, m['n_gt']):.3f} gn {m['gnorm']:.1f} lr {opt.param_groups[1]['lr']:.2e} "
                    f"| {seen / el:.1f} img/s data {t_data / el:.2f} | gpu {(torch.cuda.max_memory_allocated() if on_gpu else 0) / 2**30:.1f}G rss {guard.tree_rss_gb():.1f}G")
                with open(f"{run}/metrics.jsonl", "a") as f:
                    f.write(json.dumps(dict(step=step, t=round(el, 1), **{k: round(v, 5) for k, v in m.items()})) + "\n")
                acc = {}; nacc = 0
            if step % cfg["ckpt_every"] == 0 or step == cfg["steps"]:
                save_atomic(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), ck)
            if val_batches is not None and cfg["val_every"] and len(va) and (step % cfg["val_every"] == 0 or step == cfg["steps"]):
                vm = validate(ema); model.train()
                log(f"VAL step {step} loss {vm['loss']:.3f} cls {vm['loss_cls']:.3f} bce {vm['loss_bce']:.3f} dice {vm['loss_dice']:.3f} row {vm['loss_row']:.3f} mult {vm['loss_mult']:.3f} "
                    f"sem {vm['loss_sem']:.3f} good {vm['n_match_good'] / max(1, vm['n_gt']):.3f} F {vm['f_sum'] / max(1, vm['n_gt']):.3f} "
                    f"mult_ok {vm['mult_ok'] / max(1, vm['n_gt']):.3f} zone_iou {vm.get('zone_iou', 0):.3f}")
                with open(f"{run}/val.jsonl", "a") as f:
                    f.write(json.dumps(dict(step=step, **{k: round(v, 5) for k, v in vm.items()})) + "\n")
                save_atomic(dict(ema=ema.state_dict(), step=step, cfg=cfg), f"{run}/ema_{step:06d}.pt")
            if step >= cfg["steps"]:
                break
            tl = time.time()
        save_atomic(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), ck)
        log(f"=== done at step {step}, {time.time() - t0:.0f}s, peak rss {wd_.peak_rss:.1f} GB")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())
        raise
    finally:
        try:
            if wd_ is not None:
                wd_.close()
        except Exception:
            pass
        loader = None; model = None; ema = None; opt = None
        guard.release_cores()
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
