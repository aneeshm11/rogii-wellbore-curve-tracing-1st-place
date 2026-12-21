"""Inference: scan -> metric windows -> CurveFormer -> per-window curve candidates (dumped) -> polylines.

GPU stage (`predict_wells`, runs as a job in the GPU host process): for every 1600-row metric window of a well the model
sees the window plus `pad` rows of context on both sides; for every query above a low score the mask is reduced on
the GPU to one x-interval per (stride-2) row and written to disk (int16). Nothing else leaves the GPU.
CPU stage (`curves_from_dump`): intervals -> polylines, score threshold, stub filter, packing into <= 300 curves.
Splitting the two lets every post-processing choice be re-tuned against the official metric without the GPU.
"""
import os, sys, json, time, math, gc, traceback
import numpy as np
import torch, torch.nn.functional as F
from . import guard, store, geom

WIN = 1600


def window_list(H, y_lo=0, y_hi=None, win=WIN):
    """Metric windows [ya, yb) that intersect [y_lo, y_hi)."""
    y_hi = H if y_hi is None else min(H, y_hi)
    y_lo = max(0, y_lo)
    out = []
    for ya in range((int(y_lo) // win) * win, int(math.ceil(y_hi)), win):
        yb = min(H, ya + win)
        if yb > ya:
            out.append((ya, yb))
    return out


def _reduce(masks_b, prob_b, mprob_b, qual_b, zmap_b, r0, R, keep_p, emap_b=None):
    """One window, one view: masks (N, h, w) logits -> per kept query one interval per row (+ scores)."""
    keep = torch.nonzero(prob_b >= keep_p).flatten()
    if len(keep) == 0:
        return None
    def runs(zz):
        mm = zz > 0
        anyr = mm.any(-1)
        # one interval per row = the connected run of positive cells around the row's peak. (First/last positive cell
        # of the row would bridge to any stray positive elsewhere in the row and fake a horizontal sweep.)
        pk = zz.argmax(-1, keepdim=True)
        cc = torch.cumsum((~mm).to(torch.int32), -1)
        rn = mm & (cc == cc.gather(-1, pk))
        l_ = rn.to(torch.uint8).argmax(-1)
        h_ = rn.shape[-1] - 1 - rn.flip(-1).to(torch.uint8).argmax(-1)
        return mm, rn, torch.where(anyr, l_, torch.full_like(l_, -1)), torch.where(anyr, h_, torch.full_like(h_, -1))
    z = masks_b[keep, r0:r0 + R].float()                                # (n, R, w)
    m, run, lo, hi = runs(z)
    # the same in the context rows above and below the window: consecutive windows overlap there, which is what links
    # a curve across the window border reliably (top r0 rows, then bottom r0 rows)
    if r0 > 0:
        zp = torch.cat([masks_b[keep, :r0], masks_b[keep, r0 + R:r0 + R + r0]], 1).float()
        if zp.shape[1] < 2 * r0:
            zp = torch.cat([zp, torch.full((zp.shape[0], 2 * r0 - zp.shape[1], zp.shape[2]), -10.0, device=zp.device)], 1)
        _, _, plo, phi = runs(zp)
        plo = plo.cpu().numpy().astype(np.int16); phi = phi.cpu().numpy().astype(np.int16)
    else:
        plo = np.zeros((len(keep), 0), np.int16); phi = np.zeros((len(keep), 0), np.int16)
    msc = (torch.sigmoid(z) * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
    if zmap_b is not None:
        zfr = (run & zmap_b[None, r0:r0 + R]).sum((1, 2)).float() / run.sum((1, 2)).clamp(min=1).float()
    else:
        zfr = torch.ones(len(keep), device=z.device)
    if emap_b is not None:                                             # end-point evidence along the candidate, per row
        endr = (emap_b[None, r0:r0 + R] * run).amax(-1)
        endr = (endr * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    else:
        endr = np.zeros((len(keep), R), np.uint8)
    return (prob_b[keep].cpu().numpy().astype(np.float32), lo.cpu().numpy().astype(np.int16), hi.cpu().numpy().astype(np.int16),
            msc.cpu().numpy().astype(np.float32), mprob_b[keep].cpu().numpy().astype(np.float32),
            qual_b[keep].cpu().numpy().astype(np.float32), zfr.cpu().numpy().astype(np.float32), endr, plo, phi)


@torch.no_grad()
def predict_well(model, st, dev, wins, pad=32, px_budget=3 * 1664 * 1728, amp_dtype=torch.bfloat16, keep_p=0.05,
                 stride=2, max_w=4096, views=("id",)):
    """Yields per window (ya, yb, prob (n,), lo (n, R), hi (n, R), mscore, mult (n, M), qual, zfrac, src (n,)); R = rows of the
    window / stride. `views`: "id" and/or "hflip" - every view contributes its own candidates (src = index of the view);
    candidates of different views that agree are evidence, pooled later by the second stage."""
    on_gpu = dev.type == "cuda"
    H, W = st.H, st.W
    Hc = WIN + 2 * pad
    Wc = int(math.ceil(W / 32) * 32)
    bs = max(1, int(px_budget // (Hc * Wc)))
    for i in range(0, len(wins), bs):
        chunk = wins[i:i + bs]
        imgs = np.stack([st.crop(ya - pad, ya - pad + Hc, 0, Wc) for ya, yb in chunk])
        x = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float().div_(255.0).contiguous(memory_format=torch.channels_last)
        per_view = []; zcol_b = None
        for v in views:
            xv = x.flip(-1) if v == "hflip" else x
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=on_gpu):
                out = model(xv, aux=False)
            cls, masks, mlog, qlog = out["outs"][-1]
            zmap = None; zcol = None
            if out.get("zone") is not None and getattr(model, "has_zone", True):
                zmap = F.interpolate(out["zone"].float(), size=masks.shape[-2:], mode="bilinear", align_corners=False) > 0   # (B,1,h,w)
                if v == "id":
                    # column profile of the zone at stride 8, rows of the window only: the zone's x-range is a property
                    # of the whole section, so it is pooled over the well later (second stage)
                    zs = out["zone"].float().sigmoid()[:, 0]                      # (B, Hc/8, Wc/8)
                    a8 = pad // 8; zcol = zs[:, a8: zs.shape[1] - a8].mean(1).cpu().numpy().astype(np.float16)
            emap = None
            if out.get("end") is not None and getattr(model, "has_end", True):
                emap = F.max_pool2d(torch.sigmoid(out["end"].float()), (1, 5), 1, (0, 2))        # tolerant by 2 cells sideways
            if v == "hflip":                                             # back to image coordinates
                masks = masks.flip(-1); zmap = zmap.flip(-1) if zmap is not None else None
                emap = emap.flip(-1) if emap is not None else None
            per_view.append((torch.sigmoid(cls.float()), masks, torch.softmax(mlog.float(), -1), torch.sigmoid(qlog.float()), zmap, emap))
            if zcol is not None:
                zcol_b = zcol
            del out
        zc_all = zcol_b
        for b, (ya, yb) in enumerate(chunk):
            r0 = pad // stride; R = (yb - ya + stride - 1) // stride
            zc = zc_all[b] if zc_all is not None else np.zeros(0, np.float16)
            parts = []
            for vi, (prob, masks, mprob, qual, zmap, emap) in enumerate(per_view):
                red = _reduce(masks[b], prob[b], mprob[b], qual[b], zmap[b, 0] if zmap is not None else None, r0, R, keep_p,
                              emap[b, 0] if emap is not None else None)
                if red is not None:
                    parts.append(red[:7] + (np.full(len(red[0]), vi, np.int8), red[7], red[8], red[9]))
            if not parts:
                M = per_view[0][2].shape[-1]
                yield (ya, yb, np.zeros(0, np.float32), np.zeros((0, R), np.int16), np.zeros((0, R), np.int16), np.zeros(0, np.float32),
                       np.zeros((0, M), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int8),
                       np.zeros((0, R), np.uint8), zc, np.zeros((0, 2 * r0), np.int16), np.zeros((0, 2 * r0), np.int16))
                continue
            cat = [np.concatenate([p[k] for p in parts]) for k in range(11)]
            yield (ya, yb, cat[0], cat[1], cat[2], cat[3], cat[4], cat[5], cat[6], cat[7], cat[8], zc, cat[9], cat[10])
        del per_view, x


def dump_well(path, items):
    """items: list of predict_well tuples -> one npz."""
    ya = np.array([it[0] for it in items], np.int64); yb = np.array([it[1] for it in items], np.int64)
    n = np.array([len(it[2]) for it in items], np.int64)
    R = np.array([it[3].shape[1] for it in items], np.int64)
    prob = np.concatenate([it[2] for it in items]) if len(items) else np.zeros(0, np.float32)
    msc = np.concatenate([it[5] for it in items]) if len(items) else np.zeros(0, np.float32)
    lo = np.concatenate([it[3].reshape(-1) for it in items]) if len(items) else np.zeros(0, np.int16)
    hi = np.concatenate([it[4].reshape(-1) for it in items]) if len(items) else np.zeros(0, np.int16)
    mm = [it[6] for it in items if len(it) > 6]
    mult = np.concatenate(mm) if len(mm) == len(items) and len(items) else np.zeros((len(prob), 1), np.float32)
    qq = [it[7] for it in items if len(it) > 7]
    qual = np.concatenate(qq) if len(qq) == len(items) and len(items) else np.ones(len(prob), np.float32)
    zz = [it[8] for it in items if len(it) > 8]
    zfrac = np.concatenate(zz) if len(zz) == len(items) and len(items) else np.ones(len(prob), np.float32)
    ss = [it[9] for it in items if len(it) > 9]
    src = np.concatenate(ss) if len(ss) == len(items) and len(items) else np.zeros(len(prob), np.int8)
    ee = [it[10].reshape(-1) for it in items if len(it) > 10]
    endr = np.concatenate(ee) if len(ee) == len(items) and len(items) else np.zeros(0, np.uint8)
    pp = [it[12] for it in items if len(it) > 13]
    plo = np.concatenate([a.reshape(-1) for a in pp]) if len(pp) == len(items) and len(items) else np.zeros(0, np.int16)
    phi = np.concatenate([it[13].reshape(-1) for it in items]) if len(pp) == len(items) and len(items) else np.zeros(0, np.int16)
    PR = np.array([it[12].shape[1] for it in items], np.int64) if len(pp) == len(items) and len(items) else np.zeros(len(items), np.int64)
    zz2 = [it[11] for it in items if len(it) > 11]
    zcol = np.stack(zz2) if len(zz2) == len(items) and len(items) and len(zz2[0]) and len(set(len(z) for z in zz2)) == 1 else np.zeros((0, 0), np.float16)
    tmp = path + ".part.npz"
    np.savez_compressed(tmp, ya=ya, yb=yb, n=n, R=R, prob=prob, msc=msc, lo=lo, hi=hi, mult=mult.astype(np.float16), qual=qual, zfrac=zfrac,
                        src=src, endr=endr, zcol=zcol, plo=plo, phi=phi, PR=PR)
    os.replace(tmp, path)


def load_dump(path):
    z = np.load(path)
    ya, yb, n, R = z["ya"], z["yb"], z["n"], z["R"]
    prob, msc, lo, hi = z["prob"], z["msc"], z["lo"], z["hi"]
    mult = z["mult"].astype(np.float32) if "mult" in z.files else np.ones((len(prob), 1), np.float32)
    qual = z["qual"] if "qual" in z.files else np.ones(len(prob), np.float32)
    zfrac = z["zfrac"] if "zfrac" in z.files else np.ones(len(prob), np.float32)
    src = z["src"] if "src" in z.files else np.zeros(len(prob), np.int8)
    endr = z["endr"] if "endr" in z.files and len(z["endr"]) == len(lo) else None
    ens_p = z["ens_p"].astype(np.float32) if "ens_p" in z.files else None        # merged dumps: per-member scores of every candidate
    zcol = z["zcol"].astype(np.float32) if "zcol" in z.files and z["zcol"].ndim == 2 and len(z["zcol"]) == len(ya) else None
    PR = z["PR"] if "PR" in z.files and len(z["PR"]) == len(ya) and int(z["PR"].sum()) > 0 else None
    plo = z["plo"] if PR is not None else None; phi = z["phi"] if PR is not None else None
    c_ = 0
    ens_f = z["ens_f"] if "ens_f" in z.files else None
    out = []; a = 0; b = 0
    for i in range(len(ya)):
        k = int(n[i]); r = int(R[i])
        out.append(dict(ya=int(ya[i]), yb=int(yb[i]), prob=prob[a:a + k], msc=msc[a:a + k], mult=mult[a:a + k], qual=qual[a:a + k], zfrac=zfrac[a:a + k], src=src[a:a + k],
                        lo=lo[b:b + k * r].reshape(k, r), hi=hi[b:b + k * r].reshape(k, r),
                        endr=endr[b:b + k * r].reshape(k, r) if endr is not None else np.zeros((k, r), np.uint8)))
        if ens_p is not None:
            out[-1]["ens_p"] = ens_p[a:a + k]; out[-1]["ens_f"] = ens_f[a:a + k]
        if zcol is not None:
            out[-1]["zcol"] = zcol[i]
        if PR is not None:
            pr_ = int(PR[i]); out[-1]["plo"] = plo[c_:c_ + k * pr_].reshape(k, pr_); out[-1]["phi"] = phi[c_:c_ + k * pr_].reshape(k, pr_); c_ += k * pr_
        a += k; b += k * r
    floor = float(os.environ.get("MIN_PROB", 0.0))          # read a dump as if it had been made with a higher score cut-off
    if floor > 0:                                           # (every tool sees the same candidates and candidate indices)
        out = [filter_window(w, w["prob"] >= floor) for w in out]
    return out


def filter_window(w, keep):
    """A window dict restricted to the candidates selected by the boolean array `keep`."""
    out = dict(w)
    n = len(w["prob"])
    for k, v in w.items():
        if isinstance(v, np.ndarray) and k != "zcol" and v.shape[:1] == (n,):
            out[k] = v[keep]
    return out


def piece_len(parts):
    return float(sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])).sum() for p in parts))


def window_curves(w, tau=0.5, stride=2, wide=4.0, max_gap=2, min_len=50.0, min_rows=6, simplify=0.75, use_msc=False,
                  use_mult=True, mult_tau=0.5, use_qual=False, max_jump=64.0, min_part=0.0, zmin=0.0, wide_multi=12.0, spread=False, band_rows=None, nms_views=None,
                  group=None, theta=0.5, mode="group", ex_min=4.0, cw=2, dens=1, dens_min=30.0, dens_slope=1.0, dens_flat=False):
    """One window of a dump -> list of (score, parts). A query that stands for m coincident curves is emitted m times
    (copy j is kept while P(multiplicity >= j) >= mult_tau)."""
    out = []
    sc = w["prob"] * (w["msc"] if use_msc else 1.0) * (w["qual"] if use_qual else 1.0)
    order = np.flatnonzero(sc >= tau)
    if nms_views is not None and len(order) > 1 and len(np.unique(np.asarray(w["src"])[order])) > 1:
        # candidates of different views that trace the same rows are one curve seen twice: keep the stronger one
        # (duplicates inside one view are left alone - they can be genuine coincident curves)
        order = order[np.argsort(-sc[order])]
        lo_ = w["lo"][order].astype(np.float32); hi_ = w["hi"][order].astype(np.float32); pres = lo_ >= 0
        src_ = np.asarray(w["src"])[order]
        kept = []
        for a in range(len(order)):
            dup = False
            for b in kept:
                if src_[a] == src_[b]:
                    continue
                both = pres[a] & pres[b]
                if both.sum() < 6:
                    continue
                d = np.maximum(0.0, np.maximum(lo_[a] - hi_[b], lo_[b] - hi_[a]))
                near = (both & (d <= 2)).sum()
                f = 2 * near / (pres[a].sum() + pres[b].sum())
                if f >= nms_views:
                    dup = True; break
            if not dup:
                kept.append(a)
        order = order[kept]
    for k in order:
        if zmin > 0 and w["zfrac"][k] < zmin:               # lies mostly outside the predicted zone: it could only count as a leak
            continue
        lo = w["lo"][k].astype(np.float32); hi = w["hi"][k].astype(np.float32)
        ok = lo >= 0
        if ok.sum() < min_rows:
            continue
        pl = np.where(ok, stride * lo + (stride - 1) / 2 + 0.5, geom.INF).astype(np.float32)
        ph = np.where(ok, stride * hi + (stride - 1) / 2 + 0.5, -geom.INF).astype(np.float32)
        # how many coincident curves does this mask stand for?
        m_cnt = 1; tails = []
        if use_mult and w["mult"].shape[1] > 1:
            tail = 1.0 - np.cumsum(w["mult"][k])                     # tail[j-1] = P(count >= j+1)
            for j in range(1, w["mult"].shape[1]):
                if tail[j - 1] >= mult_tau:
                    m_cnt += 1; tails.append(float(tail[j - 1]))
                else:
                    break

        def trace(frac):
            pp = geom.rows_to_polyline(pl, ph, y0=w["ya"] + (stride - 1) / 2, wide=wide if m_cnt == 1 else wide_multi, max_gap=max_gap,
                                       ystep=float(stride), max_jump=max_jump, frac=frac, margin=1.0, band_rows=band_rows,
                                       group=group, theta=theta, mode=mode, ex_min=ex_min, cw=cw)
            pp = [geom.simplify(p, simplify) for p in pp]
            pp = [p for p in pp if len(p) >= 2]
            if dens > 1:
                pp = [geom.densify(p, int(dens), float(dens_min), float(dens_slope), bool(dens_flat)) for p in pp]
            if min_part > 0:                               # parts shorter than the metric's 50-px rule never count: drop them
                pp = [p for p in pp if float(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])).sum()) >= min_part]
            return pp
        if m_cnt == 1 or not spread:
            parts = trace(0.5)
            if not parts or piece_len(parts) < min_len:
                continue
            parts = geom.split_long(parts)
            out.append((float(sc[k]), parts))
            for t in tails:
                out.append((float(sc[k]) * t, parts))
        else:                                              # a band of m_cnt strands: copy j runs at (j + 0.5) / m across the band
            for j in range(m_cnt):
                parts = trace((j + 0.5) / m_cnt)
                if not parts or piece_len(parts) < min_len:
                    continue
                out.append((float(sc[k]) * (tails[j - 1] if j > 0 else 1.0), geom.split_long(parts)))
    return out


def pack(windows_curves, max_curves=300):
    """[[ (score, parts), ... ] per window] -> submission curves: the j-th best piece of every window goes to curve j."""
    n = min(max_curves, max((len(v) for v in windows_curves), default=0))
    curves = [[] for _ in range(n)]
    for lst in windows_curves:
        for j, (s, parts) in enumerate(sorted(lst, key=lambda t: -t[0])[:n]):
            curves[j].extend(parts)
    return [c for c in curves if c]


def curves_from_dump(path, tau_end=None, **kw):
    """tau_end: cut candidates at predicted annotation ends (needs a model with the end-point head) before tracing."""
    out = []
    for w in load_dump(path):
        if tau_end is not None:
            w, _ = split_at_ends(w, tau_end=tau_end)
        out.append(window_curves(w, **kw))
    return pack(out)


def main(cfg):
    """GPU job: dump window predictions for a list of wells.
    cfg: run_dir (holds cfg.json of the training run), ckpt, out_dir, wells = [(id, y_lo, y_hi)], pad, px_budget, cores."""
    from . import train as train_mod
    out_dir = cfg["out_dir"]; os.makedirs(out_dir, exist_ok=True)
    log = train_mod.Logger(f"{out_dir}/predict.log")
    wd_ = None
    try:
        cores = guard.limit_cpu(cfg.get("cores", 6))
        torch.set_num_threads(2)
        log(f"=== predict start | {len(cfg['wells'])} wells | cores {cores}")
        on_gpu = str(cfg.get("device", "cuda:0")).startswith("cuda")
        ok, info = guard.preflight(need_ram_gb=20, need_gpu_gb=cfg.get("need_gpu_gb", 16) if on_gpu else None, verbose=False)
        log("preflight", info, "OK" if ok else "NOT OK")
        if not ok:
            raise RuntimeError(f"preflight failed: {info}")
        wd_ = guard.Watchdog("predict", log_path=f"{out_dir}/watch.jsonl", every=5.0, gpu_index="auto" if on_gpu else None, stop_file=f"{out_dir}/STOP")
        dev = torch.device(cfg.get("device", "cuda:0"))
        if cfg.get("gpu_frac") and on_gpu:
            torch.cuda.set_per_process_memory_fraction(float(cfg["gpu_frac"]), 0)
        s = torch.load(cfg["ckpt"], map_location="cpu")
        tcfg = dict(train_mod.DEFAULT); tcfg.update(s["cfg"])
        model = train_mod.build_model(tcfg, pretrained=False)
        missing = model.load_state_dict(s["ema"], strict=False)
        if missing.unexpected_keys or any(not k.startswith(("zone_head", "mask_feat4", "end_head", "mp_feat", "mp_pos")) for k in missing.missing_keys):
            raise RuntimeError(f"checkpoint does not fit the model: {missing}")
        model.has_zone = not any(k.startswith("zone_head") for k in missing.missing_keys)   # checkpoints older than the zone head
        model.has_end = not any(k.startswith("end_head") for k in missing.missing_keys) and tcfg.get("w_end", 0) > 0
        model.to(dev).eval().to(memory_format=torch.channels_last)
        log(f"model from {cfg['ckpt']} step {s.get('step')}")
        t0 = time.time()
        import threading, queue
        todo = queue.Queue()
        for item in cfg["wells"]:
            todo.put(tuple(item))
        state = dict(nwin=0, n_oom=0, done=0, err=None)
        lock = threading.Lock()
        n_thr = max(1, int(cfg.get("threads", 1)))          # wells in parallel: the Python side of one well keeps one core busy
        total = len(cfg["wells"])

        def worker():
            while not wd_.stop.is_set() and state["err"] is None:
                try:
                    wid, y_lo, y_hi = todo.get_nowait()
                except queue.Empty:
                    return
                outp = f"{out_dir}/{wid}.npz"
                try:
                    if not os.path.exists(outp):
                        with store.open_store(wid) as st:
                            wins = window_list(st.H, y_lo if y_lo is not None else 0, y_hi)
                            for attempt in range(40):         # the card may be shared with another job of mine: retry on OOM
                                try:
                                    items = list(predict_well(model, st, dev, wins, pad=cfg.get("pad", 32), px_budget=cfg.get("px_budget", 3 * 1664 * 1728),
                                                              keep_p=cfg.get("keep_p", 0.05), stride=tcfg["stride"],
                                                              views=tuple(cfg.get("views", ["id"]))))
                                    break
                                except torch.OutOfMemoryError:
                                    with lock:
                                        state["n_oom"] += 1
                                    gc.collect(); torch.cuda.empty_cache(); time.sleep(1.0 + 0.5 * attempt)
                            else:
                                raise RuntimeError(f"out of memory on well {wid} after 40 attempts")
                        dump_well(outp, items)
                        with lock:
                            state["nwin"] += len(wins)
                    with lock:
                        state["done"] += 1
                        if state["done"] % 20 == 0:
                            el = time.time() - t0
                            log(f"{state['done']}/{total} wells, {state['nwin']} windows, {state['nwin'] / el:.1f} win/s, gpu {(torch.cuda.max_memory_allocated() if on_gpu else 0) / 2**30:.1f}G")
                except Exception:
                    with lock:
                        state["err"] = traceback.format_exc()
                    return

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_thr)]
        for t in threads: t.start()
        for t in threads: t.join()
        if state["err"] is not None:
            raise RuntimeError("worker failed:\n" + state["err"])
        nwin, n_oom = state["nwin"], state["n_oom"]
        if wd_.stop.is_set():
            log("STOP:", wd_.reason)
        log(f"=== done {nwin} windows in {time.time() - t0:.0f}s (oom retries {n_oom})")
        if not wd_.stop.is_set():                       # a stopped job is not a finished one
            open(f"{out_dir}/DONE", "w").write("ok")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())
        raise
    finally:
        if wd_ is not None:
            wd_.close()
        model = None
        gc.collect()
        try:
            torch.cuda.empty_cache()                    # the host process is shared: hand cached blocks back for the next job's preflight
        except Exception:
            pass
        guard.release_cores()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------------------
# Well-level reasoning on window candidates (CPU). Annotators chose a curve for a whole track, and the number of curves
# in a track is (almost) constant along depth, so evidence from neighbouring windows is pooled along chains.
def _edge_intervals(w, edge=4):
    """Per candidate: head (lo, hi, gap) from its first `edge` valid rows and tail (lo, hi, gap) from its last ones;
    gap = rows between the window border and the first / last valid row (-1: the candidate has no valid row)."""
    lo, hi = w["lo"].astype(np.float32), w["hi"].astype(np.float32)
    k, R = lo.shape
    out = np.full((k, 6), -1, np.float32)
    for j in range(k):
        v = np.flatnonzero(lo[j] >= 0)
        if len(v) == 0:
            continue
        h = v[:edge]; t = v[-edge:]
        out[j, 0:3] = (lo[j, h].min(), hi[j, h].max(), v[0])
        out[j, 3:6] = (lo[j, t].min(), hi[j, t].max(), R - 1 - v[-1])
    return out


def link_chains(ws, max_dx=4.0, edge=4, tau_link=0.05, gap_slope=0.02, max_gap_rows=600):
    """Link candidates of consecutive windows. Two candidates continue each other when the interval at the tail of the
    upper one meets the interval at the head of the lower one (distance <= max_dx cells, plus gap_slope cells per row
    of gap when one of them stops short of the border - annotated curves have gaps). Adjacent pairs are preferred.
    Returns chain ids: list (per window) of int arrays; -1 for candidates below tau_link."""
    from scipy.optimize import linear_sum_assignment
    ids = []; nxt = 0
    prev = None
    for i, w in enumerate(ws):
        k = len(w["prob"])
        cid = -np.ones(k, np.int64)
        e = _edge_intervals(w, edge) if k else np.zeros((0, 6), np.float32)
        act = w["prob"] >= tau_link
        if prev is not None and prev["w"]["yb"] == w["ya"] and k and len(prev["e"]):
            pe = prev["e"]; pa = prev["act"]
            a = np.flatnonzero(pa & (pe[:, 5] >= 0)); b = np.flatnonzero(act & (e[:, 2] >= 0))
            if len(a) and len(b):
                d = np.maximum(0, np.maximum(e[b, 0][None, :] - pe[a, 4][:, None], pe[a, 3][:, None] - e[b, 1][None, :]))
                gap = pe[a, 5][:, None] + e[b, 2][None, :]
                ok = (d <= max_dx + gap_slope * gap) & (gap <= max_gap_rows)
                cost = np.where(ok, d + 0.05 * gap, 1e6)
                r, c = linear_sum_assignment(cost)
                for rr, cc in zip(r, c):
                    if cost[rr, cc] < 1e5:
                        cid[b[cc]] = prev["cid"][a[rr]]
        for j in range(k):
            if cid[j] < 0 and act[j]:
                cid[j] = nxt; nxt += 1
        ids.append(cid)
        prev = dict(w=w, e=e, act=act, cid=cid)
    return ids, nxt


def _band_overlap(loA, hiA, loB, hiB, tol=2):
    """Row-wise tolerant overlap of interval tracks over the same rows: (nA, nB) F and number of common rows."""
    loA = loA.astype(np.float32); hiA = hiA.astype(np.float32); loB = loB.astype(np.float32); hiB = hiB.astype(np.float32)
    pa = loA >= 0; pb = loB >= 0
    d = np.maximum(0.0, np.maximum(loA[:, None, :] - hiB[None, :, :], loB[None, :, :] - hiA[:, None, :]))
    both = pa[:, None, :] & pb[None, :, :]
    near = (both & (d <= tol)).sum(-1).astype(np.float64)
    ca = near / np.maximum(1, pa.sum(-1)).astype(np.float64)[:, None]; cb = near / np.maximum(1, pb.sum(-1)).astype(np.float64)[None, :]
    return 2 * ca * cb / np.maximum(ca + cb, 1e-9), both.sum(-1)


def link_chains_overlap(ws, tau_link=0.05, f_min=0.4, min_rows=4, fallback=True):
    """Link candidates of consecutive windows through the rows both windows saw: every window is predicted with
    `pad` context rows on both sides, so the last rows of the upper window + its bottom context cover the same image
    rows as the top context + first rows of the lower window. A curve keeps its path there; a neighbour 3-10 px away
    does not. Falls back to edge continuity (`link_chains`) for dumps without context rows."""
    from scipy.optimize import linear_sum_assignment
    if not ws or "plo" not in ws[0] or ws[0]["plo"].shape[1] == 0:
        return link_chains(ws, tau_link=tau_link) if fallback else None
    ids = []; nxt = 0; prev = None
    for w in ws:
        k = len(w["prob"]); cid = -np.ones(k, np.int64); act = w["prob"] >= tau_link
        r0 = w["plo"].shape[1] // 2
        if prev is not None and prev["yb"] == w["ya"] and k and len(prev["prob"]) and prev["lo"].shape[1] >= r0 and w["lo"].shape[1] >= r0:
            a = np.flatnonzero(prev["act"]); b = np.flatnonzero(act)
            if len(a) and len(b):
                # rows [yb - pad, yb): upper main tail | lower top context ; rows [yb, yb + pad): upper bottom context | lower main head
                ulo = np.concatenate([prev["lo"][a][:, -r0:], prev["plo"][a][:, r0:]], 1); uhi = np.concatenate([prev["hi"][a][:, -r0:], prev["phi"][a][:, r0:]], 1)
                llo = np.concatenate([w["plo"][b][:, :r0], w["lo"][b][:, :r0]], 1); lhi = np.concatenate([w["phi"][b][:, :r0], w["hi"][b][:, :r0]], 1)
                Fm, common = _band_overlap(ulo, uhi, llo, lhi)
                ok = (Fm >= f_min) & (common >= min_rows)
                dp = np.abs(prev["prob"][a][:, None].astype(np.float64) - w["prob"][b][None, :].astype(np.float64))
                U = np.where(ok, 4.0 - dp + Fm, 0.0)
                # pairs that share no context rows (a member dumped without context, merged dumps): edge continuity
                eu = _edge_intervals(prev, 4)[a]; el = _edge_intervals(w, 4)[b]
                d = np.maximum(0, np.maximum(el[:, 0][None, :] - eu[:, 4][:, None], eu[:, 3][:, None] - el[:, 1][None, :]))
                gap = eu[:, 5][:, None] + el[:, 2][None, :]
                ok2 = (common < min_rows) & (eu[:, 5][:, None] >= 0) & (el[:, 2][None, :] >= 0) & (d <= 4.0 + 0.02 * gap) & (gap <= 600)
                U = np.where(ok2, 2.0 - dp - 0.1 * d, U)
                r, c = linear_sum_assignment(-U)
                for rr, cc in zip(r, c):
                    if ok[rr, cc] or ok2[rr, cc]:
                        cid[b[cc]] = prev["cid"][a[rr]]
        for j in range(k):
            if cid[j] < 0 and act[j]:
                cid[j] = nxt; nxt += 1
        ids.append(cid)
        prev = dict(w); prev["act"] = act; prev["cid"] = cid
    return ids, nxt


def chain_scores(ws, ids, n_chain, alpha=0.5, eps=1e-4):
    """Blend each candidate's objectness with the mean objectness of its chain (in logit space)."""
    s = np.zeros(n_chain); c = np.zeros(n_chain)
    lg = []
    for w, cid in zip(ws, ids):
        p = np.clip(w["prob"].astype(np.float64), eps, 1 - eps)
        l = np.log(p / (1 - p)); lg.append(l)
        m = cid >= 0
        np.add.at(s, cid[m], l[m]); np.add.at(c, cid[m], 1)
    mean = s / np.maximum(c, 1)
    out = []
    for w, cid, l in zip(ws, ids, lg):
        z = l.copy()
        m = cid >= 0
        z[m] = alpha * l[m] + (1 - alpha) * mean[cid[m]]
        out.append((1 / (1 + np.exp(-z))).astype(np.float32))
    return out, c


def curves_from_dump_linked(path, alpha=0.5, max_dx=4.0, **kw):
    """Like curves_from_dump, with objectness pooled along chains before thresholding."""
    ws = load_dump(path)
    ids, n = link_chains(ws, max_dx=max_dx)
    probs, _ = chain_scores(ws, ids, n, alpha=alpha)
    out = []
    for w, p in zip(ws, probs):
        w2 = dict(w); w2["prob"] = p
        out.append(window_curves(w2, **kw))
    return pack(out)


# ---------------------------------------------------------------------------------------------------------------
def stitch_window(w, keep, max_gap=2, max_dx=2.0, max_overlap=8):
    """Join candidates that continue each other inside a window: one stops at row r, another starts within `max_gap` rows
    below it with touching intervals (identity sometimes switches from one query to another along a curve).
    `keep`: indices of the candidates to consider. Returns a new window dict in which every chain of such candidates is
    one candidate (rows of all members; score = length-weighted mean) and the others are untouched."""
    keep = [int(k) for k in keep]
    if len(keep) < 2:
        return w, 0
    lo, hi = w["lo"], w["hi"]
    first = {}; last = {}
    for k in keep:
        v = np.flatnonzero(lo[k] >= 0)
        if len(v):
            first[k] = int(v[0]); last[k] = int(v[-1])
    ks = list(first)
    cand = []
    for i in ks:
        for j in ks:
            if i == j:
                continue
            gap = first[j] - last[i]
            if gap < 1 - max_overlap or gap > max_gap + 1:
                continue
            # rows around the junction: the tail of i and the head of j
            ri = last[i] if gap >= 1 else first[j] - 1                 # if they overlap a little, compare at the start of j
            if ri < 0 or lo[i][ri] < 0:
                continue
            rj = first[j]
            d = max(0.0, float(lo[j][rj]) - float(hi[i][ri]), float(lo[i][ri]) - float(hi[j][rj]))
            if d > max_dx:
                continue
            # i must not continue (meaningfully) below the junction and j must not exist above it
            if last[i] - first[j] > max_overlap or first[i] >= first[j]:
                continue
            cand.append((d + 0.1 * abs(gap - 1), i, j))
    if not cand:
        return w, 0
    cand.sort()
    nxt = {}; prv = {}
    for d, i, j in cand:
        if i in nxt or j in prv:
            continue
        nxt[i] = j; prv[j] = i
    if not nxt:
        return w, 0
    w2 = dict(w)
    lo2 = lo.copy(); hi2 = hi.copy(); prob2 = np.array(w["prob"], np.float32).copy()
    dead = set(); n_merge = 0
    for h in [k for k in ks if k in nxt and k not in prv]:            # heads of chains
        chain = [h]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        rows = np.array([(lo[k] >= 0).sum() for k in chain], np.float64)
        for k in chain[1:]:
            fill = (lo2[h] < 0) & (lo[k] >= 0)
            lo2[h][fill] = lo[k][fill]; hi2[h][fill] = hi[k][fill]
            dead.add(k); n_merge += 1
        prob2[h] = float((np.array([w["prob"][k] for k in chain]) * rows).sum() / max(1.0, rows.sum()))
    for k in dead:
        prob2[k] = 0.0
    w2["lo"] = lo2; w2["hi"] = hi2; w2["prob"] = prob2
    return w2, n_merge


def blank_rows(img, thr=0.02, ink_level=200):
    """img: (H, W, 3) uint8 rows of a window. True for rows that carry (almost) no ink over the full width: a log never
    has such rows inside a section (grid lines are everywhere), so they mark the seam between two sections / pages."""
    return (img.min(2) < ink_level).mean(1) < thr


def split_at_seams(w, seam_rows, min_rows=6, margin=1):
    """Cut every candidate of a window at the given stride-2 rows: the pieces above and below become separate candidates
    (annotations restart at a section seam, and the metric matches them as separate curves)."""
    if len(seam_rows) == 0 or len(w["prob"]) == 0:
        return w, 0
    lo, hi = w["lo"], w["hi"]
    R = lo.shape[1]
    cuts = sorted(set(int(c) for c in seam_rows if 0 < c < R - 1))
    keys = [k for k in w if isinstance(w[k], np.ndarray) and len(w[k]) == len(w["prob"]) and k not in ("lo", "hi")]
    new_lo, new_hi, idx = [], [], []
    n_split = 0
    for k in range(len(w["prob"])):
        ok = lo[k] >= 0
        segs = []; a = 0
        for c in cuts + [R]:
            rows = np.zeros(R, bool); rows[a:max(a, c - margin)] = True
            rows &= ok
            if rows.sum() >= min_rows:
                segs.append(rows)
            a = c + margin + 1
        if len(segs) <= 1:
            new_lo.append(lo[k]); new_hi.append(hi[k]); idx.append(k)
        else:
            n_split += len(segs) - 1
            for rows in segs:
                new_lo.append(np.where(rows, lo[k], -1)); new_hi.append(np.where(rows, hi[k], -1)); idx.append(k)
    if n_split == 0:
        return w, 0
    w2 = dict(w)
    w2["lo"] = np.stack(new_lo).astype(np.int16); w2["hi"] = np.stack(new_hi).astype(np.int16)
    for key in keys:
        w2[key] = w[key][idx]
    return w2, n_split


def split_at_ends(w, tau_end=0.5, min_rows=8, margin=1):
    """Cut candidates where the end-point head fires along them (annotations stop / restart there): each piece becomes its
    own candidate. A cut needs at least `min_rows` valid rows of the candidate on both sides."""
    if len(w["prob"]) == 0 or w.get("endr") is None or not w["endr"].any():
        return w, 0
    lo, hi, er = w["lo"], w["hi"], w["endr"]
    R = lo.shape[1]
    thr = int(round(tau_end * 255))
    keys = [k for k in w if isinstance(w[k], np.ndarray) and len(w[k]) == len(w["prob"]) and k not in ("lo", "hi", "endr", "zcol")]
    new_lo, new_hi, new_er, idx = [], [], [], []
    n_split = 0
    for k in range(len(w["prob"])):
        ok = lo[k] >= 0
        hot = (er[k] >= thr) & ok
        cuts = []
        if hot.any():
            d = np.diff(np.r_[0, hot.astype(np.int8), 0]); s_ = np.flatnonzero(d == 1); e_ = np.flatnonzero(d == -1)
            for a, b in zip(s_, e_):
                c = int((a + b - 1) // 2)
                if ok[:c].sum() >= min_rows and ok[c + 1:].sum() >= min_rows:
                    cuts.append(c)
        if not cuts:
            new_lo.append(lo[k]); new_hi.append(hi[k]); new_er.append(er[k]); idx.append(k); continue
        a = 0; segs = []
        for c in cuts + [R]:
            rows = np.zeros(R, bool); rows[a:max(a, c - margin)] = True
            rows &= ok
            if rows.sum() >= min_rows:
                segs.append(rows)
            a = c + margin + 1
        if len(segs) <= 1:
            new_lo.append(lo[k]); new_hi.append(hi[k]); new_er.append(er[k]); idx.append(k); continue
        n_split += len(segs) - 1
        for rows in segs:
            new_lo.append(np.where(rows, lo[k], -1)); new_hi.append(np.where(rows, hi[k], -1)); new_er.append(er[k]); idx.append(k)
    if n_split == 0:
        return w, 0
    w2 = dict(w)
    w2["lo"] = np.stack(new_lo).astype(np.int16); w2["hi"] = np.stack(new_hi).astype(np.int16); w2["endr"] = np.stack(new_er)
    for key in keys:
        w2[key] = w[key][idx]
    return w2, n_split
