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


@torch.no_grad()
def predict_well(model, st, dev, wins, pad=32, px_budget=3 * 1664 * 1728, amp_dtype=torch.bfloat16, keep_p=0.05,
                 stride=2, max_w=4096, hflip_tta=False):
    on_gpu = dev.type == "cuda"
    """Yields (ya, yb, prob (n,), lo (n, R), hi (n, R), mscore (n,)) per window; R = rows of the window / stride."""
    H, W = st.H, st.W
    Hc = WIN + 2 * pad
    Wc = int(math.ceil(W / 32) * 32)
    bs = max(1, int(px_budget // (Hc * Wc)))
    for i in range(0, len(wins), bs):
        chunk = wins[i:i + bs]
        imgs = np.stack([st.crop(ya - pad, ya - pad + Hc, 0, Wc) for ya, yb in chunk])
        x = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float().div_(255.0).contiguous(memory_format=torch.channels_last)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=on_gpu):
            out = model(x, aux=False)
        cls, masks, mlog, qlog = out["outs"][-1]
        zmap = None
        if out.get("zone") is not None and getattr(model, "has_zone", True):
            zmap = F.interpolate(out["zone"].float(), size=masks.shape[-2:], mode="bilinear", align_corners=False) > 0   # (B,1,h,w)
        prob = torch.sigmoid(cls.float())                                   # (B, N)
        qual = torch.sigmoid(qlog.float())
        mprob = torch.softmax(mlog.float(), -1)                             # (B, N, max_mult)
        for b, (ya, yb) in enumerate(chunk):
            keep = torch.nonzero(prob[b] >= keep_p).flatten()
            r0 = pad // stride; R = (yb - ya + stride - 1) // stride
            if len(keep) == 0:
                yield (ya, yb, np.zeros(0, np.float32), np.zeros((0, R), np.int16), np.zeros((0, R), np.int16), np.zeros(0, np.float32),
                       np.zeros((0, mprob.shape[-1]), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
                continue
            z = masks[b, keep, r0:r0 + R].float()                           # (n, R, w)
            m = z > 0
            anyrow = m.any(-1)
            # one interval per row = the connected run of positive cells around the row's peak. (First/last positive cell
            # of the row would bridge to any stray positive elsewhere in the row and fake a horizontal sweep.)
            peak = z.argmax(-1, keepdim=True)
            c = torch.cumsum((~m).to(torch.int32), -1)
            run = m & (c == c.gather(-1, peak))
            lo = run.to(torch.uint8).argmax(-1)
            hi = run.shape[-1] - 1 - run.flip(-1).to(torch.uint8).argmax(-1)
            lo = torch.where(anyrow, lo, torch.full_like(lo, -1)); hi = torch.where(anyrow, hi, torch.full_like(hi, -1))
            sg = torch.sigmoid(z)
            msc = (sg * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
            if zmap is not None:
                zz = zmap[b, 0, r0:r0 + R]
                zfr = (run & zz[None]).sum((1, 2)).float() / run.sum((1, 2)).clamp(min=1).float()
            else:
                zfr = torch.ones(len(keep), device=z.device)
            yield (ya, yb, prob[b, keep].cpu().numpy().astype(np.float32), lo.cpu().numpy().astype(np.int16),
                   hi.cpu().numpy().astype(np.int16), msc.cpu().numpy().astype(np.float32),
                   mprob[b, keep].cpu().numpy().astype(np.float32), qual[b, keep].cpu().numpy().astype(np.float32),
                   zfr.cpu().numpy().astype(np.float32))
        del out, masks, cls, x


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
    tmp = path + ".part.npz"
    np.savez_compressed(tmp, ya=ya, yb=yb, n=n, R=R, prob=prob, msc=msc, lo=lo, hi=hi, mult=mult.astype(np.float16), qual=qual, zfrac=zfrac)
    os.replace(tmp, path)


def load_dump(path):
    z = np.load(path)
    ya, yb, n, R = z["ya"], z["yb"], z["n"], z["R"]
    prob, msc, lo, hi = z["prob"], z["msc"], z["lo"], z["hi"]
    mult = z["mult"].astype(np.float32) if "mult" in z.files else np.ones((len(prob), 1), np.float32)
    qual = z["qual"] if "qual" in z.files else np.ones(len(prob), np.float32)
    zfrac = z["zfrac"] if "zfrac" in z.files else np.ones(len(prob), np.float32)
    out = []; a = 0; b = 0
    for i in range(len(ya)):
        k = int(n[i]); r = int(R[i])
        out.append(dict(ya=int(ya[i]), yb=int(yb[i]), prob=prob[a:a + k], msc=msc[a:a + k], mult=mult[a:a + k], qual=qual[a:a + k], zfrac=zfrac[a:a + k],
                        lo=lo[b:b + k * r].reshape(k, r), hi=hi[b:b + k * r].reshape(k, r)))
        a += k; b += k * r
    return out


def piece_len(parts):
    return float(sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])).sum() for p in parts))


def window_curves(w, tau=0.5, stride=2, wide=4.0, max_gap=2, min_len=50.0, min_rows=6, simplify=0.75, use_msc=False,
                  use_mult=True, mult_tau=0.5, use_qual=False, max_jump=64.0, min_part=0.0, zmin=0.0, wide_multi=12.0, spread=False):
    """One window of a dump -> list of (score, parts). A query that stands for m coincident curves is emitted m times
    (copy j is kept while P(multiplicity >= j) >= mult_tau)."""
    out = []
    sc = w["prob"] * (w["msc"] if use_msc else 1.0) * (w["qual"] if use_qual else 1.0)
    for k in np.flatnonzero(sc >= tau):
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
                                       ystep=float(stride), max_jump=max_jump, frac=frac, margin=1.0)
            pp = [geom.simplify(p, simplify) for p in pp]
            pp = [p for p in pp if len(p) >= 2]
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


def curves_from_dump(path, **kw):
    return pack([window_curves(w, **kw) for w in load_dump(path)])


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
        if missing.unexpected_keys or any(not k.startswith(("zone_head", "mask_feat4")) for k in missing.missing_keys):
            raise RuntimeError(f"checkpoint does not fit the model: {missing}")
        model.has_zone = not any(k.startswith("zone_head") for k in missing.missing_keys)   # checkpoints older than the zone head
        model.to(dev).eval().to(memory_format=torch.channels_last)
        log(f"model from {cfg['ckpt']} step {s.get('step')}")
        t0 = time.time(); nwin = 0; n_oom = 0
        for i, (wid, y_lo, y_hi) in enumerate(cfg["wells"]):
            outp = f"{out_dir}/{wid}.npz"
            if os.path.exists(outp):
                continue
            if wd_.stop.is_set():
                log("STOP:", wd_.reason); break
            with store.open_store(wid) as st:
                wins = window_list(st.H, y_lo if y_lo is not None else 0, y_hi)
                for attempt in range(40):                 # the card may be shared with a training job of mine: retry on OOM
                    try:
                        items = list(predict_well(model, st, dev, wins, pad=cfg.get("pad", 32), px_budget=cfg.get("px_budget", 3 * 1664 * 1728),
                                                  keep_p=cfg.get("keep_p", 0.05), stride=tcfg["stride"]))
                        break
                    except torch.OutOfMemoryError:
                        n_oom += 1
                        gc.collect(); torch.cuda.empty_cache(); time.sleep(1.0 + 0.5 * attempt)
                else:
                    raise RuntimeError(f"out of memory on well {wid} after 40 attempts")
            dump_well(outp, items); nwin += len(wins)
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                log(f"{i + 1}/{len(cfg['wells'])} wells, {nwin} windows, {nwin / el:.1f} win/s, gpu {(torch.cuda.max_memory_allocated() if on_gpu else 0) / 2**30:.1f}G")
        log(f"=== done {nwin} windows in {time.time() - t0:.0f}s (oom retries {n_oom})")
        open(f"{out_dir}/DONE", "w").write("ok")
    except Exception:
        log("EXCEPTION\n" + traceback.format_exc())
        raise
    finally:
        if wd_ is not None:
            wd_.close()
        gc.collect()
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
