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


class ScaledStore:
    """A scan seen through an integer zoom: the model is run on the s-times enlarged image (low-resolution scans, 100 dpi,
    then look like the 200-dpi scans most of the training wells are). Coordinates of this object are enlarged pixels."""

    def __init__(self, st, s=2, binar=False):
        self.st, self.s, self.binar = st, int(s), binar
        self.H, self.W = st.H * self.s, st.W * self.s

    def crop(self, y0, y1, x0, x1, fill=255):
        # torch, not OpenCV: this runs inside the GPU host process, and an OpenCV thread pool created there deadlocks
        # every data-loader worker forked from the host afterwards (it happened on 2026-12-06, 19:30 UTC)
        s = self.s
        oy0, oy1 = int(math.floor(y0 / s)), int(math.ceil(y1 / s)); ox0, ox1 = int(math.floor(x0 / s)), int(math.ceil(x1 / s))
        src = self.st.crop(oy0, oy1, ox0, ox1)
        t = torch.from_numpy(np.ascontiguousarray(src)).permute(2, 0, 1)[None].float()
        big = F.interpolate(t, scale_factor=s, mode="bilinear", align_corners=False).round_().clamp_(0, 255).byte()[0].permute(1, 2, 0).numpy()
        if self.binar:
            big = np.where(big < 128, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(big[y0 - oy0 * s: y1 - oy0 * s, x0 - ox0 * s: x1 - ox0 * s])


class ClosedStore:
    """12-12: a scan whose dark strokes are closed vertically (per channel: running min over L rows, then running max over L
    rows) - gaps shorter than L rows inside dashed / dotted curves are filled, solid ink is unchanged. Inference view only."""

    def __init__(self, st, L=15):
        self.st, self.L = st, int(L)
        self.H, self.W = st.H, st.W

    def crop(self, y0, y1, x0, x1, fill=255):
        from scipy.ndimage import minimum_filter1d, maximum_filter1d
        L = self.L
        a = self.st.crop(y0 - L, y1 + L, x0, x1, fill)
        a = maximum_filter1d(minimum_filter1d(a, size=L, axis=0, mode="nearest"), size=L, axis=0, mode="nearest")
        return np.ascontiguousarray(a[L:L + (y1 - y0)])


class ShrunkStore:
    """A scan seen at 1/s of its size (area average, torch - never OpenCV in the GPU host): the same number of input
    pixels then covers s times the depth and all tracks at once. 1-bit scans stay 1-bit, as in the scale augmentation."""

    def __init__(self, st, s=2):
        self.st, self.s = st, int(s)
        self.H, self.W = st.H // self.s, st.W // self.s

    def crop(self, y0, y1, x0, x1, fill=255):
        s = self.s
        src = self.st.crop(y0 * s, y1 * s, x0 * s, x1 * s, fill)
        onebit = bool(((src == 0) | (src == 255)).all())
        t = torch.from_numpy(np.ascontiguousarray(src)).permute(2, 0, 1)[None].float()
        small = F.avg_pool2d(t, s).round_().clamp_(0, 255).byte()[0].permute(1, 2, 0).numpy()
        if onebit:
            small = np.where(small < 180, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(small)


def _reduce(masks_b, prob_b, mprob_b, qual_b, zmap_b, r0, R, keep_p, emap_b=None, emb_b=None, thr_extra=()):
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
            qual_b[keep].cpu().numpy().astype(np.float32), zfr.cpu().numpy().astype(np.float32), endr, plo, phi,
            emb_b[keep].float().cpu().numpy().astype(np.float16) if emb_b is not None else np.zeros((len(keep), 0), np.float16),
            (torch.sigmoid(z.amax(-1)) * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy(),      # per row: confidence of the mask's peak
            [tuple(a.cpu().numpy().astype(np.int16) for a in runs(z - math.log(t / (1 - t)))[2:]) for t in thr_extra])   # intervals at other mask thresholds


@torch.no_grad()
def predict_well(model, st, dev, wins, pad=32, px_budget=3 * 1664 * 1728, amp_dtype=torch.bfloat16, keep_p=0.05,
                 stride=2, max_w=4096, views=("id",), with_emb=False, thr_extra=(), win=WIN):
    """Yields per window (ya, yb, prob (n,), lo (n, R), hi (n, R), mscore, mult (n, M), qual, zfrac, src (n,)); R = rows of the
    window / stride. `views`: "id" and/or "hflip" - every view contributes its own candidates (src = index of the view);
    candidates of different views that agree are evidence, pooled later by the second stage."""
    on_gpu = dev.type == "cuda"
    H, W = st.H, st.W
    Hc = win + 2 * pad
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
            per_view.append((torch.sigmoid(cls.float()), masks, torch.softmax(mlog.float(), -1), torch.sigmoid(qlog.float()), zmap, emap,
                             out["qemb"] if (with_emb and out.get("qemb") is not None) else None))
            if zcol is not None:
                zcol_b = zcol
            del out
        zc_all = zcol_b
        for b, (ya, yb) in enumerate(chunk):
            r0 = pad // stride; R = (yb - ya + stride - 1) // stride
            zc = zc_all[b] if zc_all is not None else np.zeros(0, np.float16)
            parts = []; extra_b = []
            for vi, (prob, masks, mprob, qual, zmap, emap, qe) in enumerate(per_view):
                red = _reduce(masks[b], prob[b], mprob[b], qual[b], zmap[b, 0] if zmap is not None else None, r0, R, keep_p,
                              emap[b, 0] if emap is not None else None, qe[b] if qe is not None else None, thr_extra)
                if red is not None:
                    parts.append(red[:7] + (np.full(len(red[0]), vi, np.int8), red[7], red[8], red[9], red[10], red[11]))
                    extra_b.append(red[12])
            if not parts:
                M = per_view[0][2].shape[-1]
                yield (ya, yb, np.zeros(0, np.float32), np.zeros((0, R), np.int16), np.zeros((0, R), np.int16), np.zeros(0, np.float32),
                       np.zeros((0, M), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int8),
                       np.zeros((0, R), np.uint8), zc, np.zeros((0, 2 * r0), np.int16), np.zeros((0, 2 * r0), np.int16), np.zeros((0, 0), np.float16),
                       np.zeros((0, R), np.uint8), [(np.zeros((0, R), np.int16), np.zeros((0, R), np.int16)) for _ in thr_extra])
                continue
            cat = [np.concatenate([p[k] for p in parts]) for k in range(13)]
            ex = [(np.concatenate([e[j][0] for e in extra_b]), np.concatenate([e[j][1] for e in extra_b])) for j in range(len(thr_extra))]
            yield (ya, yb, cat[0], cat[1], cat[2], cat[3], cat[4], cat[5], cat[6], cat[7], cat[8], zc, cat[9], cat[10], cat[11], cat[12], ex)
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
    mthr = os.environ.get("MASK_THR")
    if mthr:                                                # read the dump as if the masks had been cut at another threshold
        zt = np.load(os.path.join(os.path.dirname(path), "thr", os.path.basename(path)))
        lo, hi = zt[f"lo_{mthr}"], zt[f"hi_{mthr}"]
    rp_path = os.path.join(os.path.dirname(path), "rowp", os.path.basename(path)[:-4] + ".npy")
    rowp = np.load(rp_path) if os.path.exists(rp_path) else None
    if rowp is not None and len(rowp) != len(lo):
        rowp = None
    out = []; a = 0; b = 0
    for i in range(len(ya)):
        k = int(n[i]); r = int(R[i])
        out.append(dict(ya=int(ya[i]), yb=int(yb[i]), prob=prob[a:a + k], msc=msc[a:a + k], mult=mult[a:a + k], qual=qual[a:a + k], zfrac=zfrac[a:a + k], src=src[a:a + k],
                        lo=lo[b:b + k * r].reshape(k, r), hi=hi[b:b + k * r].reshape(k, r),
                        endr=endr[b:b + k * r].reshape(k, r) if endr is not None else np.zeros((k, r), np.uint8)))
        out[-1]["gi"] = np.arange(a, a + k, dtype=np.int64)      # position of the candidate in the dump (row of the embedding sidecar)
        if rowp is not None:
            out[-1]["rp"] = rowp[b:b + k * r].reshape(k, r)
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
                  group=None, theta=0.5, mode="group", ex_min=4.0, cw=2, dens=1, dens_min=30.0, dens_slope=1.0, dens_flat=False, row_thr=None, pad=0.0,
                  sx=0.0, sy=0.0, sxw=None, syw=None, blob_trim=0, blob_min=4, jit=0.0):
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
        if row_thr and "rp" in w:                            # rows whose mask peak is less confident than row_thr count as absent
            ok = ok & (w["rp"][k] >= 255.0 * row_thr)
        if ok.sum() < min_rows:
            continue
        pl = np.where(ok, stride * lo + (stride - 1) / 2 + 0.5 - pad, geom.INF).astype(np.float32)      # pad: every run widened by pad px on both sides
        ph = np.where(ok, stride * hi + (stride - 1) / 2 + 0.5 + pad, -geom.INF).astype(np.float32)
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
                                       group=group, theta=theta, mode=mode, ex_min=ex_min, cw=cw, blob_trim=int(blob_trim), blob_min=int(blob_min))
            if sxw is not None or syw is not None:         # separate registration for sideways sweeps (vertices of a horizontal segment)
                q = []
                for p in pp:
                    if len(p) >= 2:
                        d = np.diff(p, axis=0); hz = (np.abs(d[:, 1]) < 0.5) & (np.abs(d[:, 0]) >= 2.0)
                        sw = np.zeros(len(p), bool); sw[:-1] |= hz; sw[1:] |= hz
                        p = p + np.where(sw[:, None], np.array([sx if sxw is None else sxw, sy if syw is None else syw], p.dtype)[None], np.array([sx, sy], p.dtype)[None])
                    q.append(p.astype(np.float32))
                pp = q
            if jit:                                        # diagnostic: extra position noise of +-jit px (how much does quantisation cost?)
                rg = np.random.default_rng(int(w["ya"]) * 1000 + int(k))
                pp = [p + rg.uniform(-jit, jit, p.shape).astype(p.dtype) for p in pp]
            pp = [geom.simplify(p, simplify) for p in pp]
            pp = [p for p in pp if len(p) >= 2]
            if (sx or sy) and sxw is None and syw is None:  # sub-pixel registration of the traced line against the annotation frame
                pp = [p + np.array([sx, sy], p.dtype) for p in pp]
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
        torch.set_num_threads(8)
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
                        with store.open_store(wid) as st0:
                            zs = int(cfg.get("zoom", 1))
                            if zs > 1 and st0.W > int(cfg.get("zoom_max_w", 1024)):
                                with lock:
                                    state["done"] += 1           # zoomed inference is only for narrow scans: the others are skipped
                                continue
                            st = ScaledStore(st0, zs) if zs > 1 else st0
                            if cfg.get("close_v"):
                                st = ClosedStore(st, int(cfg["close_v"]))
                            wins = window_list(st.H, (y_lo if y_lo is not None else 0) * zs, None if y_hi is None else y_hi * zs)
                            sh = int(cfg.get("shrink", 1)); wwin = WIN
                            if sh > 1:                           # half-size view: metric windows keep their identity (ya_small = ya / sh)
                                st = ShrunkStore(st0, sh); wwin = WIN // sh
                                wins = window_list(st.H, (y_lo if y_lo is not None else 0) // sh, None if y_hi is None else int(math.ceil(y_hi / sh)), win=wwin)
                            for attempt in range(40):         # the card may be shared with another job of mine: retry on OOM
                                try:
                                    items = list(predict_well(model, st, dev, wins, pad=cfg.get("pad", 32), px_budget=cfg.get("px_budget", 3 * 1664 * 1728),
                                                              keep_p=cfg.get("keep_p", 0.05), stride=tcfg["stride"],
                                                              views=tuple(cfg.get("views", ["id"])), with_emb=bool(cfg.get("dump_emb", False)),
                                                              thr_extra=tuple(cfg.get("dump_thr", ())), win=wwin))
                                    break
                                except torch.OutOfMemoryError:
                                    with lock:
                                        state["n_oom"] += 1
                                    gc.collect(); torch.cuda.empty_cache(); time.sleep(1.0 + 0.5 * attempt)
                            else:
                                raise RuntimeError(f"out of memory on well {wid} after 40 attempts")
                        if cfg.get("dump_emb"):                # query embeddings of the candidates, same order as the dump (sidecar file)
                            ee = [it[14] for it in items]
                            D_ = max((e.shape[1] for e in ee), default=0)
                            em = np.concatenate([e for e in ee if e.shape[1] == D_]) if D_ else np.zeros((0, 0), np.float16)
                            os.makedirs(f"{out_dir}/emb", exist_ok=True)
                            tmp_ = f"{out_dir}/emb/{wid}.npy.part.npy"
                            np.save(tmp_, em.astype(np.float16)); os.replace(tmp_, f"{out_dir}/emb/{wid}.npy")
                            # row confidences, flat, same layout as lo / hi of the dump (window after window, candidate after candidate)
                            os.makedirs(f"{out_dir}/rowp", exist_ok=True)
                            rp = np.concatenate([it[15].reshape(-1) for it in items]) if items else np.zeros(0, np.uint8)
                            tmp_ = f"{out_dir}/rowp/{wid}.npy.part.npy"
                            np.save(tmp_, rp.astype(np.uint8)); os.replace(tmp_, f"{out_dir}/rowp/{wid}.npy")
                        if cfg.get("dump_thr"):                # the same candidates' intervals at other mask thresholds (sidecar, flat like lo / hi)
                            os.makedirs(f"{out_dir}/thr", exist_ok=True)
                            dd_ = {}
                            for j_, t_ in enumerate(cfg["dump_thr"]):
                                dd_[f"lo_{int(round(100 * t_))}"] = np.concatenate([it[16][j_][0].reshape(-1) for it in items]) if items else np.zeros(0, np.int16)
                                dd_[f"hi_{int(round(100 * t_))}"] = np.concatenate([it[16][j_][1].reshape(-1) for it in items]) if items else np.zeros(0, np.int16)
                            tmp_ = f"{out_dir}/thr/{wid}.npz.part.npz"
                            np.savez_compressed(tmp_, **dd_); os.replace(tmp_, f"{out_dir}/thr/{wid}.npz")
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


# ----------------------------------------------------------------------------------------------------------------------
# Bundles: colour-consistent identity.  In a bundle (array-tool curves that travel together, 9+ curves per window in
# 13.5 % of the windows) every strand has its own ink colour and the annotation follows the colour. The masks do
# not always: a query follows one strand, the strands meet, and it leaves on another one. Pooled over the bundle
# nothing is missed, but pair by pair ~5 % of the length sits on the wrong annotated curve (1.1 pt of the score).
# `recolor_bundles` re-deals the per-row intervals among the members of a bundle by ink colour.
def _ink_colours(img, C, pres, stride=2):
    """img (h, w, 3) uint8 of the window; C (m, R) interval centres in cells. Returns colour (m, R, 3) in 0..1 of the
    darkest pixel (lowest channel sum; a pure red and a black pixel must not tie) of the 2 x 2 cell at every centre,
    and whether it is ink."""
    h, w = img.shape[:2]
    m, R = C.shape
    y0 = np.clip(stride * np.arange(R), 0, h - 2)
    x0 = np.clip(np.floor(stride * np.where(pres, C, 0.0)).astype(np.int64), 0, w - 2)
    best = None; bestv = None
    for dy in (0, 1):
        for dx in (0, 1):
            px = img[(y0 + dy)[None, :], x0 + dx]                       # (m, R, 3)
            v = px.astype(np.int16).sum(-1)
            if best is None:
                best = px.copy(); bestv = v
            else:
                upd = v < bestv
                best[upd] = px[upd]; bestv = np.where(upd, v, bestv)
    return best.astype(np.float32) / 255.0, (best.min(-1) < 200) & pres


def _mode_filter(lab, valid, k):
    """Running mode of integer labels along the last axis (window 2k+1), ignoring invalid positions."""
    m, R = lab.shape
    nl = int(lab.max()) + 1
    out = lab.copy()
    cnt = np.zeros((m, nl, R + 1), np.int32)
    oh = (lab[:, None, :] == np.arange(nl)[None, :, None]) & valid[:, None, :]
    cnt[:, :, 1:] = np.cumsum(oh, -1)
    a = np.clip(np.arange(R) - k, 0, R); b = np.clip(np.arange(R) + k + 1, 0, R)
    win = cnt[:, :, b] - cnt[:, :, a]                                   # (m, nl, R)
    return np.where(win.sum(1) > 0, win.argmax(1), lab)


def recolor_bundles(w, tau, img, stride=2, donors=0.1, max_dx=60.0, min_common=80, cdist=0.25, margin=0.1, smooth=12, min_ink=40, min_run=6, iso=2.0, debug=False):
    """w: window dict whose `prob` already holds the decision scores. Returns (window dict with re-dealt lo / hi, number of
    rows that changed owner). Only candidates with score >= donors take part.
    A member's identity colour is the median ink colour over the rows where it runs ALONE (no other member within `iso`
    cells) - where strands coincide the pixel on top belongs to anybody. A row is re-dealt when its colour is clearly
    (margin) closer to another member's identity colour than to its own; labels are smoothed along depth and carried
    through the stretches where the strands coincide."""
    sc = np.asarray(w["prob"], np.float32)
    act = np.flatnonzero(sc >= donors)
    if len(act) < 2 or not (sc[act] >= tau).any():
        return w, 0
    L = w["lo"][act].astype(np.float32); H = w["hi"][act].astype(np.float32); pres = L >= 0
    m, R = L.shape
    C = (L + H) / 2
    par = list(range(m))
    def find(a_):
        while par[a_] != a_:
            par[a_] = par[par[a_]]; a_ = par[a_]
        return a_
    xmed = np.array([np.median(C[i][pres[i]]) if pres[i].any() else -1e9 for i in range(m)])
    for i in range(m):
        for j in range(i + 1, m):
            if abs(xmed[i] - xmed[j]) * stride > 4 * max_dx:
                continue
            both = pres[i] & pres[j]
            if both.sum() < min_common:
                continue
            if np.median(np.abs(C[i][both] - C[j][both])) * stride <= max_dx:
                par[find(i)] = find(j)
    comp = {}
    for i in range(m):
        comp.setdefault(find(i), []).append(i)
    lo2 = w["lo"].copy(); hi2 = w["hi"].copy(); changed = 0
    for mem in comp.values():
        if len(mem) < 2 or not (sc[act[mem]] >= tau).any():
            continue
        mem = np.array(mem); k = len(mem)
        Lm = L[mem]; Hm = H[mem]; pm = pres[mem]
        col, ink = _ink_colours(img, C[mem], pm, stride)
        # rows where a member runs alone
        gap = np.maximum(0.0, np.maximum(Lm[:, None, :] - Hm[None, :, :], Lm[None, :, :] - Hm[:, None, :]))      # (k, k, R)
        close = (gap <= iso) & pm[:, None, :] & pm[None, :, :]
        close[np.arange(k), np.arange(k)] = False
        alone = pm & ink & ((Hm - Lm) <= 3)                                    # thin run on ink
        if iso >= 0:
            alone &= ~close.any(1)                                             # ... and nobody within `iso` cells (iso < 0: not required)
        has_id = alone.sum(1) >= min_ink
        if has_id.sum() < 2:
            continue
        ref = np.zeros((k, 3), np.float32)
        for i in np.flatnonzero(has_id):
            ref[i] = np.median(col[i][alone[i]], 0)
        dref = np.abs(ref[:, None, :] - ref[None, :, :]).max(-1)
        comp_ok = has_id[:, None] & has_id[None, :] & (dref >= cdist)            # pairs of members with clearly different identity colours
        if not comp_ok.any():
            continue
        d = np.abs(col[:, :, None, :] - ref[None, None, :, :]).max(-1)            # (k, R, k)
        own = d[np.arange(k), :, np.arange(k)]
        dd = np.where(comp_ok[:, None, :], d, np.inf)
        b_ = dd.argmin(-1); db = dd.min(-1)
        lab = np.where(alone & has_id[:, None] & (db + margin < own), b_, np.arange(k)[:, None]).astype(np.int64)
        lab = _mode_filter(lab, alone, smooth)
        for i in range(k):
            ch = np.flatnonzero(np.diff(np.r_[-1, lab[i], -1]) != 0)
            for a_, e_ in zip(ch[:-1], ch[1:]):
                if lab[i, a_] != i and (alone[i, a_:e_].sum() < min_run):
                    lab[i, a_:e_] = i
        lab = np.where(pm, lab, np.arange(k)[:, None])
        if debug:
            print("   component", (stride * xmed[mem]).astype(int).tolist(), "| identity rows", alone.sum(1).tolist(), "| re-labelled rows", (lab != np.arange(k)[:, None]).sum(1).tolist())
            print("   ref", (ref * 100).astype(int).tolist())
        if (lab == np.arange(k)[:, None]).all():
            continue
        newL = Lm.copy(); newH = Hm.copy()
        rows = np.flatnonzero((lab != np.arange(k)[:, None]).any(0))
        for r in rows:
            pr = np.flatnonzero(pm[:, r])
            owner = np.full(k, -1); taken = np.zeros(k, bool)
            for i in pr:                                                           # members that keep their own identity
                if lab[i, r] == i:
                    owner[i] = i; taken[i] = True
            mv = [i for i in pr if lab[i, r] != i]
            mv.sort(key=lambda i: d[i, r, lab[i, r]])
            for i in mv:                                                           # a moved row goes to its new identity if that one is free
                t = lab[i, r]
                if owner[t] < 0:
                    owner[t] = i; taken[i] = True
            for i in pr:                                                           # left-overs fall back to their own identity if it is free
                if not taken[i] and owner[i] < 0:
                    owner[i] = i; taken[i] = True
            for t in range(k):
                if owner[t] >= 0:
                    newL[t, r] = Lm[owner[t], r]; newH[t, r] = Hm[owner[t], r]
                elif pm[t, r]:
                    newL[t, r] = -1; newH[t, r] = -1
            ow = np.flatnonzero(owner >= 0)
            changed += int((owner[ow] != ow).sum())
        gi = act[mem]
        lo2[gi] = np.rint(newL).astype(lo2.dtype); hi2[gi] = np.rint(newH).astype(hi2.dtype)
    if changed == 0:
        return w, 0
    out = dict(w); out["lo"] = lo2; out["hi"] = hi2
    return out, changed


# ----------------------------------------------------------------------------------------------------------------------
# Ribbons: colour tracking.  An array-tool bundle is drawn as a ribbon of strands, one pixel-pure colour each, 1-2 px
# apart - below the resolution of the stride-2 masks. The annotation follows every colour; a mask follows "its" strand
# only roughly, drifts across the ribbon, or covers the whole ribbon (then the decoder sweeps it row by row).
# `track_ribbons`: every member of a bundle gets an identity colour (the modal colour under its mask) and its row
# intervals are replaced by the position of that colour inside the ribbon, read from the image at full resolution.
def _quant(c):
    return (c[..., 0].astype(np.int32) >> 5) * 64 + (c[..., 1].astype(np.int32) >> 5) * 8 + (c[..., 2].astype(np.int32) >> 5)


def track_ribbons(w, tau, img, stride=2, donors=0.1, max_dx=16.0, min_common=80, min_members=3, ctol=48, min_share=0.2, min_rows=30, half=40,
                  max_gap=24, max_run=10, sat_min=60, reach=3.0, debug=False):
    """w: window dict whose `prob` already holds the decision scores; img: (h, W, 3) uint8 of the window.
    Returns (window dict, number of (member, row) intervals that were moved)."""
    from scipy.optimize import linear_sum_assignment
    sc = np.asarray(w["prob"], np.float32)
    act = np.flatnonzero(sc >= donors)
    if len(act) < min_members or not (sc[act] >= tau).any():
        return w, 0
    L = w["lo"][act].astype(np.float32); H = w["hi"][act].astype(np.float32); pres = L >= 0
    m, R = L.shape
    h_img, W_img = img.shape[:2]
    R = min(R, h_img // stride)
    if R < 20:
        return w, 0
    L = L[:, :R]; H = H[:, :R]; pres = pres[:, :R]
    C = (L + H) / 2
    par = list(range(m))
    def find(a_):
        while par[a_] != a_:
            par[a_] = par[par[a_]]; a_ = par[a_]
        return a_
    xmed = np.array([np.median(C[i][pres[i]]) if pres[i].any() else -1e9 for i in range(m)])
    for i in range(m):
        for j in range(i + 1, m):
            if abs(xmed[i] - xmed[j]) * stride > 4 * max_dx:
                continue
            both = pres[i] & pres[j]
            if both.sum() < min_common:
                continue
            if np.median(np.abs(C[i][both] - C[j][both])) * stride <= max_dx:
                par[find(i)] = find(j)
    comp = {}
    for i in range(m):
        comp.setdefault(find(i), []).append(i)
    lo2 = w["lo"].copy(); hi2 = w["hi"].copy(); moved = 0
    rows_px = stride * np.arange(R)
    for mem in comp.values():
        if len(mem) < min_members or not (sc[act[mem]] >= tau).any():
            continue
        mem = np.array(mem); k = len(mem)
        Lm = L[mem]; Hm = H[mem]; pm = pres[mem]; Cm = C[mem]
        npres = pm.sum(0)
        if (npres >= 2).sum() < min_common:
            continue
        # ribbon: per row the x-range covered by the members (+2 cells), as a strip of the image around its centre line
        rl = np.where(pm, Lm, np.inf).min(0) - 2; rr = np.where(pm, Hm, -np.inf).max(0) + 2
        okr = npres >= 1
        cen = np.where(okr, (rl + rr) / 2, np.nan)
        if np.isnan(cen).all():
            continue
        idx = np.arange(R); good = ~np.isnan(cen)
        cen = np.interp(idx, idx[good], cen[good])
        x0 = np.clip(np.rint(stride * cen).astype(np.int64) - half, 0, max(0, W_img - 2 * half))        # left pixel of the strip per row
        Wm = min(2 * half, W_img)
        xi = x0[:, None] + np.arange(Wm)[None, :]                                                      # (R, Wm) pixel columns
        strip = np.stack([img[np.clip(rows_px + dy, 0, h_img - 1)[:, None], xi] for dy in range(stride)], 1)   # (R, stride, Wm, 3)
        inrib = (xi >= (stride * rl)[:, None]) & (xi <= (stride * rr + stride - 1)[:, None]) & okr[:, None]    # (R, Wm)
        # identity colours: modal quantised colour under every member's thin rows
        thin = pm & ((Hm - Lm) <= 3)
        cx = np.clip(np.floor(stride * np.where(pm, Cm, 0)).astype(np.int64), 0, W_img - 2)
        cols = []; keys = []
        for i in range(k):
            rr_ = np.flatnonzero(thin[i])
            if len(rr_) < min_rows:
                cols.append(None); keys.append(None); continue
            px = np.concatenate([img[np.clip(rows_px[rr_] + dy, 0, h_img - 1), np.clip(cx[i, rr_] + dx, 0, W_img - 1)] for dy in range(stride) for dx in (0, 1)])
            ink = px.min(-1) < 200
            px = px[ink]
            if len(px) < min_rows:
                cols.append(None); keys.append(None); continue
            q = _quant(px); u, cnt = np.unique(q, return_counts=True)
            cols.append((px, q)); keys.append(dict(zip(u.tolist(), (cnt / (stride * 2 * len(rr_))).tolist())))
        bins = sorted({b for kd in keys if kd for b, s_ in kd.items() if s_ >= 0.5 * min_share})
        if len(bins) < 2:
            continue
        cost = np.zeros((k, len(bins)))
        for i, kd in enumerate(keys):
            if kd:
                for j, b in enumerate(bins):
                    cost[i, j] = kd.get(b, 0.0)
        ri, cj = linear_sum_assignment(-cost)
        ident = {}
        for i, j in zip(ri, cj):
            if cost[i, j] >= min_share:
                px, q = cols[i]
                cq = np.median(px[q == bins[j]], 0).astype(np.int16)
                if int(cq.max()) - int(cq.min()) >= sat_min:              # a saturated colour only: black / grey is also grid, text, any other curve
                    ident[i] = cq
        if len(ident) < 1:
            continue
        if debug:
            print("   ribbon at x", (stride * xmed[mem]).astype(int).tolist(), "| identities", {int(i): v.tolist() for i, v in ident.items()})
        newL = Lm.copy(); newH = Hm.copy()
        for i, q in ident.items():
            mt_ = (np.abs(strip.astype(np.int16) - q[None, None, None, :]).max(-1) <= ctol).any(1) & inrib          # (R, Wm)
            if reach is not None:                                                # only pixels within `reach` cells of the member's own run
                mt_ &= (xi >= (stride * (np.where(pm[i], Lm[i], np.inf) - reach))[:, None]) & (xi <= (stride * (np.where(pm[i], Hm[i], -np.inf) + reach) + stride - 1)[:, None])
            anyr = mt_.any(1)
            if anyr.sum() < min_rows:
                continue
            # per row: the run of matching pixels nearest to the member's own centre
            cpx = stride * np.where(pm[i], Cm[i], np.nan) + 0.5
            if np.isnan(cpx).all():
                continue
            gg = ~np.isnan(cpx); cpx = np.interp(idx, idx[gg], cpx[gg])
            dist = np.abs(xi - cpx[:, None]) + np.where(mt_, 0.0, 1e6)
            j0 = dist.argmin(1)
            rid = np.cumsum(~mt_, 1)
            same = mt_ & (rid == rid[idx, j0][:, None])
            a_ = same.argmax(1); b_ = Wm - 1 - same[:, ::-1].argmax(1)
            xa = (x0 + a_).astype(np.float64); xb = (x0 + b_).astype(np.float64)
            ok = anyr & ((xb - xa) <= max_run)                                   # a longer run is a grid line / another object of that colour
            if ok.sum() < min_rows:
                continue
            # rows without the colour (hidden under other strands): interpolate over short gaps, otherwise keep the mask's interval
            gi_ = idx[ok]
            prev = np.maximum.accumulate(np.where(ok, idx, -10**6)); nxt = np.minimum.accumulate(np.where(ok, idx, 10**6)[::-1])[::-1]
            fill = ~ok & ((nxt - prev) <= max_gap) & (prev >= 0) & (nxt < R)
            xa_f = np.interp(idx, gi_, xa[ok]); xb_f = np.interp(idx, gi_, xb[ok])
            use = (ok | fill) & pm[i]
            nl = np.floor(xa_f / stride); nh = np.floor(xb_f / stride)
            ch = use & ((np.abs(nl - Lm[i]) > 0) | (np.abs(nh - Hm[i]) > 0))
            newL[i] = np.where(use, nl, Lm[i]); newH[i] = np.where(use, nh, Hm[i])
            moved += int(ch.sum())
        gi = act[mem]
        lo2[gi, :R] = np.rint(newL).astype(lo2.dtype); hi2[gi, :R] = np.rint(newH).astype(hi2.dtype)
    if moved == 0:
        return w, 0
    out = dict(w); out["lo"] = lo2; out["hi"] = hi2
    return out, moved


def sort_bundles(w, tau, img=None, stride=2, donors=0.1, max_dx=16.0, min_common=80, min_members=3, thin=None, no_sort=False, debug=False):
    """Identity-free alternative for ribbons: inside a tight bundle the members' intervals of every row are sorted by
    position and dealt to the members in their overall left-to-right order, so that no member drifts across the ribbon.
    `thin`: runs wider than this many cells are first reduced to their centre (a run that covers several strands)."""
    sc = np.asarray(w["prob"], np.float32)
    act = np.flatnonzero(sc >= donors)
    if len(act) < min_members or not (sc[act] >= tau).any():
        return w, 0
    L = w["lo"][act].astype(np.float32); H = w["hi"][act].astype(np.float32); pres = L >= 0
    m, R = L.shape
    C = (L + H) / 2
    par = list(range(m))
    def find(a_):
        while par[a_] != a_:
            par[a_] = par[par[a_]]; a_ = par[a_]
        return a_
    xmed = np.array([np.median(C[i][pres[i]]) if pres[i].any() else -1e9 for i in range(m)])
    for i in range(m):
        for j in range(i + 1, m):
            if abs(xmed[i] - xmed[j]) * stride > 4 * max_dx:
                continue
            both = pres[i] & pres[j]
            if both.sum() < min_common:
                continue
            if np.median(np.abs(C[i][both] - C[j][both])) * stride <= max_dx:
                par[find(i)] = find(j)
    comp = {}
    for i in range(m):
        comp.setdefault(find(i), []).append(i)
    lo2 = w["lo"].copy(); hi2 = w["hi"].copy(); moved = 0
    for mem in comp.values():
        if len(mem) < min_members or not (sc[act[mem]] >= tau).any():
            continue
        mem = np.array(mem); k = len(mem)
        Lm = L[mem].copy(); Hm = H[mem].copy(); pm = pres[mem]
        if thin is not None:
            wide = pm & ((Hm - Lm) > thin)
            cc = np.floor((Lm + Hm) / 2)
            Lm = np.where(wide, cc, Lm); Hm = np.where(wide, cc, Hm)
        if no_sort:                                                     # thinning only
            gi = act[mem]
            moved += int((pm & ((Lm != L[mem]) | (Hm != H[mem]))).sum())
            lo2[gi] = np.rint(np.where(pm, Lm, -1)).astype(lo2.dtype); hi2[gi] = np.rint(np.where(pm, Hm, -1)).astype(hi2.dtype)
            continue
        Cm = (Lm + Hm) / 2
        # overall order: mean rank of a member among the members present in the same row
        Cs = np.where(pm, Cm, np.inf)
        rk = np.argsort(np.argsort(Cs, 0, kind="stable"), 0).astype(np.float32)
        full = pm.sum(0) >= max(2, int(0.6 * k))
        if full.sum() < 20:
            continue
        rel = np.where(pm & full[None, :], rk / np.maximum(1, pm.sum(0)[None, :] - 1), np.nan)
        with np.errstate(all="ignore"):
            g = np.nanmean(rel, 1)
        g = np.where(np.isnan(g), 0.5, g)
        order = np.argsort(g, kind="stable")                            # members from left to right
        Lo = Lm[order]; Ho = Hm[order]; po = pm[order]; Co = np.where(po, (Lo + Ho) / 2, np.inf)
        srt = np.argsort(Co, 0, kind="stable")                          # (k, R): per row the members sorted by position (absent last)
        slot = np.cumsum(po, 0) - 1                                     # for a present member (in overall order): its rank among the present ones
        src = np.take_along_axis(srt, np.clip(slot, 0, k - 1), 0)        # which member's interval it receives
        nL = np.where(po, np.take_along_axis(Lo, src, 0), -1); nH = np.where(po, np.take_along_axis(Ho, src, 0), -1)
        moved += int((po & (src != np.arange(k)[:, None])).sum())
        gi = act[mem][order]
        lo2[gi] = np.rint(nL).astype(lo2.dtype); hi2[gi] = np.rint(nH).astype(hi2.dtype)
    if moved == 0 and thin is None:
        return w, 0
    out = dict(w); out["lo"] = lo2; out["hi"] = hi2
    return out, moved


# ----------------------------------------------------------------------------------------------------------------------
# Section seams.  A scan often holds several log sections one below the other (main pass, repeat pass, another scale);
# a thick frame line separates them and the curves above and below are different curves, annotated separately. A mask
# that runs through the seam merges two annotated curves into one prediction (the pair keeps one, the other is missed).
def split_at_rows(w, cuts, stride=2, min_rows=8, margin=1, tau=0.0):
    """cuts: list of (y, x0, x1) in image pixels (x0/x1 None: whole width). Every candidate with score >= tau that has
    at least `min_rows` rows on both sides of a cut row inside this window, and whose x-range at the cut overlaps
    [x0, x1], is split into two candidates. Returns (window dict, number of splits)."""
    n = len(w["prob"])
    if n == 0 or not cuts:
        return w, 0
    lo, hi = w["lo"], w["hi"]
    R = lo.shape[1]
    cs = []
    for (y, x0, x1) in cuts:
        c = int(round((y - w["ya"]) / stride))
        if 2 <= c <= R - 2:
            cs.append((c, x0, x1))
    if not cs:
        return w, 0
    cs.sort()
    keys = [k for k in w if isinstance(w[k], np.ndarray) and len(w[k]) == n and k not in ("lo", "hi", "zcol")]
    new_lo, new_hi, idx = [], [], []
    n_split = 0
    for k in range(n):
        ok = lo[k] >= 0
        if w["prob"][k] < tau or ok.sum() < 2 * min_rows:
            new_lo.append(lo[k]); new_hi.append(hi[k]); idx.append(k); continue
        mine = []
        for c, x0, x1 in cs:
            if ok[:c].sum() < min_rows or ok[c:].sum() < min_rows:
                continue
            if x0 is not None:                               # x-range of the candidate around the cut
                near = np.flatnonzero(ok[max(0, c - 40): c + 40]) + max(0, c - 40)
                if len(near) == 0:
                    continue
                xa = stride * float(lo[k][near].min()); xb = stride * float(hi[k][near].max()) + stride - 1
                if xb < x0 or xa > x1:
                    continue
            mine.append(c)
        if not mine:
            new_lo.append(lo[k]); new_hi.append(hi[k]); idx.append(k); continue
        a = 0; segs = []
        for c in mine + [R]:
            rows = np.zeros(R, bool); rows[a:max(a, c - margin)] = True
            rows &= ok
            if rows.sum() >= min_rows:
                segs.append(rows)
            a = c + margin
        if len(segs) <= 1:
            new_lo.append(lo[k]); new_hi.append(hi[k]); idx.append(k); continue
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
