"""Training / validation data: crops of the scans with every annotated curve as per-row intervals.

A sample is a full-width (or x-cropped when the scan is wider than the bucket) window of `crop_h` rows:
    img   uint8 (H, W, 3)          white padded
    lohi  float32 (K, H, 2)        per-row x-interval of each annotated curve inside the crop (lo>hi = absent)
    zone  float32 (Z, 4)           zone rectangles in crop coordinates [x0, y0, x1, y1]
Curves are rasterised on the GPU from `lohi` (see lib/targets.py), so workers ship a few hundred kB per sample.
"""
import os, json, math
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader, Sampler
from . import store, imio, geom

ANN = "/workspace/rogii/work/ann"
MODE_NAMES = {"1_bool_MINISBLACK": "bw", "1_uint8_MINISBLACK": "gray", "1_uint8_PALETTE": "pal", "3_uint8_RGB": "rgb", "4_uint8_RGB": "rgba"}
TEST_MODE_P = {"bw": 0.192, "gray": 0.004, "pal": 0.184, "rgb": 0.569, "rgba": 0.051}
BUCKETS = (704, 896, 1024, 1152, 1280, 1472, 1728, 2048)


def wells_table():
    w = pd.read_parquet(f"{ANN}/wells.parquet")
    w["mode"] = (w.C.astype(str) + "_" + w.dtype + "_" + w.photo).map(MODE_NAMES)
    return w


def fold_of(ids, n=2, salt="xfit"):
    """Deterministic fold of a well for the cross-fitted first stage: a hash of the well id (independent of any table)."""
    import hashlib
    return np.array([int(hashlib.md5((salt + str(i)).encode()).hexdigest()[:8], 16) % n for i in ids], dtype=np.int64)


def test_table():
    t = pd.read_parquet(f"{ANN}/test_wells.parquet")
    t["mode"] = (t.C.astype(str) + "_" + t.dtype + "_" + t.photo).map(MODE_NAMES)
    return t


def bucket_of(W, buckets=BUCKETS):
    for b in buckets:
        if W <= b:
            return b
    return buckets[-1]


class _Cache:
    """Tiny per-process LRU for open stores / parsed annotations."""

    def __init__(self, n):
        self.n, self.d = n, {}

    def get(self, key, make):
        v = self.d.get(key)
        if v is None:
            if len(self.d) >= self.n:
                k0 = next(iter(self.d)); v0 = self.d.pop(k0)
                if hasattr(v0, "close"):
                    v0.close()
            v = make(key); self.d[key] = v
        else:
            self.d[key] = self.d.pop(key)
        return v


class Ann:
    """Annotation of one well prepared for fast cropping."""

    def __init__(self, wid, root=None):
        # root: folder of pseudo-annotations for this well (self-training). It must be explicit: a held-out well that is
        # pseudo-labelled also has a real annotation on disk, which must not leak into training.
        self.curves, self.zone = imio.load_ann(wid, root) if root else imio.load_ann(wid)
        self.zone = np.asarray(self.zone, np.float32).reshape(-1, 4)
        self.y0 = np.array([min(a[0, 1] for a in c) if c else 1e9 for c in self.curves], np.float64)
        self.y1 = np.array([max(a[-1, 1] for a in c) if c else -1e9 for c in self.curves], np.float64)

    def crop(self, y0, y1, x0, x1, min_rows=4, scale=1.0, out_hw=None):
        """Curves that have at least `min_rows` rows inside [y0,y1) x [x0,x1): (K, H, 2) lo/hi in crop coordinates.
        With scale != 1 the source window [y0,y1) x [x0,x1) is mapped to an output of out_hw = (H, W) pixels
        (pixel centres: u' = (u + 0.5) * scale - 0.5, the convention of cv2.resize)."""
        if scale == 1.0:
            H, Wd = y1 - y0, x1 - x0
        else:
            H, Wd = out_hw
        out = []; ids = []
        for k in np.flatnonzero((self.y1 >= y0 - 2) & (self.y0 < y1 + 2)):
            if scale == 1.0:
                lo, hi = geom.curve_rows(self.curves[k], y0, y1)
                lo = lo - x0; hi = hi - x0
            else:
                parts = []
                for a in self.curves[k]:
                    if len(a) < 2 or a[-1, 1] < y0 - 2 or a[0, 1] > y1 + 2:
                        continue
                    i0 = max(0, np.searchsorted(a[:, 1], y0 - 2, "left") - 1); i1 = min(len(a), np.searchsorted(a[:, 1], y1 + 2, "right") + 1)
                    b = a[i0:i1].astype(np.float64)
                    parts.append(np.column_stack([(b[:, 0] - x0 + 0.5) * scale - 0.5, (b[:, 1] - y0 + 0.5) * scale - 0.5]))
                lo, hi = geom.curve_rows(parts, 0, H)
            ok = hi >= lo
            if ok.sum() < min_rows:
                continue
            vis = ok & (hi >= 0) & (lo <= (Wd - 1))
            if vis.sum() < min_rows:
                continue
            lo[~ok] = geom.INF; hi[~ok] = -geom.INF
            out.append(np.stack([lo, hi], 1)); ids.append(k)
        K = len(out)
        lohi = np.stack(out) if K else np.zeros((0, H, 2), np.float32)
        # start / end points of the annotated curves that fall inside the crop (where an annotation begins or stops:
        # log sections, pages, the end of a curve) - target of the end-point head
        ends = []
        for k in ids:
            c = self.curves[k]
            if not c:
                continue
            for pt in (c[0][0], c[-1][-1]):
                ex = (float(pt[0]) - x0 + 0.5) * scale - 0.5 if scale != 1.0 else float(pt[0]) - x0
                ey = (float(pt[1]) - y0 + 0.5) * scale - 0.5 if scale != 1.0 else float(pt[1]) - y0
                if 2 <= ey <= H - 3 and 0 <= ex <= Wd - 1:              # an end at the crop border is not an end
                    ends.append((ex, ey))
        self._last_ends = np.asarray(ends, np.float32).reshape(-1, 2)
        z = self.zone.copy()
        z[:, [0, 2]] -= x0; z[:, [1, 3]] -= y0
        if scale != 1.0:
            z = (z + 0.5) * scale - 0.5
        keep = (z[:, 3] > 0) & (z[:, 1] < H) & (z[:, 2] > 0) & (z[:, 0] < Wd)
        return lohi.astype(np.float32), z[keep], np.asarray(ids, np.int64)


class CropData(Dataset):
    """Random training crops. Items are requested as (well_index, crop_w, seed) by BucketSampler."""

    def __init__(self, wells, crop_h=1024, cache=48, max_k=64, scale=None, p_scale=0.5):
        self.w = wells.reset_index(drop=True)
        self.crop_h, self.max_k = crop_h, max_k
        self.scale, self.p_scale = scale, p_scale          # scale = (lo, hi) or None
        self._stores = None; self._anns = None; self._ncache = cache
        self._root = {}
        if "ann_root" in self.w.columns:
            self._root = {i: r for i, r in zip(self.w.id, self.w.ann_root) if isinstance(r, str) and r}

    def _init(self):
        if self._stores is None:
            self._stores = _Cache(self._ncache); self._anns = _Cache(self._ncache)

    def __len__(self):
        return len(self.w)

    def __getitem__(self, item):
        i, Wc, seed = item
        self._init()
        r = self.w.iloc[i]
        rng = np.random.default_rng(seed)
        st = self._stores.get(r.id, store.open_store)
        ann = self._anns.get(r.id, lambda wid: Ann(wid, self._root.get(wid)))
        H, W, Hc = st.H, st.W, self.crop_h
        sc = 1.0
        if self.scale is not None and rng.random() < self.p_scale:
            hi_s = min(self.scale[1], Wc / W) if W <= Wc else self.scale[1]      # the scaled scan must still fit the bucket
            if hi_s > self.scale[0]:
                sc = float(rng.uniform(self.scale[0], hi_s))
        Hs = int(round(Hc / sc)); Ws = int(np.ceil(Wc / sc))                     # source window
        za, zb = float(ann.zone[:, 1].min()), float(ann.zone[:, 3].max())
        lo_y = max(0, int(za) - Hs // 2); hi_y = min(max(0, H - Hs), int(zb) - Hs // 2)
        y0 = int(rng.integers(lo_y, max(lo_y, hi_y) + 1)) if H > Hs else 0
        if W > Ws:                                       # wider than the bucket: an x-window that keeps a zone rectangle
            z = ann.zone[rng.integers(len(ann.zone))]
            cx = float(rng.uniform(z[0], z[2]))
            x0 = int(np.clip(cx - Ws / 2 + rng.uniform(-Ws / 4, Ws / 4), 0, W - Ws))
        else:
            x0 = 0
        if sc == 1.0:
            img = st.crop(y0, y0 + Hc, x0, x0 + Wc)
            lohi, zone, ids = ann.crop(y0, y0 + Hc, x0, x0 + Wc)
        else:
            import cv2
            src = st.crop(y0, y0 + Hs, x0, x0 + Ws)
            img = cv2.resize(src, (Wc, Hc), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            if r["mode"] == "bw":                        # a 1-bit scan stays 1-bit at any resolution
                img = np.where(img < 180, 0, 255).astype(np.uint8)
            sx = Wc / Ws; sy = Hc / Hs                   # the realised scale (rounding of the source window)
            lohi, zone, ids = ann.crop(y0, y0 + Hs, x0, x0 + Ws, scale=(sx + sy) / 2, out_hw=(Hc, Wc))
        ends = ann._last_ends.copy()
        if len(lohi) > self.max_k:
            sel = np.sort(rng.permutation(len(lohi))[: self.max_k]); lohi = lohi[sel]; ids = ids[sel]
        return dict(img=torch.from_numpy(img), lohi=torch.from_numpy(lohi), zone=torch.from_numpy(zone), ends=torch.from_numpy(ends),
                    meta=(r.id, y0, x0, H, W))


class BucketSampler(Sampler):
    """Infinite batches of (well, crop_w, seed): wells drawn with given weights, grouped by width bucket, batch size chosen
    so that every batch holds about `px_budget` pixels."""

    def __init__(self, wells, crop_h, px_budget, weights=None, seed=0, steps=1000, buckets=BUCKETS, max_bs=16):
        self.W = wells.W.values
        self.b = np.array([bucket_of(x, buckets) for x in self.W])
        self.weights = np.ones(len(wells)) if weights is None else np.asarray(weights, float)
        self.crop_h, self.px, self.seed, self.steps, self.max_bs = crop_h, px_budget, seed, steps, max_bs
        self.groups = {b: np.flatnonzero(self.b == b) for b in np.unique(self.b)}
        self.gw = {b: self.weights[ix].sum() for b, ix in self.groups.items()}
        self.epoch = 0

    def __len__(self):
        return self.steps

    def bs_of(self, b):
        return int(max(1, min(self.max_bs, self.px // (self.crop_h * b))))

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000003 * self.epoch); self.epoch += 1
        bs_keys = sorted(self.groups)
        # a bucket is drawn in proportion to (weight mass / batch size) so that every well keeps its sampling weight
        p = np.array([self.gw[b] / self.bs_of(b) for b in bs_keys]); p /= p.sum()
        for _ in range(self.steps):
            b = bs_keys[rng.choice(len(bs_keys), p=p)]
            ix = self.groups[b]; pw = self.weights[ix] / self.weights[ix].sum()
            sel = rng.choice(ix, size=self.bs_of(b), p=pw, replace=len(ix) < self.bs_of(b))
            yield [(int(i), int(b), int(rng.integers(1 << 62))) for i in sel]


def collate(batch):
    B = len(batch)
    H, W = batch[0]["img"].shape[:2]
    K = max(1, max(len(b["lohi"]) for b in batch)); Z = max(1, max(len(b["zone"]) for b in batch))
    img = torch.stack([b["img"] for b in batch])
    lohi = torch.empty(B, K, H, 2); lohi[..., 0] = float(geom.INF); lohi[..., 1] = -float(geom.INF)
    zone = torch.zeros(B, Z, 4); nk = torch.zeros(B, dtype=torch.long); nz = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["lohi"]); z = len(b["zone"])
        if k: lohi[i, :k] = b["lohi"]
        if z: zone[i, :z] = b["zone"]
        nk[i] = k; nz[i] = z
    E = max(1, max(len(b["ends"]) for b in batch))
    ends = torch.full((B, E, 2), -1e6); ne = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        e = len(b["ends"])
        if e: ends[i, :e] = b["ends"]
        ne[i] = e
    return dict(img=img, lohi=lohi, zone=zone, nk=nk, nz=nz, ends=ends, ne=ne, meta=[b["meta"] for b in batch])


def mode_weights(wells, blend=0.7):
    """Sampling weights that move the image-mode mix of train towards the test mix (blend=1: exactly the test mix)."""
    p_train = wells["mode"].value_counts(normalize=True).to_dict()
    w = np.array([(1 - blend) + blend * TEST_MODE_P.get(m, 0.0) / p_train[m] for m in wells["mode"]])
    return w / w.mean()


FAM_BINS = (-1, 4, 19, 99, 10**9)


def fam_weights(wells, blend=0.7):
    """Sampling weights that move the TEMPLATE-FAMILIARITY mix of train towards the test mix, inside every image mode.
    Familiarity of a well = number of (other) training wells with the same (width, mode). The test set holds 30 % of
    wells with fewer than 20 such training wells, the training set ~17 %; on those wells the pipeline scores 0.84
    against 0.92. Returns one weight per row of `wells` (mean 1)."""
    from collections import Counter
    c = Counter(zip(wells.W.values, wells["mode"].values))
    n_tr = np.array([c[(a, b)] - 1 for a, b in zip(wells.W.values, wells["mode"].values)])
    t = test_table()
    n_te = np.array([c.get((a, b), 0) for a, b in zip(t.W.values, t["mode"].values)])
    b_tr = np.digitize(n_tr, FAM_BINS[1:-1], right=True); b_te = np.digitize(n_te, FAM_BINS[1:-1], right=True)
    w = np.ones(len(wells))
    for m in np.unique(wells["mode"].values):
        mt = wells["mode"].values == m; me = t["mode"].values == m
        if me.sum() < 20:
            continue
        for b in range(len(FAM_BINS) - 1):
            ptr = (b_tr[mt] == b).mean(); pte = (b_te[me] == b).mean()
            if ptr > 0:
                w[mt & (b_tr == b)] = (1 - blend) + blend * min(4.0, pte / ptr)
    return w / w.mean()


def make_loader(wells, crop_h, px_budget, steps, workers=8, seed=0, blend=0.7, max_bs=16, pin=False, scale=None, p_scale=0.5, fam_blend=0.0,
                boost=None, mode_boost=None):
    """pin=True only when the consumer is a CUDA job: pinning memory opens a CUDA context in the calling process.
    boost = {part: factor}: wells of that part are drawn `factor` times as often (labelled wells that join late)."""
    ds = CropData(wells, crop_h, scale=scale, p_scale=p_scale)
    wts = mode_weights(wells, blend)
    if fam_blend and fam_blend > 0:
        wts = wts * fam_weights(wells, fam_blend); wts = wts / wts.mean()
    if boost:
        wts = np.asarray(wts, float) * wells.part.map(lambda q: float(boost.get(q, 1.0))).values; wts = wts / wts.mean()
    if mode_boost:                                       # 12-11: mode specialist - wells of a mode drawn `factor` times as often
        wts = np.asarray(wts, float) * wells["mode"].map(lambda m: float(mode_boost.get(m, 1.0))).values; wts = wts / wts.mean()
    sampler = BucketSampler(wells, crop_h, px_budget, weights=wts, seed=seed, steps=steps, max_bs=max_bs)
    return DataLoader(ds, batch_sampler=sampler, num_workers=workers, collate_fn=collate, pin_memory=pin,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
                      worker_init_fn=_worker_init)


def _worker_init(_):
    import cv2
    cv2.setNumThreads(1); torch.set_num_threads(1)


# ---------------------------------------------------------------------------------------------------------------------
# Ribbon specialist: crops around a bundle of curves, zoomed sideways so that one strand is several mask cells wide
RIBBON_BUCKETS = (288, 480, 672, 864, 1056)            # zoomed crop widths (multiples of 96 = 32 * zoom 3)


class RibbonData(Dataset):
    """table: id, ya (start of the 1600-row window), x0, x1 (ribbon extent incl. margin, scan px), W (zoomed width, for
    the bucket). Items are (index, crop_w, seed). The crop is `crop_w / zoom` scan pixels wide, centred on the ribbon
    (+- jitter), repeated `zoom` times sideways; annotations are transformed accordingly (rows unchanged)."""

    def __init__(self, table, crop_h=1024, zoom=3, cache=48, max_k=64, jitter=16, colors=None, p_color=0.0, p_empty=0.15, min_share=0.45, hl_dim=0.0):
        """colors: table (id, ya, k, code, share) = exact ink colour of every annotated curve of a window (code = r*65536 + g*256 + b).
        With probability p_color a crop drawn in a few exact colours is shown ONE COLOUR at a time: only the pixels of
        that colour stay, the targets are the strands of that colour (p_empty: a colour that no strand has -> no target)."""
        self.w = table.reset_index(drop=True)
        self.crop_h, self.zoom, self.max_k, self.jitter = crop_h, int(zoom), max_k, jitter
        self._stores = None; self._anns = None; self._ncache = cache
        self.p_color, self.p_empty, self.min_share = float(p_color), float(p_empty), float(min_share)
        self.hl_dim = float(hl_dim)        # > 0: "highlight" rendering - the other ink stays visible at this strength (context) instead of being erased
        # pseudo-annotated (test) wells: the annotation comes from an explicit folder, never from the real one
        self._root = {i: r for i, r in zip(self.w.id, self.w.ann_root) if isinstance(r, str) and r} if "ann_root" in self.w.columns else {}
        self.colors = None
        if colors is not None and self.p_color > 0:
            keep = colors[colors.id.isin(set(self.w.id))]
            self.colors = {key: dict(zip(g.k.values.tolist(), zip(g.code.values.tolist(), g.share.values.tolist(), g.code2.values.tolist())))
                           for key, g in keep.groupby(["id", "ya"])}

    def _init(self):
        if self._stores is None:
            self._stores = _Cache(self._ncache); self._anns = _Cache(self._ncache)

    def __len__(self):
        return len(self.w)

    def __getitem__(self, item):
        i, Wc, seed = item
        self._init()
        r = self.w.iloc[i]
        rng = np.random.default_rng(seed)
        st = self._stores.get(r.id, store.open_store)
        ann = self._anns.get(r.id, lambda wid: Ann(wid, self._root.get(wid)))
        H, W, Hc, Z = st.H, st.W, self.crop_h, self.zoom
        Ws = int(Wc) // Z
        cx = (float(r.x0) + float(r.x1)) / 2 + float(rng.uniform(-self.jitter, self.jitter))
        x0 = int(round(cx - Ws / 2))
        y_lo = int(r.ya) - Hc // 4; y_hi = int(r.ya) + 1600 - Hc + Hc // 4
        y0 = int(np.clip(int(rng.integers(y_lo, max(y_lo, y_hi) + 1)), 0, max(0, H - Hc)))
        img0 = st.crop(y0, y0 + Hc, x0, x0 + Ws)
        lohi, zone, ids = ann.crop(y0, y0 + Hc, x0, x0 + Ws)
        ends = ann._last_ends.copy()
        if self.colors is not None and rng.random() < self.p_color:
            cmap = self.colors.get((r.id, int(r.ya)))
            if cmap is not None and len(ids):
                sc = [cmap.get(int(k), (-1, 0.0, -1)) for k in ids]
                # a colour can be shown alone when no strand of UNCLEAR colour could be drawn in it (its two most frequent colours)
                bad = {c for c, sh, c2 in sc if sh < self.min_share} | {c2 for c, sh, c2 in sc if sh < self.min_share}
                clear = sorted({c for c, sh, c2 in sc if sh >= self.min_share and c >= 0} - bad)
                if True:
                    a = img0.astype(np.int32); code = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
                    inkc = code[a.min(-1) < 235]
                    u, n = np.unique(inkc, return_counts=True) if len(inkc) else (np.zeros(0, np.int64), np.zeros(0, np.int64))
                    o = np.argsort(-n); cs = np.cumsum(n[o]) / max(1, n.sum())
                    if len(u) and int(np.searchsorted(cs, 0.98) + 1) <= 20:           # drawn in a few exact colours
                        have = clear; other = [int(c) for c, k in zip(u[o][:10], n[o][:10]) if k >= 150 and int(c) not in have and int(c) not in bad]
                        col = None
                        if other and (rng.random() < self.p_empty or not have):
                            col = int(other[int(rng.integers(len(other)))]) if (have or rng.random() < self.p_empty) else None
                        elif have:
                            col = int(have[int(rng.integers(len(have)))])
                    else:
                        col = None
                    if col is not None:
                        rest = 255 if self.hl_dim <= 0 else (255.0 - self.hl_dim * (255.0 - img0.astype(np.float32))).astype(np.uint8)
                        img0 = np.where((code == col)[..., None], img0, rest).astype(np.uint8)
                        sel = np.asarray([j for j, (c, sh, c2) in enumerate(sc) if c == col and sh >= self.min_share], np.int64)
                        ee = []
                        for k in ids[sel]:
                            cv = ann.curves[int(k)]
                            if not cv:
                                continue
                            for pt in (cv[0][0], cv[-1][-1]):
                                ex = float(pt[0]) - x0; ey = float(pt[1]) - y0
                                if 2 <= ey <= Hc - 3 and 0 <= ex <= Ws - 1:
                                    ee.append((ex, ey))
                        lohi = lohi[sel]; ids = ids[sel]; ends = np.asarray(ee, np.float32).reshape(-1, 2)
        img = np.repeat(img0, Z, axis=1)
        lohi = lohi.copy(); ok = lohi[..., 1] >= lohi[..., 0]
        lohi[..., 0] = np.where(ok, lohi[..., 0] * Z, lohi[..., 0]); lohi[..., 1] = np.where(ok, lohi[..., 1] * Z + (Z - 1), lohi[..., 1])
        zone = zone.astype(np.float32).copy(); zone[:, 0] = zone[:, 0] * Z; zone[:, 2] = zone[:, 2] * Z + (Z - 1)
        if len(ends):
            ends[:, 0] = ends[:, 0] * Z + (Z - 1) / 2
        if len(lohi) > self.max_k:
            sel = np.sort(rng.permutation(len(lohi))[: self.max_k]); lohi = lohi[sel]; ids = ids[sel]
        return dict(img=torch.from_numpy(np.ascontiguousarray(img)), lohi=torch.from_numpy(lohi), zone=torch.from_numpy(zone), ends=torch.from_numpy(ends),
                    meta=(r.id, y0, x0, H, W))


def ribbon_buckets(zoom):
    """Zoomed crop widths for a sideways zoom: scan widths 96, 160, 224, 288, 352 px times the zoom (all multiples of 32)."""
    return tuple(b // 3 * int(zoom) for b in RIBBON_BUCKETS)


def ribbon_table(table, zoom):
    t = table.reset_index(drop=True).copy(); t["W"] = int(zoom) * (t.x1 - t.x0)      # the sampler picks the bucket from W
    return t


def make_ribbon_loader(table, crop_h, px_budget, steps, workers=8, seed=0, max_bs=16, pin=False, zoom=3, colors=None, p_color=0.0, p_empty=0.15,
                       min_share=0.45, hl_dim=0.0):
    table = ribbon_table(table, zoom)
    ds = RibbonData(table, crop_h, zoom=zoom, colors=colors, p_color=p_color, p_empty=p_empty, min_share=min_share, hl_dim=hl_dim)
    sampler = BucketSampler(table, crop_h, px_budget, weights=None, seed=seed, steps=steps, buckets=ribbon_buckets(zoom), max_bs=max_bs)
    return DataLoader(ds, batch_sampler=sampler, num_workers=workers, collate_fn=collate, pin_memory=pin,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None, worker_init_fn=_worker_init)
