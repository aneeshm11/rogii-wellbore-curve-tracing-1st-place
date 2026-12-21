"""Curve geometry: annotated polylines <-> per-row intervals (the natural form of a curve x(y)).

A curve is a function x(y). For an integer row r the curve covers the x-interval swept between y = r-0.5 and
y = r+0.5:  lo[r] <= x <= hi[r].  Rows where the curve is absent hold lo = +inf, hi = -inf.
`rows_of_curve` turns annotation parts into (lo, hi) for a row range; `runs_to_polyline` is the inverse used on
predictions.
"""
import numpy as np

INF = np.float32(1e9)


def part_rows(a, y0, y1):
    """One part (n,2) [x,y] with non-decreasing y -> (lo, hi) float32 arrays of length y1-y0 (rows y0..y1-1)."""
    H = y1 - y0
    lo = np.full(H, INF, np.float32); hi = np.full(H, -INF, np.float32)
    if len(a) < 2:
        return lo, hi
    ys = a[:, 1].astype(np.float64); xs = a[:, 0].astype(np.float64)
    ya, yb = ys[0], ys[-1]
    r0 = max(y0, int(np.ceil(ya - 0.5))); r1 = min(y1 - 1, int(np.floor(yb + 0.5)))
    if r1 < r0:
        return lo, hi
    r = np.arange(r0, r1 + 1, dtype=np.float64)
    # x at the two row borders (clamped to the part): np.interp needs increasing ys; equal ys (horizontal steps) are
    # handled by the vertex pass below
    xa = np.interp(np.clip(r - 0.5, ya, yb), ys, xs)
    xb = np.interp(np.clip(r + 0.5, ya, yb), ys, xs)
    l = np.minimum(xa, xb); h = np.maximum(xa, xb)
    # vertices inside the row band extend the interval (spike apexes, horizontal steps)
    i0 = np.searchsorted(ys, r0 - 0.5, "left"); i1 = np.searchsorted(ys, r1 + 0.5, "right")
    if i1 > i0:
        vr = np.clip(np.floor(ys[i0:i1] + 0.5).astype(np.int64), r0, r1) - r0
        np.minimum.at(l, vr, xs[i0:i1]); np.maximum.at(h, vr, xs[i0:i1])
    lo[r0 - y0: r1 - y0 + 1] = l; hi[r0 - y0: r1 - y0 + 1] = h
    return lo, hi


def curve_rows(parts, y0, y1):
    """All parts of a curve -> (lo, hi) for rows y0..y1-1 (union of the parts; parts do not overlap in y)."""
    H = y1 - y0
    lo = np.full(H, INF, np.float32); hi = np.full(H, -INF, np.float32)
    for a in parts:
        if len(a) < 2 or a[-1, 1] < y0 - 1 or a[0, 1] > y1:
            continue
        i0 = max(0, np.searchsorted(a[:, 1], y0 - 1, "left") - 1); i1 = min(len(a), np.searchsorted(a[:, 1], y1, "right") + 1)
        l, h = part_rows(a[i0:i1], y0, y1)
        np.minimum(lo, l, out=lo); np.maximum(hi, h, out=hi)
    return lo, hi


def _group_path(l, h, c, y, isw, G, theta):
    """Rows of one part -> polyline. A narrow row gives its centre. Consecutive wide rows whose runs overlap (a thick
    horizontal stroke, a spike drawn with thick ink, a jittery stretch) are ONE blob of ink, not one sweep per row: they
    are cut into chunks of at most G rows and every chunk is traversed once, over the union of its runs, at its middle
    depth, entering at the end nearer to the previous vertex. Wide rows that do not overlap their neighbour (a shallow
    thin stroke, a staircase) stay separate sweeps. The old decoder swept every row (and came back): 2k-1 sweeps for a
    blob of k rows, i.e. a predicted path several times longer than the annotated one and, on thick ink, outside the
    4-px tolerance of an annotation that follows one edge of the stroke."""
    n = len(l)
    w = h - l
    cnt = np.ones(n, np.int64)
    chunks = []
    if isw.any():
        d = np.diff(np.r_[0, isw.astype(np.int8), 0])
        ov_ok = np.zeros(n, bool)
        if n > 1:
            ov = np.minimum(h[1:], h[:-1]) - np.maximum(l[1:], l[:-1])
            ov_ok[1:] = ov >= theta * np.minimum(w[1:], w[:-1])          # row i overlaps row i-1 enough to be the same blob
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            i = a
            while i < b:
                j = i + 1
                while j < b and j - i < G and ov_ok[j]:
                    j += 1
                chunks.append((i, j)); i = j
        for a, b in chunks:
            cnt[a] = 2; cnt[a + 1:b] = 0
    pos = np.cumsum(cnt) - cnt
    m = int(cnt.sum())
    if m < 2:
        return None
    xs = np.empty(m); ys = np.empty(m)
    nar = cnt == 1
    nar &= ~isw
    xs[pos[nar]] = c[nar]; ys[pos[nar]] = y[nar]
    for a, b in chunks:
        A = float(l[a:b].min()); B = float(h[a:b].max()); yg = float(y[a:b].mean())
        p = pos[a]
        if p > 0:
            ref = xs[p - 1]
            near, far = (A, B) if abs(A - ref) <= abs(B - ref) else (B, A)
        else:                                                         # the part starts inside a blob: start at the end away from what follows
            nxt = c[b] if b < n else 0.5 * (A + B)
            near, far = (A, B) if abs(A - nxt) > abs(B - nxt) else (B, A)
        xs[p] = near; xs[p + 1] = far; ys[p] = yg; ys[p + 1] = yg
    return np.column_stack([xs, ys])


def _cpe_path(l, h, c, y, ex_min, G, cw):
    """Centre path plus the excursions it does not cover. The annotation is a function x(y): one vertex per row. So is
    this path: every row gives its centre, which follows a sloped thick stroke along its middle and crosses a step or a
    wrap with the two segments that connect it to its neighbours. Only where a run reaches more than ex_min px beyond
    everything the centre path covers within +-cw rows (a spike tip, the body of a thick horizontal bar, jitter) the row
    is an excursion row; consecutive excursion rows are chunked (<= G rows) and each chunk makes ONE excursion, at its
    middle row, to the extreme(s) of the chunk."""
    n = len(l)
    if n == 1:
        return np.array([[l[0], y[0]], [h[0], y[0]]]) if h[0] - l[0] > ex_min else None
    pad_lo = np.pad(c, cw, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad_lo, 2 * cw + 1)
    cmin = win.min(1); cmax = win.max(1)
    needR = h - cmax; needL = cmin - l
    nr = needR > ex_min; nl = needL > ex_min
    need = nr | nl
    cnt = np.ones(n, np.int64)
    chunks = []
    if need.any():
        d = np.diff(np.r_[0, need.astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            i = a
            while i < b:
                j = min(b, i + G)
                chunks.append((i, j)); i = j
    xs_l = []; ys_l = []
    # rows are emitted in order; an excursion chunk replaces the centre of its middle row by the tip(s)
    ex_row = {}
    for a, b in chunks:
        r = (a + b - 1) // 2
        tips = []
        if nl[a:b].any(): tips.append(float(l[a:b][nl[a:b]].min()))
        if nr[a:b].any(): tips.append(float(h[a:b][nr[a:b]].max()))
        ex_row[r] = tips
    if not ex_row:
        return np.column_stack([c, y])
    extra = sum(len(t) - 1 for t in ex_row.values())
    xs = np.empty(n + extra); ys = np.empty(n + extra)
    k = 0; prev = None
    order = sorted(ex_row)
    last = 0
    for r in order:
        seg = r - last
        xs[k:k + seg] = c[last:r]; ys[k:k + seg] = y[last:r]; k += seg
        prev = xs[k - 1] if k > 0 else (c[r + 1] if r + 1 < n else c[r])
        tips = ex_row[r]
        if len(tips) == 2:
            if k == 0:                                                # part starts with a two-sided excursion: end near what follows
                tips = tips if abs(tips[1] - prev) <= abs(tips[0] - prev) else tips[::-1]
            else:
                tips = tips if abs(tips[0] - prev) <= abs(tips[1] - prev) else tips[::-1]
        for t in tips:
            xs[k] = t; ys[k] = y[r]; k += 1
        last = r + 1
    seg = n - last
    xs[k:k + seg] = c[last:]; ys[k:k + seg] = y[last:]; k += seg
    return np.column_stack([xs[:k], ys[:k]])


def densify(p, k=3, min_len=30.0, slope=1.0, flat=False):
    """Retrace the steep stretches of a polyline k times (k odd: down, back up, down ...). The metric resamples a
    predicted polyline every 1 px ALONG ITS PATH, so precision is a path-length-weighted average: a stretch that is traced
    k times weighs k times as much. Steep stretches (the curve runs down the page) are where a trace is almost always
    within tolerance; near-horizontal travel (spikes, thick strokes) is where it is not. `flat=True` retraces the flat
    stretches instead (control experiment)."""
    if k <= 1 or len(p) < 3:
        return p
    dx = np.abs(np.diff(p[:, 0])); dy = np.abs(np.diff(p[:, 1]))
    steep = dy * slope >= dx
    if flat:
        steep = ~steep
    seg = np.hypot(dx, dy)
    d = np.diff(np.r_[0, steep.astype(np.int8), 0])
    out = []; last = 0
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):       # segments a..b-1 -> vertices a..b
        if seg[a:b].sum() < min_len:
            continue
        out.append(p[last:a])
        st = p[a:b + 1]
        rep = [st]
        for j in range(k - 1):
            rep.append(st[::-1][1:] if j % 2 == 0 else st[1:])
        out.extend(rep)
        last = b + 1
    out.append(p[last:])
    return np.concatenate([o for o in out if len(o)])


def _medial_path(l, h, c, y, isw, G, theta, kmin=2, xstep=2.0):
    """Rows of one part -> polyline. Narrow rows give their centre, a lone wide row is swept once (as before). A BLOB -
    consecutive wide rows whose runs overlap (a thick sideways stroke, a thick spike, a sloping thick line) - is not swept
    row by row (2k passes over a stroke the annotation crosses once): its rows are cut into bands of at most G rows and
    every band is traversed once along its medial line y_mid(x) (mean depth of the band's rows that cover x), in
    alternating directions, entering at the end nearer to the previous vertex."""
    n = len(l); xs_out = []; ys_out = []; prev = None
    w = h - l
    i = 0
    while i < n:
        if not isw[i]:
            xs_out.append(np.array([c[i]])); ys_out.append(np.array([y[i]])); prev = c[i]; i += 1
            continue
        j = i + 1
        while j < n and isw[j] and (min(h[j], h[j - 1]) - max(l[j], l[j - 1]) >= theta * min(w[j], w[j - 1])):
            j += 1
        k = j - i
        if prev is None:                                   # start of a part: enter at the end away from where the curve goes next
            nxt = c[j] if j < n else None
            X0 = l[i:j].min(); X1 = h[i:j].max()
            prev = (X0 if abs(nxt - X1) <= abs(nxt - X0) else X1) if nxt is not None else X0
        if k < kmin:
            a, b = (l[i], h[i]) if abs(l[i] - prev) <= abs(h[i] - prev) else (h[i], l[i])
            xs_out.append(np.array([a, b])); ys_out.append(np.array([y[i], y[i]])); prev = b; i = j
            continue
        nb = int(np.ceil(k / float(G)))
        edges = np.linspace(i, j, nb + 1).round().astype(int)
        for a_, b_ in zip(edges[:-1], edges[1:]):
            if b_ <= a_:
                continue
            X0 = l[a_:b_].min(); X1 = h[a_:b_].max()
            xs = np.arange(X0, X1 + 1e-6, xstep)
            if len(xs) < 2:
                xs = np.array([X0, X1])
            cov = (l[a_:b_, None] <= xs[None, :]) & (h[a_:b_, None] >= xs[None, :])
            cnt = cov.sum(0)
            ym = np.where(cnt > 0, (cov * y[a_:b_, None]).sum(0) / np.maximum(cnt, 1), np.nan)
            ok = cnt > 0
            xs = xs[ok]; ym = ym[ok]
            if len(xs) == 0:
                continue
            if abs(xs[-1] - prev) < abs(xs[0] - prev):
                xs = xs[::-1]; ym = ym[::-1]
            xs_out.append(xs); ys_out.append(ym); prev = xs[-1]
        i = j
    if not xs_out:
        return None
    return np.column_stack([np.concatenate(xs_out), np.concatenate(ys_out)])


def rows_to_polyline(lo, hi, y0=0.0, wide=1.5, max_gap=0, ystep=1.0, max_jump=None, frac=0.5, margin=0.0, band_rows=None, group=None, theta=0.5,
                     mode="group", ex_min=4.0, cw=2, blob_trim=0, blob_min=4):
    """(lo, hi) per row -> list of parts ((n,2) float [x,y]); row r sits at y = y0 + r * ystep.
    A narrow run gives its centre; a wide run (a spike or a horizontal sweep) is traversed end to end, starting from
    the end nearer to the previous row's centre. Rows without a run split the curve when the hole is longer than
    max_gap rows. Vectorised (no Python loop over rows)."""
    ok = hi >= lo
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return []
    cut = np.diff(idx) > max_gap + 1
    if max_jump is not None and len(idx) > 1:
        # a curve is continuous: the intervals of consecutive rows touch. A larger distance is not a spike or a wrap
        # (those are wide runs inside one row) but a mask that hops to another stroke -> start a new part there.
        l = lo[idx].astype(np.float64); h = hi[idx].astype(np.float64)
        dist = np.maximum(0.0, np.maximum(l[1:] - h[:-1], l[:-1] - h[1:]))
        cut = cut | (dist > max_jump)
    brk = np.flatnonzero(cut)
    starts = np.r_[0, brk + 1]; ends = np.r_[brk + 1, len(idx)]
    parts = []
    for s, e in zip(starts, ends):
        rr = idx[s:e]
        n = len(rr)
        l = lo[rr].astype(np.float64); h = hi[rr].astype(np.float64)
        w = h - l
        if frac == 0.5:
            c = (l + h) * 0.5
        else:                                                         # one strand of a band: position `frac` across the band
            mg = np.minimum(margin, w * 0.5)                          # (the band is `margin` wider than the strands on each side)
            c = (l + mg) + frac * (w - 2 * mg)
        isw = w > wide
        if band_rows is not None and isw.any():
            # a spike or a sweep is wide for a few rows; a mask that stays wide for many rows is a band (several strands,
            # or an unresolved bundle): follow its centre instead of zig-zagging across it on every row
            d = np.diff(np.r_[0, isw.astype(np.int8), 0])
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if b - a > band_rows:
                    isw[a:b] = False
        if blob_trim and isw.any():
            # a thick sideways stroke is wide on many consecutive rows; the annotation runs along its middle, so the sweeps of
            # its outermost rows sit at the edge of the tolerance: those rows only contribute their centre
            d = np.diff(np.r_[0, isw.astype(np.int8), 0])
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if b - a >= blob_min:
                    isw[a:a + blob_trim] = False; isw[b - blob_trim:b] = False
        if n == 1 and not isw[0]:
            continue
        if group:                                                    # one pass through a multi-row blob instead of one per row
            y = y0 + rr.astype(np.float64) * ystep
            if mode == "medial":
                pt = _medial_path(l, h, c, y, isw, int(group), float(theta))
            else:
                pt = _group_path(l, h, c, y, isw, int(group), float(theta)) if mode == "group" else _cpe_path(l, h, c, y, float(ex_min), int(group), int(cw))
            if pt is not None and len(pt) >= 2:
                parts.append(pt)
            continue
        ref = np.empty(n); ref[1:] = c[:-1]; ref[0] = c[0]           # previous row's centre
        if n > 1 and isw[0]:                                         # first row: start at the end away from the next row
            ref[0] = l[0] if abs(c[1] - l[0]) > abs(c[1] - h[0]) else h[0]
        near_is_lo = np.abs(l - ref) <= np.abs(h - ref)
        near = np.where(near_is_lo, l, h); far = np.where(near_is_lo, h, l)
        cnt = 1 + isw.astype(np.int64)
        pos = np.cumsum(cnt) - cnt
        m = int(cnt.sum())
        xs = np.empty(m); ys = np.empty(m)
        y = y0 + rr.astype(np.float64) * ystep
        xs[pos] = np.where(isw, near, c); ys[pos] = y
        xs[pos[isw] + 1] = far[isw]; ys[pos[isw] + 1] = y[isw]
        if m >= 2:
            parts.append(np.column_stack([xs, ys]))
    return parts


def split_long(parts, max_len=1.5e6):
    """Split parts whose polyline length exceeds max_len (the metric rejects parts longer than 2,000,000 px)."""
    out = []
    for p in parts:
        seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        if seg.sum() <= max_len:
            out.append(p); continue
        cs = np.cumsum(seg); a = 0
        while a < len(p) - 1:
            base = cs[a - 1] if a > 0 else 0.0
            b = int(np.searchsorted(cs, base + max_len, "right"))
            b = max(a + 1, min(b, len(p) - 1))
            out.append(p[a:b + 1]); a = b
    return out


def simplify(pts, tol=0.75):
    """Douglas-Peucker on an (n,2) polyline (float); keeps end points."""
    import cv2
    if len(pts) <= 2:
        return pts
    q = cv2.approxPolyDP(np.ascontiguousarray(pts, np.float32).reshape(-1, 1, 2), tol, False).reshape(-1, 2)
    return q.astype(np.float64)
