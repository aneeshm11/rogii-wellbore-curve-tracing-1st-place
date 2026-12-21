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


def rows_to_polyline(lo, hi, y0=0.0, wide=1.5, max_gap=0, ystep=1.0, max_jump=None, frac=0.5, margin=0.0, band_rows=None):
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
        if n == 1 and not isw[0]:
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
