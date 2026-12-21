import torch
import torch.nn.functional as F

INF = 1e9


def dilate_rows(lohi, v=1):
    if v <= 0:
        return lohi
    lo, hi = lohi[..., 0], lohi[..., 1]
    shp = lo.shape
    lo = -F.max_pool1d(-lo.reshape(-1, 1, shp[-1]), 2 * v + 1, 1, v).reshape(shp)
    hi = F.max_pool1d(hi.reshape(-1, 1, shp[-1]), 2 * v + 1, 1, v).reshape(shp)
    return torch.stack([lo, hi], -1)


def rasterize(lohi, W, hw=1.0, vdil=1, stride=1):
    B, K, H, _ = lohi.shape
    d = dilate_rows(lohi, vdil)
    lo = (d[..., 0] - hw); hi = (d[..., 1] + hw)
    if stride > 1:
        lo = -F.max_pool1d(-lo.reshape(B * K, 1, H), stride, stride).reshape(B, K, H // stride)
        hi = F.max_pool1d(hi.reshape(B * K, 1, H), stride, stride).reshape(B, K, H // stride)
        xs0 = torch.arange(W // stride, device=lohi.device, dtype=lohi.dtype) * stride
        return (xs0[None, None, None, :] + (stride - 1) >= lo[..., None]) & (xs0[None, None, None, :] <= hi[..., None])
    xs = torch.arange(W, device=lohi.device, dtype=lohi.dtype)
    return (xs[None, None, None, :] >= lo[..., None]) & (xs[None, None, None, :] <= hi[..., None])


def zone_mask(zone, nz, H, W, stride=1, pad=0.0):
    B, Z, _ = zone.shape
    ys = (torch.arange(H // stride, device=zone.device, dtype=zone.dtype) + 0.5) * stride - 0.5
    xs = (torch.arange(W // stride, device=zone.device, dtype=zone.dtype) + 0.5) * stride - 0.5
    valid = (torch.arange(Z, device=zone.device)[None] < nz[:, None])
    iny = (ys[None, None, :] >= zone[:, :, 1, None] - pad) & (ys[None, None, :] <= zone[:, :, 3, None] + pad)
    inx = (xs[None, None, :] >= zone[:, :, 0, None] - pad) & (xs[None, None, :] <= zone[:, :, 2, None] + pad)
    m = (iny[:, :, :, None] & inx[:, :, None, :]) & valid[:, :, None, None]
    return m.any(1, keepdim=True)


@torch.no_grad()
def scan_render(xs, gen=None):
    n, dev = xs.shape[0], xs.device
    u = torch.rand(n, 6, device=dev, generator=gen)
    lv = torch.randint(3, 7, (n, 1, 1, 1), device=dev, generator=gen).float()
    m = (u[:, 0] < 0.5).view(n, 1, 1, 1)
    xs = torch.where(m, torch.round(xs * (lv - 1)) / (lv - 1), xs)
    m = u[:, 1] < 0.4
    if m.any():
        xs[m] = -F.max_pool2d(-xs[m], 3, 1, 1)
    m = u[:, 2] < 0.5
    if m.any():
        xs[m] = F.avg_pool2d(xs[m], 3, 1, 1, count_include_pad=False)
    tint = torch.empty(n, 3, 1, 1, device=dev).uniform_(0.85, 1.0, generator=gen)
    m = (u[:, 3] < 0.5).view(n, 1, 1, 1)
    xs = torch.where(m, xs * tint, xs)
    sig = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.01, 0.06, generator=gen)
    m = (u[:, 4] < 0.5).view(n, 1, 1, 1)
    xs = torch.where(m, xs + sig * torch.randn(xs.shape, device=dev, generator=gen), xs)
    m = u[:, 5] < 0.3
    if m.any():
        sp = torch.rand(int(m.sum()), 1, xs.shape[2], xs.shape[3], device=dev, generator=gen)
        xm = xs[m]
        xm = torch.where(sp < 0.0015, torch.zeros_like(xm), torch.where(sp > 0.9985, torch.ones_like(xm), xm))
        xs[m] = xm
    return xs.clamp(0, 1)


def dash_render(x, lohi, p_curve=0.5, gen=None, margin=3.0, max_w=6.0):
    b, _, H, W = x.shape
    dev = x.device
    paper = x.flatten(2).median(dim=2).values
    lo, hi = lohi[..., 0], lohi[..., 1]
    K = lo.shape[1]
    pres = (hi >= lo) & ((hi - lo) <= max_w)
    use = torch.rand(b, K, device=dev, generator=gen) < p_curve
    per = torch.empty(b, K, 1, device=dev).uniform_(12.0, 40.0, generator=gen)
    duty = torch.empty(b, K, 1, device=dev).uniform_(0.40, 0.75, generator=gen)
    ph = torch.rand(b, K, 1, device=dev, generator=gen) * per
    ys = torch.arange(H, device=dev, dtype=torch.float32)[None, None, :]
    off = torch.remainder(ys + ph, per) >= duty * per
    rows = pres & off & use[..., None]
    if not rows.any():
        return x
    xs = torch.arange(W, device=dev, dtype=torch.float32)
    erase = torch.zeros(b, H, W, dtype=torch.bool, device=dev)
    for k in range(K):
        rk = rows[:, k]
        if not rk.any():
            continue
        a = (lo[:, k] - margin)[..., None]; c = (hi[:, k] + margin)[..., None]
        erase |= rk[..., None] & (xs[None, None, :] >= a) & (xs[None, None, :] <= c)
    x = torch.where(erase[:, None], paper[:, :, None, None].expand(-1, -1, H, W), x)
    return x


def augment(img, lohi, zone, p_flip=0.5, p_vflip=0.5, p_perm=0.5, p_gray=0.10, p_bw=0.12, p_jit=0.5, p_inv=0.0, gen=None, ends=None,
            p_scan=0.0, p_dash=0.0):
    B, H, W, _ = img.shape
    dev = img.device
    x = img.permute(0, 3, 1, 2).float() / 255.0
    r = torch.rand(B, 8, device=dev, generator=gen)
    lohi = lohi.clone(); zone = zone.clone()
    if ends is not None:
        ends = ends.clone()
    f = r[:, 0] < p_flip
    if f.any():
        x[f] = x[f].flip(-1)
        if ends is not None:
            e = ends[f]; e[..., 0] = torch.where(e[..., 0] > -1e5, (W - 1) - e[..., 0], e[..., 0]); ends[f] = e
        lo, hi = lohi[f][..., 0], lohi[f][..., 1]
        ok = hi >= lo
        nlo = torch.where(ok, (W - 1) - hi, torch.full_like(lo, INF)); nhi = torch.where(ok, (W - 1) - lo, torch.full_like(hi, -INF))
        lohi[f] = torch.stack([nlo, nhi], -1)
        z = zone[f]; zone[f] = torch.stack([(W - 1) - z[..., 2], z[..., 1], (W - 1) - z[..., 0], z[..., 3]], -1)
    f = r[:, 1] < p_vflip
    if f.any():
        x[f] = x[f].flip(-2)
        lohi[f] = lohi[f].flip(-2)
        if ends is not None:
            e = ends[f]; e[..., 1] = torch.where(e[..., 1] > -1e5, (H - 1) - e[..., 1], e[..., 1]); ends[f] = e
        z = zone[f]; zone[f] = torch.stack([z[..., 0], (H - 1) - z[..., 3], z[..., 2], (H - 1) - z[..., 1]], -1)
    if p_dash > 0:
        f = r[:, 6] < p_dash
        if f.any():
            x[f] = dash_render(x[f], lohi[f], gen=gen)
    f = torch.nonzero(r[:, 2] < p_perm).flatten()
    for i in f.tolist():
        x[i] = x[i][torch.randperm(3, device=dev, generator=gen)]
    f = r[:, 3] < p_jit
    if f.any():
        g = torch.empty(int(f.sum()), 3, 1, 1, device=dev).uniform_(0.7, 1.4, generator=gen)
        x[f] = x[f].clamp(0, 1) ** g
    lum = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    f = (r[:, 4] < p_gray)
    if f.any():
        x[f] = lum[f].expand(-1, 3, -1, -1)
    f = (r[:, 4] >= p_gray) & (r[:, 4] < p_gray + p_bw)
    if f.any():
        thr = torch.empty(int(f.sum()), 1, 1, 1, device=dev).uniform_(0.80, 0.95, generator=gen)
        x[f] = (lum[f] > thr).float().expand(-1, 3, -1, -1)
    if p_scan > 0:
        f = r[:, 5] < p_scan
        if f.any():
            x[f] = scan_render(x[f].clamp(0, 1), gen=gen)
    if ends is not None:
        return x, lohi, zone, ends
    return x, lohi, zone


def end_map(ends, H, W, stride=2, radius=3.0):
    B, E, _ = ends.shape
    ys = (torch.arange(H // stride, device=ends.device, dtype=ends.dtype) + 0.5) * stride - 0.5
    xs = (torch.arange(W // stride, device=ends.device, dtype=ends.dtype) + 0.5) * stride - 0.5
    dy = (ys[None, None, :] - ends[:, :, 1, None]) / stride
    dx = (xs[None, None, :] - ends[:, :, 0, None]) / stride
    d2 = dy[:, :, :, None] ** 2 + dx[:, :, None, :] ** 2
    return (d2 <= radius ** 2).any(1, keepdim=True)
