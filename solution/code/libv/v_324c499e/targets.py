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
def augment(img, lohi, zone, p_flip=0.5, p_vflip=0.5, p_perm=0.5, p_gray=0.10, p_bw=0.12, p_jit=0.5, p_inv=0.0, gen=None, ends=None):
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
