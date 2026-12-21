"""CurveFormer: set prediction of curves as instance masks (one query = one curve).

  backbone (timm, strides 4..32)  +  a shallow full-resolution stem (stride 2)
  neck: transformer encoder on C5, FPN top-down  ->  P3, P4, P5 (memory of the decoder), mask features at stride 2
  decoder: learned queries, masked cross-attention (Mask2Former style) over P5 -> P4 -> P3, self-attention, FFN
  heads: objectness per query, mask = <query embedding, mask features>; an auxiliary semantic head (union of curves)

Why this shape: the metric matches curves one-to-one inside a window, coincident curves ("bundles") are separate
objects and curve identity must survive crossings, so the output must be a *set* of curves, each free to share
pixels with others. A curve is a function x(y), so a mask per query converts to a polyline row by row.
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F
import timm


def gn(c):
    return nn.GroupNorm(min(32, max(1, c // 8)), c)


class ConvGN(nn.Sequential):
    def __init__(self, i, o, k=3, s=1):
        super().__init__(nn.Conv2d(i, o, k, s, k // 2, bias=False), gn(o), nn.GELU())


def sine_pos(h, w, dim, device, dtype=torch.float32, temperature=10000.0):
    """(1, dim, h, w) 2D sine/cosine positional encoding, normalised coordinates."""
    y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h * 2 * math.pi
    x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2 * math.pi
    half = dim // 2
    t = temperature ** (2 * (torch.arange(half, device=device, dtype=torch.float32) // 2) / half)
    py = y[:, None] / t; px = x[:, None] / t
    py = torch.stack([py[:, 0::2].sin(), py[:, 1::2].cos()], 2).flatten(1)      # h, half
    px = torch.stack([px[:, 0::2].sin(), px[:, 1::2].cos()], 2).flatten(1)      # w, half
    pos = torch.cat([py[:, None, :].expand(h, w, half), px[None, :, :].expand(h, w, half)], 2)
    return pos.permute(2, 0, 1)[None].to(dtype)


def abs_pos(h, w, dim, device, dtype=torch.float32, stride=1, temperature=10000.0):
    """(1, dim, h, w) sine encoding of *absolute pixel* coordinates (not normalised): the same curve gets the same code
    whatever the crop height, so a model trained on short crops runs on full 1600-row windows."""
    y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
    x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
    half = dim // 2
    t = temperature ** (2 * (torch.arange(half, device=device, dtype=torch.float32) // 2) / half)
    py = y[:, None] / t; px = x[:, None] / t
    py = torch.stack([py[:, 0::2].sin(), py[:, 1::2].cos()], 2).flatten(1)
    px = torch.stack([px[:, 0::2].sin(), px[:, 1::2].cos()], 2).flatten(1)
    pos = torch.cat([py[:, None, :].expand(h, w, half), px[None, :, :].expand(h, w, half)], 2)
    return pos.permute(2, 0, 1)[None].to(dtype)


class EncLayer(nn.Module):
    def __init__(self, d, heads, ff, drop=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, pos):
        q = x + pos
        x = self.n1(x + self.attn(q, q, x, need_weights=False)[0])
        return self.n2(x + self.ff(x))


class DecLayer(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.self_ = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.n3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, q, qpos, mem, mpos, attn_mask, sa_mask=None, kpm=None):
        q = self.n1(q + self.cross(q + qpos, mem + mpos, mem, attn_mask=attn_mask, need_weights=False)[0])
        x = q + qpos
        q = self.n2(q + self.self_(x, x, q, attn_mask=sa_mask, key_padding_mask=kpm, need_weights=False)[0])
        return self.n3(q + self.ff(q))


class CurveFormer(nn.Module):
    def __init__(self, backbone="convnext_tiny", pretrained=True, d=256, heads=8, n_query=48, dec_layers=6, enc_layers=2,
                 mask_dim=64, drop_path=0.1, mem_levels=(3, 2, 1), abs_pos_enc=True, mask_stride=2, max_mult=8,
                 coarse_aux=False):
        super().__init__()
        self.bb = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3),
                                    drop_path_rate=drop_path)
        ch = self.bb.feature_info.channels()                      # strides 4, 8, 16, 32
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.d, self.heads, self.n_query, self.mem_levels, self.abs_pos_enc = d, heads, n_query, mem_levels, abs_pos_enc
        self.mask_stride = mask_stride
        # full-resolution stem: thin (1 px) strokes and their colour live here
        self.stem = nn.Sequential(ConvGN(3, 24, 3, 1), ConvGN(24, 48, 3, 2), ConvGN(48, 48, 3, 1))
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in ch])
        self.enc = nn.ModuleList([EncLayer(d, heads, 4 * d) for _ in range(enc_layers)])
        self.smooth = nn.ModuleList([ConvGN(d, d, 3) for _ in range(3)])            # P4, P3, P2
        self.up4 = nn.Sequential(ConvGN(d, 128, 3), )
        self.fuse = nn.Sequential(ConvGN(128 + 48, 96, 3), ConvGN(96, 96, 3))
        self.mask_feat = nn.Conv2d(96, mask_dim, 1)
        # intermediate decoder outputs (deep supervision + attention masks) use their own stride-4 mask features:
        # full-resolution masks for every layer were the dominant training cost and are only needed for the final output
        self.coarse_aux = coarse_aux
        if coarse_aux:
            self.mask_feat4 = nn.Sequential(ConvGN(d, 96, 3), nn.Conv2d(96, mask_dim, 1))
        self.sem_head = nn.Conv2d(96, 1, 1)
        nn.init.constant_(self.sem_head.bias, -4.0)
        # evaluation-zone map (tracks in which annotators worked), stride 8: a track-level property, needs context not detail
        self.zone_head = nn.Sequential(ConvGN(d, 64, 3), nn.Conv2d(64, 1, 1))
        # where annotated curves start / end (section seams, pages, curve ends): lets post-processing cut a prediction
        # that runs through an annotation boundary
        self.end_head = nn.Sequential(ConvGN(96, 48, 3), nn.Conv2d(48, 1, 1))
        nn.init.constant_(self.end_head[1].bias, -4.0)
        # decoder
        self.level_embed = nn.Parameter(torch.zeros(4, d)); nn.init.normal_(self.level_embed, std=0.02)
        self.q_feat = nn.Embedding(n_query, d); self.q_pos = nn.Embedding(n_query, d)
        # mask-piloted queries (training only, MP-Former): a query that is shown a noised annotated mask as its attention
        # mask must reproduce that curve. It teaches every decoder layer to stay on the curve it was pointed at - among
        # near-coincident curves bipartite matching alone gives the layers inconsistent targets.
        self.mp_feat = nn.Embedding(1, d); self.mp_pos = nn.Embedding(1, d)
        self.mp_drop, self.mp_add = 0.2, 0.2
        self.dec = nn.ModuleList([DecLayer(d, heads, 4 * d) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d)
        self.cls_head = nn.Linear(d, 1)
        nn.init.constant_(self.cls_head.bias, -2.0)
        self.max_mult = max_mult
        self.mult_head = nn.Linear(d, max_mult)          # how many coincident annotated curves the mask stands for (1..max_mult)
        self.qual_head = nn.Linear(d, 1)                 # expected match quality (tolerant F of the mask against its curve)
        self.mask_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, mask_dim))
        self.mask_bias = nn.Parameter(torch.tensor(-4.0))

    # ---- parameter groups (backbone gets a smaller learning rate)
    def param_groups(self, lr, bb_mult=0.5, wd=0.05):
        bb, rest, nodecay = [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("bb."):
                bb.append(p)
            elif p.ndim <= 1 or "embed" in n or n.startswith(("q_feat", "q_pos", "mp_feat", "mp_pos")):
                nodecay.append(p)
            else:
                rest.append(p)
        return [dict(params=bb, lr=lr * bb_mult, weight_decay=wd), dict(params=rest, lr=lr, weight_decay=wd),
                dict(params=nodecay, lr=lr, weight_decay=0.0)]

    def _pos(self, h, w, stride, device, dtype):
        if self.abs_pos_enc:
            return abs_pos(h, w, self.d, device, dtype, stride=stride)
        return sine_pos(h, w, self.d, device, dtype)

    def features(self, x):
        """x: (B, 3, H, W) in [0, 1]; H, W multiples of 32."""
        xn = (x - self.mean) / self.std
        c2, c3, c4, c5 = self.bb(xn)
        s = self.stem(xn)
        p5 = self.lat[3](c5)
        B, D, h5, w5 = p5.shape
        pos5 = self._pos(h5, w5, 32, x.device, p5.dtype).flatten(2).transpose(1, 2)
        t = p5.flatten(2).transpose(1, 2)
        for l in self.enc:
            t = l(t, pos5)
        p5 = t.transpose(1, 2).reshape(B, D, h5, w5)
        p4 = self.smooth[0](self.lat[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.smooth[1](self.lat[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth[2](self.lat[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        f = F.interpolate(self.up4(p2), size=s.shape[-2:], mode="bilinear", align_corners=False)
        f = self.fuse(torch.cat([f, s], 1))                          # stride 2
        return dict(p=[p2, p3, p4, p5], hi=f)

    def predict(self, q, mf):
        qn = self.dec_norm(q)
        cls = self.cls_head(qn).squeeze(-1)
        mult = self.mult_head(qn)
        qual = self.qual_head(qn).squeeze(-1)
        emb = self.mask_mlp(qn)
        masks = torch.einsum("bnd,bdhw->bnhw", emb, mf) + self.mask_bias
        return cls, masks, mult, qual

    def forward(self, x, aux=True, mp=None):
        """mp (training only): dict(masks (B, K, h, w) {0,1} annotated curves at the mask stride, valid (B, K) bool)."""
        fe = self.features(x)
        mf = self.mask_feat(fe["hi"])
        sem = self.sem_head(fe["hi"])
        zone = self.zone_head(fe["p"][1])
        end = self.end_head(fe["hi"])
        B = x.shape[0]
        mems, mpos, sizes = [], [], []
        for li in self.mem_levels:                                   # index into [p2, p3, p4, p5]
            p = fe["p"][li]
            stride = 4 * 2 ** li
            pos = self._pos(p.shape[-2], p.shape[-1], stride, x.device, p.dtype).flatten(2).transpose(1, 2)
            mems.append(p.flatten(2).transpose(1, 2) + self.level_embed[li].to(p.dtype)[None, None])
            mpos.append(pos); sizes.append(p.shape[-2:])
        q = self.q_feat.weight[None].expand(B, -1, -1).to(mf.dtype)
        qpos = self.q_pos.weight[None].expand(B, -1, -1).to(mf.dtype)
        mfa = self.mask_feat4(fe["p"][0]) if self.coarse_aux else mf      # features for the intermediate masks
        N = self.n_query
        K = 0; sa_mask = None; kpm = None; gm = None
        if mp is not None and mp["masks"].shape[1] > 0:
            gm = mp["masks"].float(); K = gm.shape[1]
            q = torch.cat([q, self.mp_feat.weight[None].expand(B, K, -1).to(mf.dtype)], 1)
            qpos = torch.cat([qpos, self.mp_pos.weight[None].expand(B, K, -1).to(mf.dtype)], 1)
            sa_mask = torch.zeros(N + K, N + K, dtype=torch.bool, device=x.device)
            sa_mask[:N, N:] = True                                     # ordinary queries never see the piloted ones
            kpm = torch.cat([torch.zeros(B, N, dtype=torch.bool, device=x.device), ~mp["valid"]], 1)
        outs = []; mp_outs = []
        cls, masks, mult, qual = self.predict(q[:, :N], mfa)
        outs.append((cls, masks, mult, qual))
        nl = len(self.dec)
        for i, layer in enumerate(self.dec):
            lv = i % len(mems)
            with torch.no_grad():
                am = F.adaptive_max_pool2d(masks.detach().float(), sizes[lv]).flatten(2) < 0.0   # logit < 0 <=> p < 0.5
                am[am.all(-1)] = False                                # a query that sees nothing attends everywhere
                if K:
                    g = F.adaptive_max_pool2d(gm, sizes[lv])          # pilot mask at this level
                    sh = torch.randint(-1, 2, (2,))
                    g = torch.roll(g, shifts=(int(sh[0]), int(sh[1])), dims=(-2, -1))
                    npos = g.flatten(2).sum(-1, keepdim=True)[..., None]                       # (B, K, 1, 1)
                    r = torch.rand(g.shape, device=g.device)
                    keep = (g > 0.5) & (r >= self.mp_drop)                                     # drop a share of the curve
                    add = (g < 0.5) & (r < self.mp_add * npos / float(g.shape[-1] * g.shape[-2]))   # and add as many stray cells
                    amg = ~(keep | add).flatten(2)
                    amg[amg.all(-1)] = False
                    am = torch.cat([am, amg], 1)
                am = am[:, None].expand(-1, self.heads, -1, -1).reshape(B * self.heads, N + K, -1)
            q = layer(q, qpos, mems[lv], mpos[lv], am, sa_mask, kpm)
            cls, masks, mult, qual = self.predict(q[:, :N], mf if i == nl - 1 else mfa)
            outs.append((cls, masks, mult, qual))
            if K:
                c2, m2, _, _ = self.predict(q[:, N:], mf)
                mp_outs.append((c2, m2))
        if not aux:
            outs = outs[-1:]
        return dict(outs=outs, sem=sem, zone=zone, end=end, mp_outs=mp_outs, qemb=self.dec_norm(q[:, :N]))
