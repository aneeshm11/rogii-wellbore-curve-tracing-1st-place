import sys, time, traceback, builtins
sys.path.insert(0, "/workspace/rogii/work")
from lib import guard
guard.limit_cpu(4)
P0 = "/workspace/scratch/fx/pol"; t0 = time.time(); LOG = open(f"{P0}/net3.log", "a", buffering=1); say = lambda *a: builtins.print(*a, f"| {time.time() - t0:.0f}s", file=LOG, flush=True)
try:
    import numpy as np, torch, torch.nn as nn, math
    import torch.nn.functional as TF
    from sklearn.metrics import roc_auc_score, log_loss
    import os; VARS = ["r1", "r0", "r2", "f2"]; FOLDS = [0, 1, 2, 3, 4]; TAG = ""; CFGS = dict(r1=dict(d=96, L=3, h=4, p=.3, fd=.15, ep=8, ctx=1, res=1, lr=6e-4), r0=dict(d=96, L=3, h=4, p=.3, fd=.15, ep=8, ctx=0, res=1, lr=6e-4), r2=dict(d=128, L=4, h=4, p=.35, fd=.25, ep=16, ctx=1, res=1, lr=6e-4), f2=dict(d=128, L=3, h=4, p=.35, fd=.25, ep=14, ctx=1, res=0, lr=8e-4)); dev = "cuda:0"
    z = np.load(f"{P0}/x09new.npz", allow_pickle=True); w = z["well"]; lab = z["lab"]; y = z["y"]; fold = z["fold"]; nl = z["n"]; N = len(w); st = np.r_[0, np.flatnonzero(np.diff(w)) + 1, N]
    Z = torch.from_numpy(z["Z"]).to(dev); E = torch.from_numpy(z["E"]).to(dev).float(); E = ((E - E.mean(0)) / (E.std(0) + 1e-6)).clamp(-6, 6).half(); win = torch.from_numpy(z["win"]).to(dev).long(); ch = torch.from_numpy(z["ch"]).to(dev).long(); xm = torch.from_numpy(z["xm"]).to(dev).float(); Y = torch.from_numpy(y).to(dev); X1 = torch.from_numpy(np.load(f"{P0}/x09new_x.npy")).to(dev); WT = torch.from_numpy((np.where(lab, (200.0 / np.maximum(1, nl[w])) ** .5, 0.0)).astype(np.float32)).to(dev)

    class Block(nn.Module):
        def __init__(s, d, h, p):
            super().__init__(); s.h = h; s.n1 = nn.LayerNorm(d); s.q = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.n2 = nn.LayerNorm(d); s.f = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(p), nn.Linear(3 * d, d)); s.p = nn.Dropout(p); s.rel = nn.Parameter(torch.zeros(8, h))

        def forward(s, x, rel, pad):
            B, T, d = x.shape; q, k, v = s.q(s.n1(x)).view(B, T, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4); m = (rel @ s.rel.to(rel.dtype)).permute(0, 3, 1, 2).masked_fill(pad[:, None, None] if pad.dim() == 2 else pad[:, None], -1e4); a = TF.scaled_dot_product_attention(q, k, v, attn_mask=m.to(q.dtype)); x = x + s.p(s.o(a.transpose(1, 2).reshape(B, T, d))); return x + s.p(s.f(s.n2(x)))

    class Net(nn.Module):
        def __init__(s, nz, ne, d=160, L=4, h=5, p=.15):
            super().__init__(); s.fz = nn.Sequential(nn.Linear(nz, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d)); s.fe = nn.Sequential(nn.Dropout(.3), nn.Linear(ne, d)) if ne else None; s.fp = nn.Linear(20, d); s.b = nn.ModuleList([Block(d, h, p) for _ in range(L)]); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)); s.skip = nn.Linear(nz, 1)

        def forward(s, zz, ee, wi, c, x, pad, x1):
            r = (wi - wi[:, :1]).float(); fr = torch.stack([r / 8, r / 32, r / 128], -1) * 6.2832; fx = torch.stack([x * 3.1416 * k for k in (1, 2, 4, 8, 16, 32, 64)], -1); h = s.fz(zz) + s.fp(torch.cat([fr.sin(), fr.cos(), fx.sin(), fx.cos()], -1))
            if s.fe is not None: h = h + s.fe(ee)
            dw = (wi[:, :, None] - wi[:, None]).abs().clamp(max=3); dw = dw if s.ctx else dw; rel = dw + 4 * ((c[:, :, None] == c[:, None]) & (c[:, :, None] >= 0)).long(); rel = TF.one_hot(rel, 8).to(torch.bfloat16)
            
            if not s.ctx: pad = pad[:, None] | ~torch.eye(pad.shape[1], dtype=torch.bool, device=pad.device)[None]
            for b in s.b: h = b(h, rel, pad)
            o = s.out(h).squeeze(-1); return o + x1 if s.res else o + s.skip(zz).squeeze(-1)

    def pack(idx):
        T = max(len(i) for i in idx); g = np.full((len(idx), T), -1, np.int64)
        for r, i in enumerate(idx): g[r, :len(i)] = i
        g = torch.from_numpy(g).to(dev); return g.clamp(min=0), g < 0

    def run(v, f, seed=0):
        torch.manual_seed(seed); rng = np.random.default_rng(seed); trw = np.flatnonzero(fold != f); tew = np.flatnonzero(fold == f); CH = 768; c_ = CFGS[v]; EP = c_["ep"]; net = Net(Z.shape[1], 0, d=c_["d"], L=c_["L"], h=c_["h"], p=c_["p"]).to(dev); net.ctx = c_["ctx"]; net.res = c_["res"]; nn.init.zeros_(net.out[1].weight) if net.res else None; nn.init.zeros_(net.out[1].bias); ema = {k: p.detach().clone() for k, p in net.state_dict().items()}
        opt = torch.optim.AdamW(net.parameters(), lr=c_["lr"], weight_decay=.05); per = sum(math.ceil((st[a + 1] - st[a]) / CH) * min(CH, st[a + 1] - st[a]) for a in trw); total = int(EP * per / 7000) + 1; k = 0; mw = float(WT[torch.from_numpy(np.flatnonzero(np.isin(w, trw) & lab)).to(dev)].mean())
        while k < total:
            C = []
            for a in trw:
                n = st[a + 1] - st[a]
                for _ in range(math.ceil(n / CH)):
                    s0 = st[a] + (0 if n <= CH else int(rng.integers(0, n - CH + 1))); i = np.arange(s0, s0 + min(n, CH)); i = i[rng.random(len(i)) > .1] if len(i) > 8 else i; C.append(i)
            C.sort(key=lambda i: len(i) * rng.uniform(.8, 1.25)); B = []; cur = []
            for i in C:
                if cur and (len(cur) + 1) * max(len(i), max(len(j) for j in cur)) > 8192: B.append(cur); cur = []
                cur.append(i)
            B.append(cur); rng.shuffle(B) if False else None
            for j in rng.permutation(len(B)):
                if k >= total: break
                for gr in opt.param_groups: gr["lr"] = c_["lr"] * min(1, (k + 1) / 100) * .5 * (1 + math.cos(math.pi * k / total))
                g, pad = pack(B[j]); net.train(); zz = Z[g] + .05 * torch.randn_like(Z[g]); zz = zz * (torch.rand(zz.shape[0], 1, zz.shape[2], device=dev) > c_["fd"])
                with torch.autocast("cuda", torch.bfloat16): o = net(zz, None, win[g], ch[g], xm[g], pad, X1[g])
                ww = WT[g] * (~pad); loss = (TF.binary_cross_entropy_with_logits(o.float(), Y[g], reduction="none") * ww).sum() / (mw * 6000); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); k += 1; lo_ = loss.detach() if k == 1 else lo_.lerp(loss.detach(), .02); (say(f"  {v} fold {f} step {k}/{total} loss {float(lo_):.4f}") if k % 200 == 0 or k == 20 else None); assert not os.path.exists(f"{P0}/STOP"), "stop file"; e_ = min(.998, (k + 1) / (k + 10))
                with torch.no_grad():
                    sd = net.state_dict(); torch._foreach_lerp_([ema[q_] for q_ in sd], [sd[q_] for q_ in sd], 1 - e_)
        net.load_state_dict(ema); net.eval(); so = np.zeros(N); cn = np.zeros(N); Q = []
        for a in tew:
            n = st[a + 1] - st[a]; s_ = [0] if n <= 1024 else list(range(0, n - 1024 + 512, 512))
            for s0 in s_: Q.append(np.arange(st[a] + s0, min(st[a + 1], st[a] + s0 + 1024)))
        Q.sort(key=len); i = 0
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            while i < len(Q):
                j = i + 1
                while j < len(Q) and (j + 1 - i) * len(Q[j]) <= 16384: j += 1
                g, pad = pack(Q[i:j]); o = net(Z[g], None, win[g], ch[g], xm[g], pad, X1[g]).float().cpu().numpy()
                for r, q in enumerate(Q[i:j]): so[q] += o[r, :len(q)]; cn[q] += 1
                i = j
        te = np.flatnonzero(np.isin(w, tew)); assert (cn[te] > 0).all(); p = so[te] / cn[te]; np.save(f"{P0}/n{v}{TAG}_{f}.npy", np.column_stack([te, p])); m = lab[te]; u = 1 / np.maximum(1, nl[w[te][m]]); q = 1 / (1 + np.exp(-p[m])); say(f"{v}{TAG} fold {f}: {total} steps | AUC {roc_auc_score(y[te][m], p[m], sample_weight=u):.5f} log loss {log_loss(y[te][m], np.clip(q, 1e-4, 1 - 1e-4), sample_weight=u):.4f} | memory {torch.cuda.max_memory_allocated(dev) / 1e9:.0f} GB")
    for v in VARS:
        for f in FOLDS: run(v, f)
    say("NET DONE", VARS, FOLDS)
except Exception: say("EXCEPTION", traceback.format_exc()[-1500:])
