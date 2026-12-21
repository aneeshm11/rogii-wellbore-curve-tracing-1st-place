"""CPU: a well-level "annotation policy" model on out-of-fold candidates of a cross-fitted first stage.

Which curves of a well were traced is a decision about the well as a whole (one of three coincident resistivity curves,
the gamma ray but not the tension curve next to it, an array-tool bundle or none of it). The per-window class head cannot
see that, and the tree model only through hand-made counts. Here every chain (one curve followed through the windows
of a well) is a token: mean query embedding of its candidates + a few statistics; a small transformer over all chains
of a well predicts for each chain the share of its windows in which it is annotated. Trained on wells the first stage
never saw (cross-fitted by well), so it cannot repeat the first stage's memory of its training wells.

  bash cpu.sh 8 tools/policy.py <oof_pred_dir> <apply_dir[,apply_dir...]> [n_folds] ['{"ctx":1,"epochs":40,...}']
Writes <dir>/pol.parquet (id, ya, k, pol). ctx=0 is the ablation without attention between chains."""
import os, sys, json, time, math
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
import torch, torch.nn as nn

OOF = sys.argv[1]
APPLY = [a for a in sys.argv[2].split(",") if a and a != "-"]
NF = int(sys.argv[3]) if len(sys.argv) > 3 else 4
KW = dict(ctx=1, epochs=40, d=128, layers=3, heads=4, drop=0.2, lr=1e-3, wd=0.05, bs=32, max_tok=384, seed=0, tag="pol", sub=1.0, pool="meanmax")
KW.update(json.loads(sys.argv[4]) if len(sys.argv) > 4 else {})
SC = ["lp", "lp_min", "lp_max", "qual", "msc", "zfrac", "x_mean", "x_min", "x_max", "x_sd", "w_mean", "jit", "rows_frac", "len", "span", "y0", "y1",
      "c_r", "c_g", "c_b", "c_sat", "c_dark", "ink_frac", "zw_mean", "zw_out", "zw_nan", "n_dup_hi", "trk_K", "cc_mean", "m0", "m1", "m2", "m3", "m4", "Wn", "n_mem"]
COLS = ["id", "ya", "k", "gi", "ch", "prob", "qual", "msc", "zfrac", "x_mean", "x_min", "x_max", "x_std", "w_mean", "jitter", "rows_frac", "length", "ypos",
        "c_r", "c_g", "c_b", "c_sat", "c_dark", "ink_frac", "zw_mean", "zw_out", "n_dup_hi", "trk_K", "cc_mean", "mode_id", "Wimg", "paired", "counted"]


def load(pred):
    d = pd.read_parquet(f"{pred}/cands.parquet", columns=COLS)
    assert (d.gi >= 0).all(), f"{pred}: table without dump positions"
    X = np.zeros((len(d), 256), np.float32)
    for wid, g in d.groupby("id", sort=False):
        X[g.index.values] = np.load(f"{pred}/emb/{wid}.npy")[g.gi.values].astype(np.float32)
    # chain key: candidates without a chain are their own token
    ck = np.where(d.ch.values >= 0, d.ch.values, -(np.arange(len(d)) + 1))
    d["ck"] = ck
    pc = np.clip(d.prob.values.astype(np.float64), 1e-4, 1 - 1e-4); d["lp"] = np.log(pc / (1 - pc))
    d["lab"] = (d.counted & d.paired.notna()).astype(np.float64); d["pos"] = d.paired.fillna(0.0) * d.lab
    d["jit"] = np.log1p(d.jitter); d["len"] = np.log1p(d.length); d["x_sd"] = d.x_std / np.maximum(1.0, d.Wimg)
    d["zw_nan"] = d.zw_mean.isna().astype(np.float64); d["zw_mean"] = d.zw_mean.fillna(0.0); d["zw_out"] = d.zw_out.fillna(0.0); d["cc_mean"] = d.cc_mean.fillna(0.0)
    g = d.groupby(["id", "ck"], sort=False)
    t = g.agg(lp=("lp", "mean"), lp_min=("lp", "min"), lp_max=("lp", "max"), qual=("qual", "mean"), msc=("msc", "mean"), zfrac=("zfrac", "mean"), x_mean=("x_mean", "mean"),
              x_min=("x_min", "min"), x_max=("x_max", "max"), x_sd=("x_sd", "mean"), w_mean=("w_mean", "mean"), jit=("jit", "mean"), rows_frac=("rows_frac", "mean"),
              len=("len", "mean"), y0=("ypos", "min"), y1=("ypos", "max"), c_r=("c_r", "mean"), c_g=("c_g", "mean"), c_b=("c_b", "mean"), c_sat=("c_sat", "mean"),
              c_dark=("c_dark", "mean"), ink_frac=("ink_frac", "mean"), zw_mean=("zw_mean", "mean"), zw_out=("zw_out", "mean"), zw_nan=("zw_nan", "mean"),
              n_dup_hi=("n_dup_hi", "mean"), trk_K=("trk_K", "mean"), cc_mean=("cc_mean", "mean"), mode_id=("mode_id", "first"), Wimg=("Wimg", "first"),
              n=("lp", "size"), nlab=("lab", "sum"), npos=("pos", "sum")).reset_index()
    nwin = d.groupby("id").ya.nunique()
    t["span"] = t.n / t.id.map(nwin).values; t["n_mem"] = np.log1p(t.n); t["Wn"] = t.Wimg / 2000.0
    for j in range(5):
        t[f"m{j}"] = (t.mode_id == j).astype(np.float64)
    # mean embedding per token
    code = g.ngroup().values
    E = np.zeros((len(t), 256), np.float64); np.add.at(E, code, X); E = (E / t.n.values[:, None]).astype(np.float32)
    if KW["pool"] == "meanmax":
        Emax = np.full((len(t), 256), -np.inf, np.float32); np.maximum.at(Emax, code, X)
        E = np.concatenate([E, Emax], 1)
    d["tok"] = code
    t["y"] = np.where(t.nlab > 0, t.npos / np.maximum(t.nlab, 1), 0.0); t["wgt"] = np.sqrt(t.nlab)
    return d, t, E


class Net(nn.Module):
    def __init__(self, ns, d=128, layers=3, heads=4, drop=0.2, ctx=1, ne=256):
        super().__init__()
        self.ne = nn.LayerNorm(ne); self.fe = nn.Linear(ne, d); self.fs = nn.Sequential(nn.Linear(ns, d), nn.GELU(), nn.Linear(d, d))
        self.drop = nn.Dropout(drop); self.ctx = ctx
        if ctx:
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        else:
            self.enc = nn.Sequential(*[m for _ in range(layers) for m in (nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d), nn.LayerNorm(d))])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, e, s, pad):
        x = self.drop(self.fe(self.ne(e)) + self.fs(s))
        x = self.enc(x, src_key_padding_mask=pad) if self.ctx else self.enc(x)
        return self.out(x).squeeze(-1)


def batches(wells, tok_of, E, S, y, w, bs, shuffle, rng, max_tok, train):
    order = rng.permutation(len(wells)) if shuffle else np.arange(len(wells))
    for i in range(0, len(order), bs):
        ws = [wells[j] for j in order[i:i + bs]]
        idx = []
        for wl in ws:
            ix = tok_of[wl]
            if len(ix) > max_tok:
                ix = ix[np.argsort(-(S[ix, 0] + 0.3 * S[ix, -1]))[:max_tok]] if not train else rng.choice(ix, max_tok, replace=False)
            if train and len(ix) > 4:                          # chain dropout: the model must not rely on any single neighbour
                ix = ix[rng.random(len(ix)) > 0.1]
            idx.append(ix)
        T = max(len(ix) for ix in idx); B = len(idx)
        e = np.zeros((B, T, E.shape[1]), np.float32); s = np.zeros((B, T, S.shape[1]), np.float32); pad = np.ones((B, T), bool)
        yy = np.zeros((B, T), np.float32); ww = np.zeros((B, T), np.float32); ii = np.full((B, T), -1, np.int64)
        for b, ix in enumerate(idx):
            n = len(ix); e[b, :n] = E[ix]; s[b, :n] = S[ix]; pad[b, :n] = False; yy[b, :n] = y[ix]; ww[b, :n] = w[ix]; ii[b, :n] = ix
        yield torch.from_numpy(e), torch.from_numpy(s), torch.from_numpy(pad), torch.from_numpy(yy), torch.from_numpy(ww), ii


def fit(wells, tok_of, E, S, y, w, kw, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(S.shape[1], kw["d"], kw["layers"], kw["heads"], kw["drop"], kw["ctx"], E.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=kw["lr"], weight_decay=kw["wd"])
    steps = kw["epochs"] * math.ceil(len(wells) / kw["bs"]); k = 0
    for ep in range(kw["epochs"]):
        net.train()
        for e, s, pad, yy, ww, _ in batches(wells, tok_of, E, S, y, w, kw["bs"], True, rng, kw["max_tok"], True):
            for g_ in opt.param_groups:
                g_["lr"] = kw["lr"] * (min(1.0, (k + 1) / 50) * 0.5 * (1 + math.cos(math.pi * k / steps)))
            lo = net(e + 0.05 * torch.randn_like(e), s, pad)
            loss = (nn.functional.binary_cross_entropy_with_logits(lo, yy, reduction="none") * ww).sum() / ww.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); k += 1
    return net


def predict(nets, wells, tok_of, E, S, y, w, kw, n_tok):
    out = np.full(n_tok, np.nan); rng = np.random.default_rng(0)
    for net in nets:
        net.eval()
    with torch.no_grad():
        for e, s, pad, yy, ww, ii in batches(wells, tok_of, E, S, y, w, 64, False, rng, kw["max_tok"], False):
            p = torch.stack([torch.sigmoid(net(e, s, pad)) for net in nets]).mean(0).numpy()
            m = ii >= 0
            out[ii[m]] = p[m]
    return out


def wauc(y, p, w):
    from sklearn.metrics import roc_auc_score
    m = (w > 0) & np.isfinite(p)
    yb = (y[m] >= 0.5).astype(int)
    return roc_auc_score(yb, p[m], sample_weight=w[m]) if yb.min() != yb.max() else float("nan")


if __name__ == "__main__":
    torch.set_num_threads(8)
    t0 = time.time()
    d, t, E = load(OOF)
    mu = t[SC].values[t.wgt.values > 0].mean(0); sd = t[SC].values[t.wgt.values > 0].std(0) + 1e-6
    norm = lambda tt: np.clip((tt[SC].values - mu) / sd, -6, 6).astype(np.float32)
    S = norm(t); y = t.y.values.astype(np.float32); w = t.wgt.values.astype(np.float32)
    wells = sorted(t.id.unique()); tok_of = {wl: ix.values for wl, ix in t.groupby("id").groups.items()}
    tok_of = {wl: np.asarray(v) for wl, v in tok_of.items()}
    print(f"out-of-fold: {len(wells)} wells, {len(t)} tokens ({int((t.wgt > 0).sum())} labelled), tokens/well median {int(np.median([len(v) for v in tok_of.values()]))} max {max(len(v) for v in tok_of.values())}, {time.time() - t0:.0f}s", flush=True)
    perm = np.random.default_rng(0).permutation(len(wells)); fold = {wells[j]: i % NF for i, j in enumerate(perm)}
    oof = np.full(len(t), np.nan); nets = []
    for f in range(NF):
        tr = [wl for wl in wells if fold[wl] != f]; te = [wl for wl in wells if fold[wl] == f]
        if KW["sub"] < 1.0:                                   # learning curve: train on a share of the wells
            tr = tr[: max(8, int(len(tr) * KW["sub"]))]
        net = fit(tr, tok_of, E, S, y, w, KW, KW["seed"] + f); nets.append(net)
        pf = predict([net], te, tok_of, E, S, y, w, KW, len(t)); m = np.isfinite(pf); oof[m] = pf[m]
        mt_ = np.isin(t.id.values, te)
        print(f"  fold {f}: {len(tr)} wells -> held-out chain AUC: mean class score {wauc(y[mt_], t.lp.values[mt_], w[mt_]):.4f} | policy {wauc(y[mt_], oof[mt_], w[mt_]):.4f} | {time.time() - t0:.0f}s", flush=True)
    print(f"OUT-OF-FOLD chain AUC (ctx={KW['ctx']}): mean class score {wauc(y, t.lp.values, w):.4f} -> policy {wauc(y, oof, w):.4f}", flush=True)
    d[KW["tag"]] = oof[d.tok.values]
    d[["id", "ya", "k", KW["tag"]]].to_parquet(f"{OOF}/{KW['tag']}.parquet")
    for a in APPLY:
        da, ta, Ea = load(a)
        Sa = norm(ta); ya_ = ta.y.values.astype(np.float32); wa = ta.wgt.values.astype(np.float32)
        wl_a = sorted(ta.id.unique()); tok_a = {wl: np.asarray(ix.values) for wl, ix in ta.groupby("id").groups.items()}
        pa = predict(nets, wl_a, tok_a, Ea, Sa, ya_, wa, KW, len(ta))
        da[KW["tag"]] = pa[da.tok.values]
        da[["id", "ya", "k", KW["tag"]]].to_parquet(f"{a}/{KW['tag']}.parquet")
        msg = f" | chain AUC: mean class score {wauc(ya_, ta.lp.values, wa):.4f} -> policy {wauc(ya_, pa, wa):.4f}" if (wa > 0).sum() > 50 else ""
        print(f"applied to {a}: {len(wl_a)} wells, {len(ta)} tokens{msg}", flush=True)
    print(f"done {time.time() - t0:.0f}s")
