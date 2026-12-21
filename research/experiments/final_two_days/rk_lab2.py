"""12-19: hit shares of strokes of three lengths on a fixed sample of eligible rows (<= 32 per paired curve): half-length a = clip(f x width, 1, cap) for
(f, cap) = (0.25, 16), (0.35, 32), (0.45, 64); 11 points per stroke against the PAIRED annotation inside the zone.   rk_lab.py <feature dir> <out dir> [i/n]"""
import sys, os, math, time, zlib
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1")
FD, OUT = sys.argv[1:3]; SH = sys.argv[3] if len(sys.argv) > 3 else "0/1"
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V
L = V.L; M = L.official(); OPT = ((0.25, 16.0), (0.35, 32.0), (0.45, 64.0)); U = np.linspace(-1, 1, 11)
PAIR = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet", columns=["id", "ya", "k", "gi", "F"]); PAIR["near"] = 0
_n = pd.read_parquet("/workspace/scratch/fx/near.parquet", columns=["id", "ya", "k", "gi", "F", "R"]); _n = _n[(_n.F >= 0.1) & (_n.R >= 0.3)].drop(columns="R"); _n["near"] = 1
PAIR = pd.concat([PAIR, _n], ignore_index=True); PAIR = {w: g for w, g in PAIR.groupby("id")}; NS = int(os.environ.get("NS", 64)); SOL = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}


def one(wid):
    z = np.load(f"{FD}/{wid}.npz"); g = PAIR.get(wid)
    if g is None: return 0
    G_all = M._Parts(M._parse_curves(SOL[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(SOL[wid][1]), float); rng = np.random.default_rng(zlib.crc32(wid.encode()))
    key = z["ya"].astype(np.int64) * 1000 + z["k"]; e = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True]); span = {int(key[a]): (a, b) for a, b in zip(e[:-1], e[1:])}; ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}
    II, YY, NN = [], [], []
    for ya, gg in g.groupby("ya"):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc); w = ws[int(ya)]
        for k, gi, nr in zip(gg.k, gg.gi, gg.near):
            s = span.get(int(ya) * 1000 + int(k))
            if s is None: continue
            idx = np.arange(*s); idx = np.sort(rng.choice(idx, NS, replace=False)) if len(idx) > NS else idx; r = z["row"][idx]; lo = w["lo"][k][r].astype(float); hi = w["hi"][k][r].astype(float); cx = lo + hi + 0.5; cy = ya + 0.9 + 2.0 * r; wd = (hi - lo) * 2
            y = np.full((len(idx), 3), np.nan, np.float32); tr = G[int(gi)].tree
            for o, (f, cap) in enumerate(OPT):
                a = np.maximum(1.0, np.minimum(cap, f * wd)); x = (cx[:, None] + a[:, None] * U[None]).ravel(); yy = np.repeat(cy, 11); inz = np.zeros(len(x), bool)
                for x0, y0, x1, y1 in zc: inz |= (x >= x0) & (x <= x1) & (yy >= y0) & (yy <= y1)
                d, _ = tr.query(np.column_stack([x, yy]), distance_upper_bound=M.TAU + 1e-9); h = (np.isfinite(d) & inz).reshape(-1, 11).sum(1); n = inz.reshape(-1, 11).sum(1); y[:, o] = np.where(n > 0, h / np.maximum(n, 1), np.nan)
            II.append(idx); YY.append(y); NN.append(np.full(len(idx), nr, np.int8))
    if II: np.savez(f"{OUT}/{wid}.npz", i=np.concatenate(II), y=np.concatenate(YY), near=np.concatenate(NN))
    return sum(len(a) for a in II)


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); i, n = map(int, SH.split("/")); ids = sorted((f[:-4] for f in os.listdir(FD) if f.endswith(".npz") and ".part" not in f), key=lambda w: -os.path.getsize(f"{FD}/{w}.npz"))[i::n]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    print(f"shard {SH}: {len(r)} wells | labelled rows {sum(r)} | {time.time() - t0:.0f}s", flush=True)
