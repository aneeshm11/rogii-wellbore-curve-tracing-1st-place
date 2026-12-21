"""12-20: SECOND-CHOICE paths: for each source model the candidate that is NOT the curve's own partner (alt_side.py) but shares at least MINC rows with it and leaves it elsewhere.
12-19: alternative paths of every kept held-out candidate (production per-mode frame): for each source model the candidate that traces the
same curve (one-to-one, row-wise F >= 0.5) -> <out>/<wid>.npz: ya, k, lo [n, J, R], hi [n, J, R] (int16, -1 = absent), jp [n, J] = score of the
matched candidate (0 = none).   alt_side.py <out dir> '<json list of [name, dump dir]>'   env: G1_ALT_* as for variants_g1 (per-mode frame)"""
import sys, os, json, time
sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
OUT, SRC = sys.argv[1], json.loads(sys.argv[2]); os.makedirs(OUT, exist_ok=True)
import numpy as np
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
if os.environ.get("ALT_TEST"):                                  # test side: candidates and scores exactly as build_test.py loads them
    sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else:
    import variants_g1 as V
L = V.L
for _w in (open(os.environ["ALT_SKIP"]).read().split() if os.environ.get("ALT_SKIP") else []): V.KM.pop(_w, None)
from lib import infer


MINC = int(os.environ.get("MINC", 20))


def overlap(loA, hiA, loB, hiB, tol=2):
    pa = loA >= 0; pb = loB >= 0
    d = np.maximum(0, np.maximum(loA[:, None, :] - hiB[None], loB[None] - hiA[:, None, :]))
    cnt = (pa[:, None, :] & pb[None] & (d <= tol)).sum(-1).astype(float)
    ca = cnt / np.maximum(1, pa.sum(-1))[:, None]; cb = cnt / np.maximum(1, pb.sum(-1))[None, :]
    return 2 * ca * cb / np.maximum(ca + cb, 1e-9)


def one(wid):
    try:
        ws = L.windows_of(wid, V.KM[wid]); src = []
        for name, d in SRC:
            p = f"{d}/{wid}.npz"; src.append({int(w["ya"]): w for w in infer.load_dump(p)} if os.path.exists(p) else {})
        YA, K, LO, HI, JP, RR = [], [], [], [], [], []
        for w in ws:
            ks = np.flatnonzero(w["prob"] >= 0.35)
            if len(ks) == 0: continue
            lo = w["lo"][ks].astype(np.int32); hi = w["hi"][ks].astype(np.int32); R = lo.shape[1]
            al = np.full((len(ks), len(SRC), R), -1, np.int16); ah = al.copy(); jp = np.zeros((len(ks), len(SRC)), np.float32)
            for j, s in enumerate(src):
                x = s.get(int(w["ya"]))
                if x is None or len(x["prob"]) == 0 or x["lo"].shape[1] != R: continue
                l2 = x["lo"].astype(np.int32); h2 = x["hi"].astype(np.int32)
                F = overlap(lo, hi, l2, h2); U = np.where(F >= 0.5, F + 0.2 * x["prob"][None], 0.0); r, c = linear_sum_assignment(-U)
                own = {int(a): int(b) for a, b in zip(r, c) if F[a, b] >= 0.5}; pa = lo >= 0; pb = l2 >= 0; d = np.maximum(0, np.maximum(lo[:, None, :] - h2[None], l2[None] - hi[:, None, :])); same = (pa[:, None, :] & pb[None] & (d <= 2)).sum(-1); extra = (pb[None] & ~(pa[:, None, :] & (d <= 2))).sum(-1)
                for a in range(len(ks)):
                    sc = np.where((same[a] >= MINC) & (extra[a] >= 8) & (same[a] >= 0.2 * np.minimum(pb.sum(1), pa[a].sum())), same[a] * (0.3 + x["prob"]), -1.0)
                    if a in own: sc[own[a]] = -1.0
                    b = int(sc.argmax())
                    if sc[b] > 0: al[a, j] = x["lo"][b]; ah[a, j] = x["hi"][b]; jp[a, j] = x["prob"][b]
            full = np.full((len(ks), len(SRC), 800), -1, np.int16); fh = full.copy(); full[:, :, :min(R, 800)] = al[:, :, :800]; fh[:, :, :min(R, 800)] = ah[:, :, :800]
            YA += [int(w["ya"])] * len(ks); K += ks.tolist(); LO.append(full); HI.append(fh); JP.append(jp); RR += [R] * len(ks)
        if not YA: return wid, 0, 0.0
        np.savez_compressed(f"{OUT}/{wid}.part.npz", ya=np.array(YA), k=np.array(K), R=np.array(RR), lo=np.concatenate(LO), hi=np.concatenate(HI), jp=np.concatenate(JP))
        os.replace(f"{OUT}/{wid}.part.npz", f"{OUT}/{wid}.npz")
        return wid, len(YA), float((np.concatenate(JP) > 0).mean())
    except Exception:
        import traceback
        return wid, -1, traceback.format_exc()[-500:]


if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    bad = [x for x in r if x[1] < 0]; ok = [x for x in r if x[1] > 0]
    print(f"{len(r)} wells | kept candidates {sum(x[1] for x in ok)} | mean matched share {np.mean([x[2] for x in ok]):.3f} | errors {len(bad)} | {time.time() - t0:.0f}s", flush=True)
    if bad: print(bad[0][2])
