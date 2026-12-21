"""12-19: fast held-out scoring of stroke-frame variants: the curves go to the official score_well as arrays (rounded like the submission), no JSON
round trip; wells are scored inside the workers.   import fastscore as FS; FS.score(spec, ids=None) -> Series of per-well scores"""
import sys, os, json, time
sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
import alt_var as A
V = A.V; L = A.L; M = L.official()
_json0 = L.mt.curves_to_json
SOL = {}


def _arr(curves, ndigits=1): return [[np.round(np.asarray(p, float), ndigits) for p in c if len(p) >= 2] for c in curves]


L.mt.curves_to_json = _arr


def prep():
    if not SOL:
        s = L.sol_b12()
        for i, c, z in zip(s.id, s.curves, s.zone): SOL[i] = (c, z)


def one(wid):
    if V.SPEC.get("modes") and V.MODE_OF.get(wid) not in V.SPEC["modes"]: return wid, None, 0, None
    wid, cur, nv = V.build(wid)
    if cur is None: return wid, np.nan, nv, None
    c, z = SOL[wid]; g = M._parse_curves(c, ValueError, "gt"); zone = M._parse_zone(z)
    s = M.score_well(g, [x for x in cur if x], zone, chunk=1600, details=True); DET = s; s = None if s is None else s[0]
    RAW = sum(_bytes(p) for c_ in cur for p in c_)
    return wid, (np.nan if s is None else s), RAW, DET


def _bytes(p):                                                   # characters of the part in the submission JSON ("[x,y]," with one decimal unless integer)
    v = np.abs(p); d = np.floor(np.log10(np.maximum(v, 1.0))) + 1; frac = np.abs(p - np.rint(p)) > 1e-9
    return int(d.sum() + (p < 0).sum() + 2 * frac.sum() + 4 * len(p) + 5)


def order(ids):
    n = {w: os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz") for w in ids}; return sorted(ids, key=lambda w: -n[w])


def score(spec, ids=None, procs=9):
    prep(); V.SPEC = spec; ids = order(list(ids) if ids is not None else list(V.KM))
    with get_context("fork").Pool(procs) as pool: r = pool.map(one, ids, chunksize=1)
    score.raw = float(np.mean([x[2] for x in r])) / 1e6; score.det = np.mean([x[3] for x in r if x[3] is not None], 0)
    return pd.Series({w: s for w, s, _, _ in r if s is not None}, dtype=float)


if __name__ == "__main__":
    base = pd.read_parquet(f"{V.RES}/PM_K35.parquet").s
    for spec in json.loads(sys.argv[1]):
        t0 = time.time(); s = score(spec).dropna(); s.to_frame("s").to_parquet(f"{V.RES}/{spec['tag']}.parquet"); line, _ = L.summarize(s, base, spec["tag"])
        if spec.get("check"): print("max |difference| to", spec["check"], ":", float((s - pd.read_parquet(f"{V.RES}/{spec['check']}.parquet").s).abs().max()), flush=True)
        print(line + f" | n {len(s)} | per window: pairs {score.det[1]:.4f} missed {score.det[2]:.4f} spurious {score.det[3]:.4f} | raw {score.raw:.2f} MB/well | {time.time() - t0:.0f}s", flush=True)
