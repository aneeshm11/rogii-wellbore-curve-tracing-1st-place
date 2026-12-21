"""how strongly does each step change each well?  consecutive variants scored against each other with the official metric over the whole image (earlier variant = "annotation"):
  selfcmp.py <val|test> '<json list of specs>' <out parquet> [i/n]"""
import sys, json, os; KIND, SP, OUT = sys.argv[1:4]; i_, n_ = map(int, (sys.argv[4] if len(sys.argv) > 4 else "0/1").split("/")); SP = json.loads(SP)
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import alt_var as A
if KIND == "test": import build_test as B; V = B.V
else: V = A.V
L = V.L; M = L.official(); from lib import store
L.mt.curves_to_json = lambda curves, ndigits=1: [[np.round(np.asarray(p, float), ndigits) for p in c if len(p) >= 2] for c in curves]
def one(wid):
    st = store.open_store(wid); H, W = st.shape[:2]; st.close(); zone = [[0.0, 0.0, float(W), float(H)]]; cur = []
    for s in SP: V.SPEC = s; cur.append([x for x in (V.build(wid)[1] or []) if x])
    r = []
    for a, b in zip(cur[:-1], cur[1:]):
        if not a or not b: r.append(1.0 if not a and not b else 0.0); continue
        q = M.score_well([[np.asarray(p, float) for p in c] for c in a], b, zone, chunk=1600); r.append(float(q) if q is not None and not isinstance(q, tuple) else (float(q[0]) if q else np.nan))
    return (wid,) + tuple(r)
if __name__ == "__main__":
    ids = sorted(V.KM, key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i_::n_]
    with get_context("fork").Pool(9) as pool: r = list(pool.imap_unordered(one, ids, chunksize=1))
    pd.DataFrame(r, columns=["id"] + [s["tag"] for s in SP[1:]]).to_parquet(OUT.replace(".parquet", f"_{i_}.parquet")); print(KIND, len(r), "wells")
