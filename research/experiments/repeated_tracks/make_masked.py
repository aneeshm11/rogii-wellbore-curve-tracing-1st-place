"""12-19: single-copy versions of the repeated-track scans: everything right of the first copy (x >= x_off + P + 3) painted white.
Same id, same size, written to dup/store/<id>.rgz (the production store is not touched)."""
import sys, os, numpy as np
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/g1")
from multiprocessing import get_context
from lib import store
import repfix
OUT = "/workspace/scratch/dup/store"
REP = repfix.load()


def one(wid):
    info = REP[wid]; x1 = info["x_off"] + info["P"] + 3
    dst = f"{OUT}/{wid}.rgz"
    if os.path.exists(dst):
        return wid, 0, x1
    st = store.open_store(wid); H, W, C = st.shape
    img = np.empty((H, W, 3), np.uint8)
    for y in range(0, H, 4096):
        img[y:y + 4096] = st.rows(y, min(H, y + 4096))
    st.close()
    img[:, x1:] = 255
    n = store.write_store(dst, img, level=3)
    return wid, n, x1


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with get_context("fork").Pool(4) as pool:
        for wid, n, x1 in pool.imap_unordered(one, sorted(REP)):
            print(wid, "bytes", n, "| kept columns < ", x1, "of", REP[wid]["W"], flush=True)
    print("MASKED DONE", len(REP))
