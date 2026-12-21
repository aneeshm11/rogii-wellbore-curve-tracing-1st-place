"""Convert every scan (train + test) to the chunked zstd store (lib/store.py). Resumable; verifies a sample.

Order: batch 12 (validation) -> test -> batches 1..11.   usage: p01_build_store.py [n_workers]
"""
import os, sys, time, glob
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import store, imio, guard

DATA = "/workspace/rogii/data"
os.makedirs(store.ROOT, exist_ok=True)


def job(args):
    wid, path = args
    out = store.path_of(wid)
    if os.path.exists(out):
        return wid, 0, 0, 0.0, "skip"
    t0 = time.time()
    try:
        img = imio.pil_full(path)
        nb = store.write_store(out, img, ch=256, level=9)
        # verify a few random row ranges
        rng = np.random.default_rng(abs(hash(wid)) % (2**32))
        with store.Store(out) as s:
            assert s.shape == img.shape
            for _ in range(3):
                y = int(rng.integers(0, max(1, img.shape[0] - 300)))
                assert np.array_equal(s.rows(y, y + 300), img[y:y + 300])
        return wid, img.nbytes, nb, time.time() - t0, "ok"
    except Exception as e:
        return wid, 0, 0, time.time() - t0, "ERR " + repr(e)[:200]


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    w = pd.read_parquet("/workspace/rogii/work/ann/wells.parquet")
    t = pd.read_parquet("/workspace/rogii/work/ann/test_wells.parquet")
    jobs = []
    for part in ["b12"]:
        jobs += [(r.id, f"{DATA}/train_images_{r.part}/{r.id}.tif") for r in w[w.part == part].itertuples()]
    jobs += [(r.id, f"{DATA}/{r.folder}/{r.id}.tif") for r in t.itertuples()]
    for part in [f"b{b:02d}" for b in range(1, 12)]:
        jobs += [(r.id, f"{DATA}/train_images_{r.part}/{r.id}.tif") for r in w[w.part == part].itertuples()]
    assert len(set(j[0] for j in jobs)) == len(jobs), "id collision between train and test"
    print(len(jobs), "scans,", nw, "workers", flush=True)
    wd = guard.Watchdog("build_store", log_path="/workspace/rogii/work/logs/watch_build_store.jsonl", every=2.0)
    t0 = time.time(); raw = comp = 0; n = 0; errs = []
    with get_context("fork").Pool(nw, maxtasksperchild=40) as pool:
        for wid, a, b, dt, st in pool.imap_unordered(job, jobs, chunksize=2):
            n += 1; raw += a; comp += b
            if st.startswith("ERR"):
                errs.append((wid, st)); print(wid, st, flush=True)
            if n % 250 == 0:
                print(f"{n}/{len(jobs)}  raw {raw / 1e9:.0f} GB -> {comp / 1e9:.1f} GB  x{raw / max(comp, 1):.0f}  {time.time() - t0:.0f}s  "
                      f"rss {guard.tree_rss_gb():.1f} GB avail {guard.avail_gb():.0f} GB", flush=True)
            if wd.stop.is_set():
                print("WATCHDOG STOP:", wd.reason, flush=True); pool.terminate(); break
    print(f"DONE {n}/{len(jobs)} raw {raw / 1e9:.0f} GB -> {comp / 1e9:.1f} GB, errors {len(errs)}, {time.time() - t0:.0f}s, peak rss {wd.peak_rss:.1f} GB", flush=True)
    wd.close()
