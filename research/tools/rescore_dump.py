"""CPU: write a copy of a dump in which every candidate's score is its second-stage score (late fusion of pipelines:
the consensus merge then averages second-stage probabilities instead of raw class scores).
  bash cpu.sh 8 tools/rescore_dump.py <pred_dir> <table.parquet> <col> <out_dir> [floor]
Candidates without a row in the table (too short to count) or below `floor` are dropped. The dump is read with the
MIN_PROB of the environment, exactly as the table was built."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer

PRED, TAB, COL, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
FLOOR = float(sys.argv[5]) if len(sys.argv) > 5 else 0.02


def one(a):
    wid, g = a
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz")
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()} if g is not None else {}
        o = dict(ya=[], yb=[], n=[], R=[], prob=[], msc=[], lo=[], hi=[], mult=[], qual=[], zfrac=[], src=[], endr=[], zcol=[], plo=[], phi=[], PR=[])
        has_p = all("plo" in w for w in ws) and len(ws) > 0
        has_z = all("zcol" in w for w in ws) and len(ws) > 0
        nin = 0
        for w in ws:
            n = len(w["prob"]); nin += n
            s = np.array([km.get((w["ya"], k), -1.0) for k in range(n)], np.float32)
            keep = s >= FLOOR
            w2 = infer.filter_window(w, keep)
            k2 = int(keep.sum()); R = w["lo"].shape[1] if n else (w["yb"] - w["ya"] + 1) // 2
            o["ya"].append(w["ya"]); o["yb"].append(w["yb"]); o["n"].append(k2); o["R"].append(R)
            o["prob"].append(s[keep]); o["msc"].append(w2["msc"]); o["lo"].append(w2["lo"].reshape(-1)); o["hi"].append(w2["hi"].reshape(-1))
            o["mult"].append(w2["mult"]); o["qual"].append(w2["qual"]); o["zfrac"].append(w2["zfrac"]); o["src"].append(np.zeros(k2, np.int8))
            o["endr"].append(w2["endr"].reshape(-1))
            if has_z: o["zcol"].append(np.asarray(w["zcol"], np.float16))
            if has_p:
                o["plo"].append(w2["plo"].reshape(-1)); o["phi"].append(w2["phi"].reshape(-1)); o["PR"].append(w["plo"].shape[1])
            else:
                o["PR"].append(0)
        cat = lambda k, dt, shape0=(0,): np.concatenate(o[k]).astype(dt) if o[k] else np.zeros(shape0, dt)
        Mm = max((m.shape[1] for m in o["mult"]), default=1)
        mult = np.concatenate([m if m.shape[1] == Mm else np.pad(m, ((0, 0), (0, Mm - m.shape[1]))) for m in o["mult"]]) if o["mult"] else np.zeros((0, 1))
        os.makedirs(OUT, exist_ok=True)
        tmp = f"{OUT}/{wid}.npz.part.npz"
        np.savez_compressed(tmp, ya=np.asarray(o["ya"], np.int64), yb=np.asarray(o["yb"], np.int64), n=np.asarray(o["n"], np.int64), R=np.asarray(o["R"], np.int64),
                            prob=cat("prob", np.float32), msc=cat("msc", np.float32), lo=cat("lo", np.int16), hi=cat("hi", np.int16), mult=mult.astype(np.float16),
                            qual=cat("qual", np.float32), zfrac=cat("zfrac", np.float32), src=cat("src", np.int8), endr=cat("endr", np.uint8),
                            zcol=np.stack(o["zcol"]) if has_z and len(set(len(z) for z in o["zcol"])) == 1 else np.zeros((0, 0), np.float16),
                            plo=cat("plo", np.int16) if has_p else np.zeros(0, np.int16), phi=cat("phi", np.int16) if has_p else np.zeros(0, np.int16),
                            PR=np.asarray(o["PR"], np.int64))
        os.replace(tmp, f"{OUT}/{wid}.npz")
        return wid, nin, int(sum(o["n"])), None
    except Exception:
        import traceback
        return wid, -1, 0, traceback.format_exc()[-400:]


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_parquet(TAB, columns=["id", "ya", "k", COL])
    by = {wid: g for wid, g in d.groupby("id")}
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, [(i, by.get(i)) for i in ids], chunksize=4)
    bad = [r for r in res if r[1] < 0]
    print(f"{len(ids)} wells | candidates {sum(r[1] for r in res if r[1] >= 0)} -> kept {sum(r[2] for r in res)} (score {COL} >= {FLOOR}) | errors {len(bad)} | {time.time() - t0:.0f}s")
    if bad: print(bad[0][3])
