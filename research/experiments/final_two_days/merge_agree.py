"""12-19 forensics: per-row member agreement of every fused cluster, written as the 'rowp' sidecar of a merged dump folder
(uint8 = agreeing other members + 16 * present other members; 255 = single-member cluster), same layout as lo / hi.
Clusters are rebuilt with tools/merge_dumps.py's own functions; the representative geometry is checked against the stored dump.
  bash cpu.sh 8 merge_agree.py <merged dir> '<merge json>' <member dump dirs...>
"""
import sys, os, runpy, time
import numpy as np
from multiprocessing import get_context
MERGED = sys.argv[1]
argv = list(sys.argv)
sys.argv = ["merge_dumps.py", MERGED + "_tmp_unused"] + argv[2:]
ns = runpy.run_path("/workspace/rogii/work/tools/merge_dumps.py", run_name="fx_merge")
infer = ns["infer"]; DIRS = ns["DIRS"]; VIEWS = ns["VIEWS"]; KW = ns["KW"]; merge_window = ns["merge_window"]


def one(wid):
    mem_w = []
    for d, nv in zip(DIRS, VIEWS):
        ws = infer.load_dump(f"{d}/{wid}.npz")
        for v in range(nv):
            dd = {}
            for w in ws:
                sel = np.flatnonzero(np.asarray(w["src"]) == v)
                dd[w["ya"]] = dict(ya=w["ya"], yb=w["yb"], prob=w["prob"][sel], lo=w["lo"][sel], hi=w["hi"][sel], msc=w["msc"][sel], qual=w["qual"][sel],
                                   zfrac=w["zfrac"][sel], mult=w["mult"][sel], endr=w["endr"][sel])
            mem_w.append(dd)
    yas = sorted(set().union(*[set(d.keys()) for d in mem_w]))
    side, los = [], []
    for ya in yas:
        members = [d.get(ya) for d in mem_w]
        ref = next(w for w in members if w is not None)
        R = ref["lo"].shape[1]
        members = [w if (w is not None and w["lo"].shape[1] == R) else None for w in members]
        for c in merge_window(members):
            m0, k0 = c["rep"]
            lo0 = members[m0]["lo"][k0].astype(np.int32); hi0 = members[m0]["hi"][k0].astype(np.int32); p0 = lo0 >= 0
            los.append(members[m0]["lo"][k0])
            others = [(a, b) for a, b in c["mem"].items() if a != m0]
            if not others:
                side.append(np.full(R, 255, np.uint8)); continue
            agr = np.zeros(R, np.int32); npr = np.zeros(R, np.int32)
            for a, b in others:
                l1 = members[a]["lo"][b].astype(np.int32); h1 = members[a]["hi"][b].astype(np.int32); p1 = l1 >= 0
                d = np.maximum(0, np.maximum(lo0 - h1, l1 - hi0))
                npr += (p0 & p1); agr += (p0 & p1 & (d <= 1))
            side.append((np.minimum(agr, 15) + 16 * np.minimum(npr, 15)).astype(np.uint8))
    flat = np.concatenate(side) if side else np.zeros(0, np.uint8)
    z = np.load(f"{MERGED}/{wid}.npz")
    same = len(flat) == len(z["lo"]) and np.array_equal(np.concatenate([a.reshape(-1) for a in los]).astype(np.int16) if los else np.zeros(0, np.int16), z["lo"])
    if same:
        os.makedirs(f"{MERGED}/rowp", exist_ok=True)
        np.save(f"{MERGED}/rowp/{wid}.npy.part.npy", flat); os.replace(f"{MERGED}/rowp/{wid}.npy.part.npy", f"{MERGED}/rowp/{wid}.npy")
    return wid, same, len(flat)


if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(f[:-4] for f in os.listdir(MERGED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    print(f"{len(res)} wells | layout identical to the stored dump: {sum(r[1] for r in res)} | rows {sum(r[2] for r in res)} | {time.time() - t0:.0f}s", flush=True)
