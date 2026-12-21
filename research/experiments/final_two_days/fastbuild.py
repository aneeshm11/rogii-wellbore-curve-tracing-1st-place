"""12-19: parallel version of build_test.py's writing stage (same wells, same JSON, same checks): every worker builds, checks and compresses its
own well; the parts are joined into one standard zip member (raw deflate blocks ended by a sync flush, combined CRC-32).
  fastbuild.py '<spec json>' <out dir>      env as build_alt.py (BT_*, ALTDIR, ALT_SKIP, RF_*); NPROC (default 9)
The zip is re-read once at the end (CRC, header, ids in order, row count) before the manifest is written."""
import os, sys, json, time, io, csv, zipfile, zlib, hashlib, pickle
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
import alt_var                                       # activates the "alt" / "sag" options of variants_g1
import build_test as B
V = B.V


def crc_combine(c1, c2, n2):
    """CRC-32 of A + B from crc(A), crc(B) and len(B) (zlib's crc32_combine)."""
    if n2 == 0: return c1
    def times(m, v):
        s = 0; i = 0
        while v:
            if v & 1: s ^= m[i]
            v >>= 1; i += 1
        return s
    sq = lambda m: [times(m, x) for x in m]
    odd = [0xEDB88320] + [1 << i for i in range(31)]
    even = sq(odd); odd = sq(even)
    while True:
        even = sq(odd)
        if n2 & 1: c1 = times(even, c1)
        n2 >>= 1
        if n2 == 0: break
        odd = sq(even)
        if n2 & 1: c1 = times(odd, c1)
        n2 >>= 1
        if n2 == 0: break
    return c1 ^ c2


def pack(raw):
    c = zlib.compressobj(6, zlib.DEFLATED, -15); d = c.compress(raw) + c.flush(zlib.Z_SYNC_FLUSH)
    return d, zlib.crc32(raw), len(raw)


def job(wid):
    wid, js, nv, nc, err = B.job(wid)
    if js is None: return wid, None, nv, nc, err
    s = io.StringIO(); csv.writer(s, lineterminator="\n").writerow([wid, js])
    return wid, pack(s.getvalue().encode("utf-8")), nv, nc, err


if __name__ == "__main__":
    spec, out = json.loads(sys.argv[1]), sys.argv[2]; os.makedirs(out, exist_ok=True); t0 = time.time()
    ids = pd.read_csv("/workspace/rogii/data/sample_submission.csv", dtype={"id": str}).id.tolist(); V.SPEC = spec
    order = sorted(ids, key=lambda w: -os.path.getsize(f"{V.L.PRED_OF.get(w, V.L.PRED)}/{w}.npz"))
    sh, ns = map(int, os.environ.get("SHARD", "0/1").split("/")); pk = lambda i: f"{out}/part_{i}of{ns}.pkl"
    with get_context("fork").Pool(int(os.environ.get("NPROC", 9))) as pool:
        res = {r[0]: r for r in pool.imap_unordered(job, order[sh::ns], chunksize=1)}
    if ns > 1:                                                   # every shard stores its wells; shard 0 waits for the others and joins them
        with open(pk(sh) + ".tmp", "wb") as f: pickle.dump(res, f)
        os.replace(pk(sh) + ".tmp", pk(sh)); print(f"shard {sh}/{ns}: {len(res)} wells in {time.time() - t0:.0f}s", flush=True)
        if sh: sys.exit(0)
        while not all(os.path.exists(pk(i)) for i in range(ns)):
            if time.time() - t0 > 1500: sys.exit("a shard is missing")
            time.sleep(1)
        for i in range(1, ns): res.update(pickle.load(open(pk(i), "rb")))
        for i in range(ns): os.remove(pk(i))
    t1 = time.time(); bad = [(w, r[4]) for w, r in res.items() if r[1] is None or r[4]]
    if any(res[w][1] is None for w in ids): sys.exit(f"wells without output: {bad[:3]}")
    head = pack(b"id,curves\n"); parts = [head] + [res[w][1] for w in ids]
    crc, raw = 0, 0
    for d, c, n in parts: crc = crc_combine(crc, c, n); raw += n
    zpath = f"{out}/submission.csv.zip"; zi = zipfile.ZipInfo("submission.csv", date_time=time.gmtime()[:6]); zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        zi.CRC = crc; zi.file_size = raw; zi.compress_size = sum(len(d) for d, _, _ in parts) + 2; zi.header_offset = z.fp.tell()
        z.fp.write(zi.FileHeader(zip64=True))
        for d, _, _ in parts: z.fp.write(d)
        z.fp.write(b"\x03\x00"); z.filelist.append(zi); z.NameToInfo[zi.filename] = zi; z.start_dir = z.fp.tell(); z._didModify = True
    # re-read: CRC is checked by zipfile at the end of the stream; ids from the row starts
    got, buf, first = [], b"", True
    with zipfile.ZipFile(zpath) as z, z.open("submission.csv") as fh:
        line = fh.readline(); assert line == b"id,curves\n"
        while True:
            line = fh.readline()
            if not line: break
            got.append(line[:8].decode())
    assert got == ids, "ids / order differ after re-reading"
    nvs = np.array([res[w][2] for w in ids]); ncs = np.array([res[w][3] for w in ids]); size = os.path.getsize(zpath); md5 = hashlib.md5(open(zpath, "rb").read()).hexdigest()
    errs = [(w, res[w][4]) for w in ids if res[w][4]]
    print(f"[fastbuild] wells {len(ids)} | errors {len(errs)} {errs[:3]} | curves max {ncs.max()} | vertices/well mean {nvs.mean():.0f} max {nvs.max()} (limit 5,000,000) | raw {raw / 1e9:.2f} GB | "
          f"zip {size / 1e9:.3f} GB | md5 {md5} | built in {t1 - t0:.0f}s, total {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(spec=spec, wells=len(ids), errors=errs, curves_max=int(ncs.max()), vertices_mean=float(nvs.mean()), vertices_max=int(nvs.max()), raw_bytes=raw, zip_bytes=size, md5=md5, builder="fastbuild"),
              open(f"{out}/manifest.json", "w"), indent=1)
