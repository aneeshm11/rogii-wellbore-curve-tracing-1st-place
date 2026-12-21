"""last check of a submission file: exactly the sample's ids, official parser, limits, raw and zip size, checksum.   finalcheck.py <zip>"""
import sys, csv, io, zipfile, hashlib, importlib.util, os, json, time
import pandas as pd
from multiprocessing import get_context
P = sys.argv[1]; D = "/workspace/rogii/data"; sp = importlib.util.spec_from_file_location("official_metric", f"{D}/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M); csv.field_size_limit(1 << 31)
def chk(a):
    w, js = a; c = M._parse_curves(js, M.ParticipantVisibleError, f"well {w}"); return w, len(c), sum(len(p) for k in c for p in k), len(js)
if __name__ == "__main__":
    t0 = time.time(); ids = pd.read_csv(f"{D}/sample_submission.csv", dtype={"id": str}).id.tolist(); z = zipfile.ZipFile(P); assert z.namelist() == ["submission.csv"], z.namelist(); h = hashlib.md5()
    class T(io.RawIOBase):
        def __init__(s, f): s.f = f
        def readable(s): return True
        def readinto(s, b): d = s.f.read(len(b)); h.update(d); b[:len(d)] = d; return len(d)
    r = csv.reader(io.TextIOWrapper(io.BufferedReader(T(z.open("submission.csv")), 1 << 24), encoding="utf-8", newline="")); assert next(r) == ["id", "curves"]
    with get_context("fork").Pool(6) as pool: o = list(pool.imap(chk, r, chunksize=2))
    d = pd.DataFrame(o, columns=["id", "curves", "points", "chars"]); ok = d.id.tolist() == ids; print(json.dumps(dict(file=P.split("/rogii/")[-1], ids_ok=ok, wells=len(d), empty=int((d.curves == 0).sum()), curves_max=int(d.curves.max()), points_max=int(d.points.max()), points_mean=round(float(d.points.mean())), raw_gb=round(z.getinfo("submission.csv").file_size / 1e9, 3), zip_gb=round(os.path.getsize(P) / 1e9, 3), csv_md5=h.hexdigest(), seconds=round(time.time() - t0)), indent=0)); assert ok and d.curves.max() <= 300 and d.points.max() <= 5_000_000
