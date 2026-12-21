"""Checks a submission file: ids, the metric's own parser, limits, size and the checksum of the CSV.

  python reproduce/check_submission.py <submission.csv.zip> <competition data folder> [expected md5]
"""
import csv, hashlib, importlib.util, io, json, os, sys, zipfile
from multiprocessing import get_context

import pandas as pd

P, D = sys.argv[1:3]; WANT = sys.argv[3] if len(sys.argv) > 3 else None
spec = importlib.util.spec_from_file_location("official_metric", f"{D}/metric.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M); csv.field_size_limit(1 << 31)


def check(a):
    w, js = a; c = M._parse_curves(js, M.ParticipantVisibleError, f"well {w}"); return w, len(c), sum(len(p) for k in c for p in k)


class Hashed(io.RawIOBase):
    def __init__(self, f): self.f = f; self.h = hashlib.md5()
    def readable(self): return True
    def readinto(self, b): d = self.f.read(len(b)); self.h.update(d); b[:len(d)] = d; return len(d)


if __name__ == "__main__":
    ids = pd.read_csv(f"{D}/sample_submission.csv", dtype={"id": str}).id.tolist(); z = zipfile.ZipFile(P); name = z.namelist()[0]; f = Hashed(z.open(name))
    r = csv.reader(io.TextIOWrapper(io.BufferedReader(f, 1 << 24), encoding="utf-8", newline="")); assert next(r) == ["id", "curves"]
    with get_context("fork").Pool(min(6, os.cpu_count())) as pool: d = pd.DataFrame(list(pool.imap(check, r, chunksize=2)), columns=["id", "curves", "points"])
    out = dict(ids_ok=d.id.tolist() == ids, wells=len(d), empty=int((d.curves == 0).sum()), curves_max=int(d.curves.max()), points_max=int(d.points.max()), raw_gb=round(z.getinfo(name).file_size / 1e9, 3), csv_md5=f.h.hexdigest())
    if WANT: out["identical_to_expected"] = out["csv_md5"] == WANT
    print(json.dumps(out, indent=1)); assert out["ids_ok"] and out["curves_max"] <= 300 and out["points_max"] <= 5_000_000
