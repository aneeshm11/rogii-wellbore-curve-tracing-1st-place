"""two submission files against each other, well by well, without the strokes: curves (base paths only) of file A scored by the official metric with file B as "annotation" (whole image as zone); lists the wells that changed most.
  filecmp.py <zip a> <zip b> <out parquet>"""
import sys, csv, json, zipfile, importlib.util, time
import numpy as np, pandas as pd
from multiprocessing import get_context
A, B, OUT = sys.argv[1:4]; D = "/workspace/rogii/data"; sp = importlib.util.spec_from_file_location("official_metric", f"{D}/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M); csv.field_size_limit(1 << 31)
def base(js):
    out = []
    for c in M._parse_curves(js, ValueError, "x"):
        keep = [p for p in c if not (len(p) >= 3 and (np.abs(p[:, 1] - p[0, 1]).max() < .6 or len(np.unique(p[:, 0])) <= 2))]; out.append(keep if keep else c)
    return out
def one(a):
    (w, x), (v, y) = a; assert w == v; p, q = base(x), base(y)
    if not p or not q: return w, 0., len(p), len(q)
    m = max(float(k[:, 1].max()) for c in p + q for k in c); s = M.score_well(q, p, [[-10., 0., 1e5, m + 1]], chunk=1600); return w, float(s) if s is not None else np.nan, len(p), len(q)
def rows(p):
    with zipfile.ZipFile(p) as z, z.open("submission.csv") as f:
        import io; r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline="")); next(r); yield from r
if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool: o = list(pool.imap(one, zip(rows(A), rows(B)), chunksize=1))
    d = pd.DataFrame(o, columns=["id", "agree", "na", "nb"]).set_index("id"); d.to_parquet(OUT); print(f"agreement mean {d.agree.mean():.4f} | identical (> 0.9995) {int((d.agree > .9995).sum())} | below 0.98 / 0.95 / 0.9 / 0.8:", [int((d.agree < x).sum()) for x in (.98, .95, .9, .8)], "| curves per well", round(d.na.mean(), 2), round(d.nb.mean(), 2), f"| {time.time() - t0:.0f}s"); print(d.sort_values("agree").head(15).round(3).to_string())
