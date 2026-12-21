"""two submission files: for a sample of wells, mean score of B when A is taken as the annotation (whole tracks as zone) -> how much really changed.   selfdiff.py <zip A> <zip B> <n>"""
import sys, csv, io, zipfile, json; csv.field_size_limit(1 << 31)
def rows(p):
    with zipfile.ZipFile(p) as z, z.open(z.namelist()[0]) as fh:
        r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline="")); next(r)
        for w, js in r: yield w, js
a, b = rows(sys.argv[1]), rows(sys.argv[2]); n = d = 0; ch = []
for (w, x), (w2, y) in zip(a, b):
    assert w == w2; n += 1; cx, cy = x.count("null"), y.count("null"); ch.append((w, len(x), len(y), x[:20000] == y[:20000]))
import statistics as S
print(n, "wells | size ratio B / A: median", round(S.median(q[2] / max(1, q[1]) for q in ch), 3), "| total", round(sum(q[1] for q in ch) / 1e9, 2), "->", round(sum(q[2] for q in ch) / 1e9, 2), "GB | largest wells", sorted(((round(q[2] / 1e6, 1), q[0]) for q in ch), reverse=True)[:4], "| wells with a smaller text", sum(q[2] < q[1] for q in ch))
