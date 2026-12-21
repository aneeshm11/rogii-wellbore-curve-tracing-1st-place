"""Which wells differ between two submission zips:  cmp_sub.py <zip A> <zip B>   (streams both files, row by row)"""
import sys, csv, io, zipfile, hashlib
csv.field_size_limit(1 << 31)
def rows(p):
    with zipfile.ZipFile(p) as z, z.open(z.namelist()[0]) as fh:
        r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline="")); next(r)
        for wid, js in r:
            yield wid, hashlib.md5(js.encode()).hexdigest(), len(js)
a = {w: (h, n) for w, h, n in rows(sys.argv[1])}; b = {w: (h, n) for w, h, n in rows(sys.argv[2])}
assert list(a) == list(b), "different ids / order"
diff = [w for w in a if a[w][0] != b[w][0]]
print(f"wells {len(a)} | differing {len(diff)}")
for w in diff:
    print(f"  {w}: {a[w][1]:>12,d} -> {b[w][1]:>12,d} chars")
