import zipfile, hashlib, sys
for p in sys.argv[1:]:
    z = zipfile.ZipFile(p); h = hashlib.md5(); f = z.open(z.namelist()[0])
    while True:
        b = f.read(1 << 24)
        if not b: break
        h.update(b)
    print(h.hexdigest(), p.split("/rogii/")[-1], flush=True)
