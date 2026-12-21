"""all files of the project with inode, size, link count -> fx/inodes.parquet ; printed: real size (every inode once) and bytes that exist only inside a folder"""
import os, sys, time, pandas as pd
from multiprocessing import Pool
R = ["/workspace/rogii", "/workspace/scratch"]; t0 = time.time()


def walk(d):
    out = []; st = [d]
    while st:
        p = st.pop()
        try:
            with os.scandir(p) as it:
                for e in it:
                    if e.is_symlink(): continue
                    if e.is_dir(follow_symlinks=False): st.append(e.path)
                    else: s = e.stat(follow_symlinks=False); out.append((e.path, s.st_ino, s.st_size, s.st_nlink, s.st_mtime))
        except OSError: pass
    return out


def split(d, depth):
    if depth == 0: return [d], []
    ds, fs = [], []
    with os.scandir(d) as it:
        for e in it:
            if e.is_symlink(): continue
            if e.is_dir(follow_symlinks=False): a, b = split(e.path, depth - 1); ds += a; fs += b
            else: s = e.stat(follow_symlinks=False); fs.append((e.path, s.st_ino, s.st_size, s.st_nlink, s.st_mtime))
    return ds, fs


if __name__ == "__main__":
    D, F = [], []
    for r in R: a, b = split(r, 3); D += a; F += b
    with Pool(10) as p:
        for o in p.imap_unordered(walk, D, chunksize=4): F += o
    f = pd.DataFrame(F, columns=["path", "ino", "size", "links", "mtime"]); f.to_parquet("/workspace/scratch/fx/inodes.parquet"); u = f.drop_duplicates("ino"); print(f"{len(f)} files, {len(u)} different, real size {u['size'].sum() / 1e9:.1f} GB (sum of all names {f['size'].sum() / 1e9:.1f} GB) | {time.time() - t0:.0f}s")
