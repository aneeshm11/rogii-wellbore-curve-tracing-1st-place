"""Chunked, zstd-compressed RGB store with random row access (one file per scan).

Layout:  b"RGZ1" | H, W, C, CH, n (int64 x5) | offsets (int64 x (n+1), relative to the data start) | chunk bytes ...
Every chunk holds CH rows (the last one fewer) of the (H, W, 3) uint8 image, compressed independently, so reading rows
[y0, y1) costs only the chunks that overlap them (~0.3 ms per 256-row chunk).
"""
import os, mmap, struct
import numpy as np
import pyarrow as pa

MAGIC = b"RGZ1"
ROOT = "/workspace/scratch/dup/store"
_HDR = struct.Struct("<4s5q")


def write_store(path, img, ch=256, level=9):
    """img: (H, W, 3) uint8. Atomic write (tmp file in the same directory, then rename)."""
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
    H, W, C = img.shape
    codec = pa.Codec("zstd", compression_level=level)
    n = (H + ch - 1) // ch
    blobs = []
    for i in range(n):
        blk = np.ascontiguousarray(img[i * ch:(i + 1) * ch])
        blobs.append(codec.compress(memoryview(blk).cast("B"), asbytes=True))
    offs = np.zeros(n + 1, np.int64)
    offs[1:] = np.cumsum([len(b) for b in blobs])
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(_HDR.pack(MAGIC, H, W, C, ch, n))
        f.write(offs.tobytes())
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)
    return int(offs[-1]) + _HDR.size + offs.nbytes


class Store:
    """Read access. Cheap to open (mmap); safe to open once per DataLoader worker."""

    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, self.H, self.W, self.C, self.ch, self.n = _HDR.unpack_from(self._mm, 0)
        assert magic == MAGIC, path
        self._offs = np.frombuffer(self._mm, np.int64, self.n + 1, _HDR.size)
        self._base = _HDR.size + (self.n + 1) * 8
        self._codec = pa.Codec("zstd")

    def close(self):
        try:
            self._offs = None
            self._mm.close(); self._f.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    @property
    def shape(self):
        return (self.H, self.W, self.C)

    def _chunk(self, i):
        a, b = self._base + int(self._offs[i]), self._base + int(self._offs[i + 1])
        rows = min(self.ch, self.H - i * self.ch)
        buf = self._codec.decompress(self._mm[a:b], decompressed_size=rows * self.W * self.C)
        return np.frombuffer(buf, np.uint8).reshape(rows, self.W, self.C)

    def rows(self, y0, y1):
        """RGB rows [y0, y1) clipped to the image (may be shorter than requested)."""
        y0, y1 = max(0, int(y0)), min(self.H, int(y1))
        if y1 <= y0:
            return np.zeros((0, self.W, self.C), np.uint8)
        c0, c1 = y0 // self.ch, (y1 - 1) // self.ch
        if c0 == c1:
            return self._chunk(c0)[y0 - c0 * self.ch: y1 - c0 * self.ch]
        blk = np.concatenate([self._chunk(i) for i in range(c0, c1 + 1)], axis=0)
        return blk[y0 - c0 * self.ch: y1 - c0 * self.ch]

    def crop(self, y0, y1, x0, x1, fill=255):
        """RGB crop of exactly (y1-y0, x1-x0), padded with `fill` outside the image."""
        y0, y1, x0, x1 = int(y0), int(y1), int(x0), int(x1)
        out = np.full((y1 - y0, x1 - x0, self.C), fill, np.uint8)
        ya, yb = max(0, y0), min(self.H, y1)
        xa, xb = max(0, x0), min(self.W, x1)
        if yb > ya and xb > xa:
            out[ya - y0: yb - y0, xa - x0: xb - x0] = self.rows(ya, yb)[:, xa:xb]
        return out


def path_of(wid, root=ROOT):
    return f"{root}/{wid}.rgz"


def open_store(wid, root=ROOT):
    return Store(path_of(wid, root))
