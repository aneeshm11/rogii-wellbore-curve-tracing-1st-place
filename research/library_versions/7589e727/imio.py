"""Image access for the well-log scans.

The TIFFs come in several encodings (RGB / RGBA / palette / gray / 1-bit, LZW / CCITT / ...), all stripped.
`read_rows(path, y0, y1)` decodes only the strips that cover the requested rows and always returns RGB uint8.
`read_full(path)` returns the whole image as RGB uint8 (PIL semantics of .convert("RGB")).
"""
import os
import numpy as np
import tifffile

DATA = "/workspace/rogii/data"


def image_path(wid, part=None):
    """Path of a scan by id. part: 'b01'..'b12' for train, 'test_images_01'/'test_images_02' for test, None = search."""
    if part is not None:
        d = f"train_images_{part}" if part.startswith("b") else part
        return f"{DATA}/{d}/{wid}.tif"
    for d in sorted(os.listdir(DATA)):
        if d.startswith(("train_images_", "test_images_")):
            p = f"{DATA}/{d}/{wid}.tif"
            if os.path.exists(p):
                return p
    raise FileNotFoundError(wid)


def _to_rgb(a, page):
    """Decoded strip block -> RGB uint8, the same values PIL's convert('RGB') gives."""
    photo = page.photometric.name
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
        if photo == "MINISWHITE":
            a = 255 - a
    if a.ndim == 2:
        if photo == "PALETTE":
            cm = page.colormap                      # (3, 2**bits) uint16
            lut = (cm >> 8).astype(np.uint8).T      # (N, 3)
            return lut[a]
        if a.dtype != np.uint8:
            a = (a.astype(np.float32) / max(1, np.iinfo(a.dtype).max) * 255).astype(np.uint8)
        if photo == "MINISWHITE" and page.dtype != bool:
            a = 255 - a
        return np.repeat(a[:, :, None], 3, axis=2)
    if a.shape[2] >= 3:
        return np.ascontiguousarray(a[:, :, :3])
    if a.shape[2] == 2:                             # gray + alpha
        return np.repeat(a[:, :, :1], 3, axis=2)
    return np.repeat(a[:, :, :1], 3, axis=2)


class Scan:
    """One raw scan, decoded once through PIL (exactly Image.open(path).convert('RGB')); rows are slices of it.
    (tifffile cannot decode LZW / CCITT strips without imagecodecs, so there is no partial decode of the raw files;
    random access for training goes through the converted store in lib/store.py.)"""

    def __init__(self, path):
        self.path = path
        self._full = pil_full(path)
        self.H, self.W = self._full.shape[:2]

    def close(self):
        self._full = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def rows(self, y0, y1):
        y0, y1 = max(0, int(y0)), min(self.H, int(y1))
        return self._full[y0:y1]

    def full(self):
        return self._full


def pil_full(path):
    """Whole image as RGB uint8, exactly Image.open(path).convert('RGB') (the organisers' reading)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def read_rows(path, y0, y1):
    with Scan(path) as s:
        return s.rows(y0, y1)


def read_full(path):
    return pil_full(path)


PSEUDO_ROOTS = []          # extra folders with pseudo-annotations (self-training); searched after the real annotation


def load_ann(wid, root="/workspace/rogii/work/ann/npz"):
    """Annotation of a train well: list of curves, each a list of parts (int32 (n,2) [x,y]); zone (Z,4) float32."""
    path = f"{root}/{wid}.npz"
    if not os.path.exists(path):
        for r in PSEUDO_ROOTS:
            if os.path.exists(f"{r}/{wid}.npz"):
                path = f"{r}/{wid}.npz"; break
    z = np.load(path)
    pts, part_len, part_curve = z["pts"], z["part_len"], z["part_curve"]
    n = int(z["n_curves"])
    curves = [[] for _ in range(n)]
    off = 0
    for L, k in zip(part_len, part_curve):
        curves[k].append(pts[off:off + L]); off += L
    return curves, z["zone"]
