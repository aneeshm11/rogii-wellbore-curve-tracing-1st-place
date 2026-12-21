import os
import numpy as np
import tifffile

DATA = os.environ["RG_DATA"]


def image_path(wid, part=None):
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
    photo = page.photometric.name
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
        if photo == "MINISWHITE":
            a = 255 - a
    if a.ndim == 2:
        if photo == "PALETTE":
            cm = page.colormap
            lut = (cm >> 8).astype(np.uint8).T
            return lut[a]
        if a.dtype != np.uint8:
            a = (a.astype(np.float32) / max(1, np.iinfo(a.dtype).max) * 255).astype(np.uint8)
        if photo == "MINISWHITE" and page.dtype != bool:
            a = 255 - a
        return np.repeat(a[:, :, None], 3, axis=2)
    if a.shape[2] >= 3:
        return np.ascontiguousarray(a[:, :, :3])
    if a.shape[2] == 2:
        return np.repeat(a[:, :, :1], 3, axis=2)
    return np.repeat(a[:, :, :1], 3, axis=2)


class Scan:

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
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def read_rows(path, y0, y1):
    with Scan(path) as s:
        return s.rows(y0, y1)


def read_full(path):
    return pil_full(path)


PSEUDO_ROOTS = []


def load_ann(wid, root=os.path.join(os.environ["RG_WORK"], "ann", "npz")):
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
