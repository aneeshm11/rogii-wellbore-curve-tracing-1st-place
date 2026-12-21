"""Smoke test of the open-source text reader (easyocr, public pretrained weights) on ONE window of a held-out TRAINING scan
that visibly carries curve names inside the tracks.  CPU only.  Nothing leaves the machine; the only network access is the
one-time download of the reader's two public weight files into /workspace/scratch/ocr/models."""
import sys, time
sys.path.insert(0, "/workspace/scratch/pylibs"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, torch
torch.set_num_threads(8)
import easyocr
from lib import store
t0 = time.time()
rd = easyocr.Reader(["en"], gpu=False, model_storage_directory="/workspace/scratch/ocr/models", download_enabled=True, verbose=False)
print("reader ready in %.0fs" % (time.time() - t0))
with store.open_store("fba45938") as st:
    img = st.crop(18477, 18477 + 1300, 0, st.W)
t0 = time.time(); res = rd.readtext(np.ascontiguousarray(img), detail=1, paragraph=False, min_size=8)
print("%d text boxes in %.1fs" % (len(res), time.time() - t0))
for box, txt, conf in sorted(res, key=lambda r: (r[0][0][1], r[0][0][0])):
    print("  y %4d x %4d conf %.2f | %s" % (min(p[1] for p in box), min(p[0] for p in box), conf, txt))
