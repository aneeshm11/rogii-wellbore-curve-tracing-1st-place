"""Visual check of the dashed-stroke augmentation on real training crops (before | after), CPU."""
import sys
sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, torch
from PIL import Image
from lib import data, targets
w = data.wells_table(); tr = w[(w.part != "b12") & (w["mode"].isin(["bw", "rgb", "pal"]))].sample(n=4, random_state=7).reset_index(drop=True)
ds = data.CropData(tr, crop_h=1024)
items = [ds[(i, 1024, 100 + i)] for i in range(len(tr))]
b = data.collate(items)
x = b["img"].permute(0, 3, 1, 2).float() / 255.0
g = torch.Generator().manual_seed(0)
y = targets.dash_render(x.clone(), b["lohi"].float(), p_curve=1.0, gen=g)
for i in range(len(tr)):
    a = (x[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8); c = (y[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    W_ = min(a.shape[1], 700)
    im = np.concatenate([a[:700, :W_], np.full((700, 8, 3), 255, np.uint8)[:min(700, a.shape[0])], c[:700, :W_]], axis=1)
    Image.fromarray(im).save(f"/workspace/scratch/g1/viz_dash/{tr.id[i]}_{tr['mode'][i]}.png")
    print(tr.id[i], tr["mode"][i], "changed pixels", int((x[i] != y[i]).any(0).sum()))
