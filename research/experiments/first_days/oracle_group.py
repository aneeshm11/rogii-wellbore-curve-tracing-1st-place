import numpy as np, pandas as pd, time, os, torch, sys
sys.path.insert(0, "/workspace/rogii/work")
from lib import geom, imio, mt, infer, data, targets, loss
torch.set_num_threads(8)
w = data.wells_table(); v = w[w.part == 'b12']
rng = np.random.default_rng(0); sel = list(rng.choice(v.id.values, 30, replace=False))
o = pd.read_parquet('/workspace/rogii/work/eda/out/e02_oracle_b12.parquet'); bund = o.groupby('id').n_dup50.sum().sort_values(ascending=False).head(20).index.tolist()
sel = sel + [b for b in bund if b not in sel]
for thr in (None, 0.98, 0.95, 0.9, 0.8):
    OUT = f'/workspace/scratch/oracle_dump_f{thr}'; os.makedirs(OUT, exist_ok=True)
    ng = 0; nc = 0; nm = 0
    for wid in sel:
        r = v[v.id == wid].iloc[0]; ann = data.Ann(wid); items = []; Wc = int(np.ceil(r.W / 32) * 32)
        for ya, yb in infer.window_list(r.H, r.zone_ymin, r.zone_ymax):
            lohi, zone, ids = ann.crop(ya, ya + 1600, 0, Wc); R = (yb - ya + 1) // 2
            if len(lohi) == 0:
                items.append((ya, yb, np.zeros(0, np.float32), np.zeros((0, R), np.int16), np.zeros((0, R), np.int16), np.zeros(0, np.float32), np.zeros((0, 8), np.float32))); continue
            m = targets.rasterize(torch.from_numpy(lohi)[None], Wc, hw=1.0, vdil=0, stride=2)[0][:, :R]
            zm = targets.zone_mask(torch.from_numpy(zone)[None], torch.tensor([len(zone)]), 2 * R, Wc, stride=2)[0, 0]
            g = (m & zm[None]).float()
            keep = g.flatten(1).sum(1) >= 12; g = g[keep]
            if thr is None or len(g) == 0:
                tg, cnt = g, torch.ones(len(g), dtype=torch.long)
            else:
                tg, cnt, _ = loss.group_tolerant(g, thr, 2)
            ng += len(tg); nc += len(g); nm += int((cnt > 1).sum())
            mb = tg > 0.5
            if len(mb) == 0:
                items.append((ya, yb, np.zeros(0, np.float32), np.zeros((0, R), np.int16), np.zeros((0, R), np.int16), np.zeros(0, np.float32), np.zeros((0, 8), np.float32))); continue
            # decode exactly like inference: per row the run around the "peak" (here: the first positive run is enough for a clean target)
            anyrow = mb.any(-1); lo = mb.to(torch.uint8).argmax(-1); hi = mb.shape[-1] - 1 - mb.flip(-1).to(torch.uint8).argmax(-1)
            lo = torch.where(anyrow, lo, torch.full_like(lo, -1)); hi = torch.where(anyrow, hi, torch.full_like(hi, -1))
            mult = np.zeros((len(mb), 8), np.float32); mult[np.arange(len(mb)), np.minimum(cnt.numpy(), 8) - 1] = 1
            items.append((ya, yb, np.ones(len(mb), np.float32), lo.numpy().astype(np.int16), hi.numpy().astype(np.int16), np.ones(len(mb), np.float32), mult))
        infer.dump_well(f'{OUT}/{wid}.npz', items)
    sc = np.array([mt.well_score(imio.load_ann(wid)[0], infer.curves_from_dump(f'{OUT}/{wid}.npz'), imio.load_ann(wid)[1]) for wid in sel])
    print(f'tolerant-F grouping thr {thr}: targets {ng} from {nc} curve-windows ({1 - ng / max(1, nc):.3f} merged away, {nm} multi targets) | score all {sc.mean():.5f} | random30 {sc[:30].mean():.5f} | bundle wells {sc[30:].mean():.5f}', flush=True)
