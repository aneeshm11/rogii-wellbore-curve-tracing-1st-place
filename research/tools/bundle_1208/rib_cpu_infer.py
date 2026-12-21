"""Early read of the specialist on CPU (the card is busy training it): the same crops and the same reduction as the GPU
job `lib/ribbon.main_batched`, one crop at a time, float32.   python rib_cpu_infer.py <ckpt> <out_dir> [crops.parquet]"""
import os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/workspace/rogii/work")
from lib import store, infer, ribbon
from lib import train as train_mod
CK, OUT = sys.argv[1], sys.argv[2]
C = pd.read_parquet(sys.argv[3] if len(sys.argv) > 3 else "/workspace/scratch/bundle/crops.parquet")
os.makedirs(OUT, exist_ok=True); torch.set_num_threads(int(os.environ.get("NT", 8)))
dev = torch.device("cpu"); model = ribbon._load_model(dict(ckpt=CK), dev, print)
t0 = time.time(); n = 0
with torch.no_grad():
    for r in C.itertuples():
        wid, ya, x0, x1 = r.id, int(r.ya), int(r.x0), int(r.x1)
        os.makedirs(f"{OUT}/{wid}", exist_ok=True); outp = f"{OUT}/{wid}/{ya}_{x0}.npz"
        if os.path.exists(outp): continue
        with store.open_store(wid) as st:
            z, cx0 = ribbon.bucket_crop(st, ya, x0, x1, 3, (288, 480, 672, 864, 1056))
        x = torch.from_numpy(z[None]).permute(0, 3, 1, 2).float().div_(255.0).contiguous(memory_format=torch.channels_last)
        out = model(x, aux=False); cls, masks, mlog, qlog = out["outs"][-1]
        red = infer._reduce(masks[0].float(), torch.sigmoid(cls.float())[0], torch.softmax(mlog.float(), -1)[0], torch.sigmoid(qlog.float())[0], None, 16, 800, 0.05)
        if red is None:
            np.savez_compressed(outp, prob=np.zeros(0, np.float32), lo=np.zeros((0, 800), np.int16), hi=np.zeros((0, 800), np.int16), msc=np.zeros(0, np.float32), qual=np.zeros(0, np.float32), x0=x0, x1=x1, ya=ya, zoom=3, cx0=cx0)
        else:
            np.savez_compressed(outp, prob=red[0], lo=red[1], hi=red[2], msc=red[3], qual=red[5], x0=x0, x1=x1, ya=ya, zoom=3, cx0=cx0)
        n += 1
        if n % 20 == 0: print(f"{n}/{len(C)} crops, {time.time() - t0:.0f}s", flush=True)
print(f"done {n} crops in {time.time() - t0:.0f}s", flush=True); open(f"{OUT}/DONE", "w").write("ok")
