"""all-well ranker applied to feature files:  rk_pred.py <feature dir> <model dir of one option> <out dir> [i/n]"""
import sys, os, time, json, numpy as np, lightgbm as lgb
FD, MD, OUT = sys.argv[1:4]; i, n = map(int, (sys.argv[4] if len(sys.argv) > 4 else "0/1").split("/")); t0 = time.time(); os.makedirs(OUT, exist_ok=True)
src = open("/workspace/scratch/fx/rk_feat.py").read(); i0 = src.index("NAMES = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); U = [ns["NAMES"].index(x) for x in json.load(open(f"{MD}/feats.json"))]
b = lgb.Booster(model_file=f"{MD}/model.txt"); fs = sorted(f for f in os.listdir(FD) if f.endswith(".npz") and ".part" not in f)[i::n]; s = c = 0
for f in fs: p = b.predict(np.load(f"{FD}/{f}")["X"][:, U], num_threads=9).astype(np.float32); np.save(f"{OUT}/{f[:-4]}.npy", p); s += p.sum(); c += len(p)
print(f"{len(fs)} wells | mean p {s / c:.4f} | {time.time() - t0:.0f}s")
