"""are the model weights of the run folders contained in the package (artifacts_s92/models)?   wcheck.py <i> <n>"""
import sys, os, glob, torch
torch.set_num_threads(2); i, n = int(sys.argv[1]), int(sys.argv[2]); R = "/workspace/rogii/work/runs"; A = "/workspace/rogii/repro/artifacts_s92/models"; ms = sorted(d for d in os.listdir(A) if os.path.isdir(f"{A}/{d}"))[i::n]


def tens(o):
    if isinstance(o, dict):
        if o and all(isinstance(v, torch.Tensor) for v in o.values()): return [o]
        return [x for v in o.values() for x in tens(v)]
    return []


for m in ms:
    a = sorted(glob.glob(f"{A}/{m}/*.pt"))[-1]; r = [p for p in (f"{R}/{m}/final.pt", *sorted(glob.glob(f"{R}/{m}/ema_*.pt"))[::-1]) if os.path.exists(p)]
    if not r: print(m, "| no weights in the run folder"); continue
    if os.stat(a).st_ino == os.stat(r[0]).st_ino: print(m, "| same file (hard link)"); continue
    x = torch.load(a, map_location="cpu", weights_only=False, mmap=True); y = torch.load(r[0], map_location="cpu", weights_only=False, mmap=True); X = max(tens(x), key=len); best = 0
    for k, Y in enumerate(tens(y)):
        ks = [q for q in X if q in Y]
        if len(ks) < len(X): continue
        eq = sum(bool(torch.equal(X[q].float(), Y[q].float())) for q in ks); best = max(best, eq)
    print(f"{m} | package {os.path.basename(a)} {os.path.getsize(a) / 1e9:.2f} GB, run {os.path.basename(r[0])} {os.path.getsize(r[0]) / 1e9:.2f} GB | identical tensors {best} of {len(X)}", flush=True)
