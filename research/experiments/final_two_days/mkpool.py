"""writes a GPU job for the pooled keep / drop step (fx/pool.py).   mkpool.py <name> '<cfg overrides>' [test]   -> runs/gbst/<name>.py, config fx/pools/<name>/cfg.json, log fx/pools/<name>.log"""
import sys, json, os
N, O = sys.argv[1], json.loads(sys.argv[2]); X = "/workspace/scratch/fx"; W = "/workspace/rogii/work"; OUT = f"{X}/pools/{N}"; os.makedirs(OUT, exist_ok=True)
MEM = {p: "cands_s2h.parquet" if "r53f" in p else "cands_s2.parquet" for p in ("s20s_d10r53f", "s15s_d11", "s15s_d12", "s19s_g31", "s17s_e22", "s28s_d10tr53f", "s52s_d10xr53f", "s27s_d11h", "s28s_d12t", "s28s_g31t", "s28s_e22t")}
c = dict(lib="xgb", device="cuda", own=0.05, dv=0.25, nw=1.0, ww=0.5, trees=800, seeds=1, kw={}, merged=f"{W}/runs/merged", members=MEM, unseen=["x09"], misplaced=f"{X}/misplaced.txt", out=OUT, share=0.75, table=f"cands_s2{N}.parquet"); c.update(O); c["donors"] = [[x, c["dv"]] for x in c["unseen"]]; json.dump(c, open(f"{OUT}/cfg.json", "w"))
steps = [["fold", str(k)] for k in range(5)] + ([["all"]] if "test" in sys.argv[3:] else []) + [["write"]]
open(f"{W}/runs/gbst/{N}.py", "w").write(f'''import sys, time, importlib.util, traceback, builtins
sys.path.insert(0, "{W}"); sys.path.insert(0, "{W}/tools")
from lib import guard
guard.limit_cpu(8)
LOG = open("{X}/pools/{N}.log", "a", buffering=1); t0 = time.time()
try:
    sp = importlib.util.spec_from_file_location("pool_{N}", "{X}/pool.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); m.print = lambda *a, **k: builtins.print(*a, file=LOG, flush=True)
    for s in {steps!r}: m.main(["pool.py", "{OUT}/cfg.json"] + s)
    builtins.print(f"POOL JOB DONE {{time.time() - t0:.0f}}s", file=LOG, flush=True)
except Exception: builtins.print("FAILED", traceback.format_exc()[-1800:], file=LOG, flush=True)
guard.release_cores()
''')
print("job", f"{W}/runs/gbst/{N}.py")
