import sys, time, importlib.util, traceback, builtins
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import guard
guard.limit_cpu(8)
LOG = open("/workspace/scratch/fx/pools/b.log", "a", buffering=1); t0 = time.time()
try:
    sp = importlib.util.spec_from_file_location("pool_b", "/workspace/scratch/fx/pool.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); m.print = lambda *a, **k: builtins.print(*a, file=LOG, flush=True)
    for s in [['fold', '0'], ['fold', '1'], ['fold', '2'], ['fold', '3'], ['fold', '4'], ['all'], ['write']]: m.main(["pool.py", "/workspace/scratch/fx/pools/b/cfg.json"] + s)
    builtins.print(f"POOL JOB DONE {time.time() - t0:.0f}s", file=LOG, flush=True)
except Exception: builtins.print("FAILED", traceback.format_exc()[-1800:], file=LOG, flush=True)
guard.release_cores()
