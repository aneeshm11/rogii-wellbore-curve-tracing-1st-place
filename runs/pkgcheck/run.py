# 12-20: smoke test of the training code inside the reproducibility package: every library version trains its first model for 30 steps from the package's configuration and artifacts
import sys, os, json, time, traceback, importlib, shutil
CODE = "/workspace/rogii/repro/final_s92/code"; ART = "/workspace/rogii/repro/artifacts_s92"; OUT = "/workspace/scratch/repro_run/gpu_check"; WORK = "/workspace/scratch/repro_run/final_s92/work"
os.environ.update(RG_CODE=CODE, RG_DATA="/workspace/rogii/data", RG_ART=ART, RG_PREP=f"{ART}/prep", RG_WORK=WORK, RG_TMP="/workspace/scratch/repro_run/final_s92/tmp", RG_OUT=OUT, RG_MAX_CORES="10", RG_MAX_RSS_GB="50", RG_RESERVE_GB="150")
sys.path.insert(0, CODE); os.makedirs(OUT, exist_ok=True); log = open(f"{OUT}/check.log", "a", buffering=1); L = json.load(open(f"{CODE}/configs/lineage.json")); done = set()
def fill(v):
    if isinstance(v, str): return v.replace("{ART}", ART).replace("{RUNS}", f"{ART}/models").replace("{PSEUDO}", f"{ART}/pseudo")
    if isinstance(v, dict): return {k: fill(x) for k, x in v.items()}
    if isinstance(v, list): return [fill(x) for x in v]
    return v
for item in L:
    if item["lib"] in done: continue
    done.add(item["lib"]); cfg = fill(item["cfg"]); rd = f"{OUT}/{item['name']}"; shutil.rmtree(rd, ignore_errors=True); os.makedirs(rd); cfg.update(run_dir=rd, exp=f"check_{item['name']}", steps=30, warmup=10, log_every=10, ckpt_every=1000, val_every=100000, resume=False, cores=8, workers=4); t0 = time.time()
    try:
        importlib.import_module(f"libv.{item['lib']}.train").main(cfg); log.write(f"{time.strftime('%H:%M:%S')} {item['lib']} {item['name']}: ok, {time.time() - t0:.0f}s, files {sorted(os.listdir(rd))[:8]}\n")
    except BaseException as e: log.write(f"{time.strftime('%H:%M:%S')} {item['lib']} {item['name']}: FAILED {type(e).__name__} {str(e)[:300]}\n{traceback.format_exc()[-1500:]}\n")
    try:
        import torch, gc; gc.collect(); torch.cuda.empty_cache()
    except Exception: pass
log.write(f"{time.strftime('%H:%M:%S')} CHECK DONE {len(done)} library versions\n")
