import sys, time, importlib.util, traceback, builtins, os
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import guard
guard.limit_cpu(8)
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; LOG = open(f"{X}/emux.log", "a", buffering=1); t0 = time.time(); say = lambda *a: builtins.print(*a, f"| {time.time() - t0:.0f}s", file=LOG, flush=True)
try:
    import numpy as np, pandas as pd
    from sklearn.metrics import roc_auc_score, log_loss
    sp = importlib.util.spec_from_file_location("pool_emu", f"{X}/pool.py"); P = importlib.util.module_from_spec(sp); sp.loader.exec_module(P); S = P.S
    bad = set(open(f"{X}/misplaced.txt").read().split()); c = dict(lib="xgb", device="cuda", trees=800); T = {(m, w): S.load_table(f"{R}/{m}/{w}") for m in ("x06", "x09") for w in ("val", "new")}; say("loaded", {k: len(v) for k, v in T.items()}); r_ = lambda m, w, a, b=bad: P.rows(T[m, w], b, a, .5)
    os.makedirs(f"{X}/emux", exist_ok=True)
    for m, d in (("x06", "x09"), ("x09", "x06")):
        t = T[m, "new"]; o = t[["id", "ya", "k", "counted", "paired"]].copy(); fit = lambda parts: P.fit(pd.concat(parts, ignore_index=True), c)
        o["own"] = P.score(fit([r_(m, "val", 1., set())]), t); say(m, "own b12 model, as in production")
        o["sib12"] = P.score(fit([r_(d, "val", 1.)]), t); say(m, "sibling, b12 only")
        o["sib"] = P.score(fit([r_(d, "val", .5), r_(m, "val", .5), r_(d, "new", 1.)]), t); say(m, "pooled: both on b12 + the sibling's unseen wells")
        o["mix75"] = .75 * o.sib + .25 * o.own; e = o[o.counted & o.paired.notna() & ~o.id.isin(bad)]; y = e.paired.astype(int); wt = 1 / e.id.map(e.groupby("id").size())
        for k in ("own", "sib12", "sib", "mix75"): p = np.clip(P.sg(e[k]), 1e-4, 1 - 1e-4); say(f"{m} {k:6s} log loss {log_loss(y, p, sample_weight=wt):.4f} AUC {roc_auc_score(y, p, sample_weight=wt):.4f}"); o[k] = P.sg(o[k])
        o.to_parquet(f"{X}/emux/{m}.parquet")
    say("EMUX DONE")
except Exception: say("FAILED", traceback.format_exc()[-1800:])
guard.release_cores()
