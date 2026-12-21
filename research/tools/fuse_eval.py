"""CPU: late fusion of pipelines. Input: a consensus merge of RESCORED dumps (member score = second-stage probability).
  bash cpu.sh 8 tools/fuse_eval.py <merged_dir> '<json rules>' [taus]
Rules: {"name": [w0, w1, ...]} cluster score = sum_m w_m * p_m / sum of the weights of ALL members (a member that did not
see the candidate counts 0); {"name": {"w": [...], "present": true}} divides by the weights of the members that saw it;
"max" takes the largest member score. Official metric, held-out wells."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import infer, data
import stage2

PRED = sys.argv[1]
RULES = json.loads(sys.argv[2])
TAUS = [float(t) for t in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.3, 0.35, 0.4, 0.45, 0.5]


def rows_of(wid):
    out = []
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        e = w.get("ens_p")
        for k in range(len(w["prob"])):
            out.append((wid, w["ya"], k) + tuple(float(x) for x in e[k]))
    return out


if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    pool = get_context("fork").Pool(8)
    rows = [r for rr in pool.map(rows_of, ids, chunksize=4) for r in rr]
    M = len(rows[0]) - 3
    d = pd.DataFrame(rows, columns=["id", "ya", "k"] + [f"p{j}" for j in range(M)])
    Pm = d[[f"p{j}" for j in range(M)]].values
    if os.environ.get("FUSE_WRITE"):                    # no scoring (test wells): write the fused table of ONE rule for tools/make_sub.py
        name, rule = next(iter(RULES.items()))
        if rule == "max":
            s = Pm.max(1)
        else:
            w = np.asarray(rule["w"] if isinstance(rule, dict) else rule, float)
            if isinstance(rule, dict) and rule.get("present"):
                s = (Pm * w).sum(1) / np.maximum(((Pm > 0) * w).sum(1), 1e-9)
                if rule.get("solo") is not None:
                    s = np.where((Pm > 0).sum(1) == 1, s * float(rule["solo"]), s)
            else:
                s = (Pm * w).sum(1) / w.sum()
        d["f"] = s
        d.to_parquet(f"{PRED}/fused.parquet")
        print(f"fused table written: {PRED}/fused.parquet | rule {name} | {len(d)} clusters of {d.id.nunique()} wells | mean {float(s.mean()):.3f} | share >= 0.4: {float((s >= 0.4).mean()):.3f}")
        pool.close(); sys.exit(0)
    wells = data.wells_table(); mode = wells.set_index("id")["mode"]
    parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
    sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
    print(f"{len(ids)} wells, {len(d)} clusters, members {M}; seen by: " + ", ".join(f"m{j} {float((Pm[:, j] > 0).mean()):.2f}" for j in range(M)) + f" | all {float((Pm > 0).all(1).mean()):.2f}", flush=True)
    os.makedirs("/workspace/scratch/fuse", exist_ok=True)
    for name, rule in RULES.items():
        if rule == "max":
            s = Pm.max(1)
        else:
            w = np.asarray(rule["w"] if isinstance(rule, dict) else rule, float)
            if isinstance(rule, dict) and rule.get("present"):
                s = (Pm * w).sum(1) / np.maximum(((Pm > 0) * w).sum(1), 1e-9)
                if rule.get("solo") is not None:                 # a candidate seen by one member only is discounted
                    s = np.where((Pm > 0).sum(1) == 1, s * float(rule["solo"]), s)
            else:
                s = (Pm * w).sum(1) / w.sum()
        d["f"] = s
        best = None
        for tau in TAUS:
            mean, pw = stage2.score_with(PRED, d, "f", tau, sol, pool=pool)
            sr = pd.Series(pw).dropna(); by = sr.groupby(mode.loc[sr.index]).mean()
            rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
            if best is None or rew > best[0]: best = (rew, tau, mean, by, sr)
        rew, tau, mean, by, sr = best
        fa, _ = stage2.fam_counts(sr.index)
        unf = np.array([fa[i] < 20 for i in sr.index])
        sr.to_frame("s").to_parquet(f"/workspace/scratch/fuse/{os.path.basename(os.path.dirname(PRED.rstrip('/')))}_{name}.parquet")
        print(f"[{name}] best tau {tau} | mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index)
              + f" | unfamiliar {sr.values[unf].mean():.4f} familiar {sr.values[~unf].mean():.4f} | {time.time() - t0:.0f}s", flush=True)
    pool.close(); pool.join()
