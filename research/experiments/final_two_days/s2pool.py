"""pooled keep/drop model for the production members: candidates of several tracing models, b12 wells (several views of the same well) + wells of other batches that x09 / x06 never saw; misplaced wells left out.
 s2pool.py val <name> <fold> '<cfg json>'   -> fx/s2pool/<name>_<member>_<fold>.parquet (log-odds at the member's candidates of the fold, model without the fold's wells)
 s2pool.py join <name>                       -> log loss / AUC per member; columns <name> (100 %), <name>50, <name>75 (with the member's own model) in <member>/val/cands_s2q_<name>.parquet
 cfg: new = list of donors with unseen wells, own = weight of every b12 view (0 = the members' own views are left out), dv = weight of the donors' b12 views, nw = weight of the unseen wells, kw = LightGBM settings, seeds"""
import sys, os, time, json; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; OUT = f"{X}/s2pool"; F = list(S.FEATS); bad = set(open(f"{X}/misplaced.txt").read().split())
MEM = {"d10t": ("s28s_d10tr53f", "cands_s2h.parquet"), "d10x": ("s52s_d10xr53f", "cands_s2h.parquet"), "d11h": ("s27s_d11h", "cands_s2.parquet"), "d12t": ("s28s_d12t", "cands_s2.parquet"), "g31t": ("s28s_g31t", "cands_s2.parquet"), "e22t": ("s28s_e22t", "cands_s2.parquet")}
OLD = {"d10c": ("s20s_d10r53f", "cands_s2h.parquet"), "d11c": ("s15s_d11", "cands_s2.parquet"), "d12c": ("s15s_d12", "cands_s2.parquet"), "g31c": ("s19s_g31", "cands_s2.parquet"), "e22c": ("s17s_e22", "cands_s2.parquet")}
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sg = lambda z: 1 / (1 + np.exp(-z))
def small(d): x = d[F].astype(np.float32); x["paired"] = d.paired.values; x["id"] = d.id.values; return x
use = lambda d: d[d.counted & d.paired.notna() & ~d.id.isin(bad)]
def sources(cfg, views, excl=None):
    q, w = [], []
    for nm, T in views.items():
        d = use(T); d = d if excl is None else d[~d.id.isin(excl)]; a = float(cfg["dv"] if nm in ("x09", "x06") else cfg["own"])
        if a > 0: q.append(small(d)); w.append(np.full(len(d), a))
    for dn in cfg["new"]: d = small(use(S.load_table(f"{R}/{dn}/new"))); q.append(d); w.append(np.full(len(d), float(cfg["nw"])))
    q = pd.concat(q, ignore_index=True); return q, np.concatenate(w)
def fit(q, w, cfg): return [lgb.LGBMClassifier(**{**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60, **cfg.get("kw", {}), "random_state": s}).fit(q[F], q.paired.astype(int), sample_weight=w) for s in range(cfg.get("seeds", 1))]
pr = lambda ms, x: np.mean([lg(m.predict_proba(x[F].astype(np.float32))[:, 1]) for m in ms], 0)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); step, NAME = sys.argv[1:3]; allm = {**MEM, **OLD}
    if step == "val":
        k = int(sys.argv[3]); cfg = json.loads(sys.argv[4]); V = {m: S.load_table(f"{R}/{d}/val") for m, (d, _) in MEM.items()}; V.update({d: S.load_table(f"{R}/{d}/val") for d in cfg["donors"]}); ids = np.array(sorted(V["d11h"].id.unique())); fold = pd.Series(np.random.default_rng(0).permutation(len(ids)) % 5, index=ids); ex = set(fold.index[fold == k])
        q, w = sources(cfg, V, ex); print("rows", len(q), "wells", q.id.nunique(), f"{time.time() - t0:.0f}s", flush=True); ms = fit(q, w, cfg); print(f"fitted {time.time() - t0:.0f}s", flush=True); del q
        for m, (d, _) in allm.items():
            T = V[m] if m in V else S.load_table(f"{R}/{d}/val"); te = T[T.id.isin(ex)]; r = te[["id", "ya", "k", "counted", "paired"]].copy(); r["q"] = pr(ms, te); r.to_parquet(f"{OUT}/{NAME}_{m}_{k}.parquet")
        print(f"fold {k} done {time.time() - t0:.0f}s", flush=True)
    else:
        from sklearn.metrics import roc_auc_score, log_loss
        for m, (d, tb) in allm.items():
            r = pd.concat([pd.read_parquet(f"{OUT}/{NAME}_{m}_{k}.parquet") for k in range(5)], ignore_index=True); p = pd.read_parquet(f"{R}/{d}/val/{tb}", columns=["id", "ya", "k", "s2"]); r = r.merge(p, on=["id", "ya", "k"], how="left", validate="1:1"); r["s2"] = r.s2.fillna(0.0); b = lg(r.s2)
            for nm, a in (("", 1.0), ("75", .75), ("50", .5)): r[f"q{nm or 100}"] = sg(a * r.q + (1 - a) * b)
            e = r[r.counted & r.paired.notna() & ~r.id.isin(bad)]; y = e.paired.astype(int); wt = 1 / e.id.map(e.groupby("id").size()); f = lambda c: (round(float(log_loss(y, np.clip(e[c], 1e-4, 1 - 1e-4), sample_weight=wt)), 4), round(float(roc_auc_score(y, e[c], sample_weight=wt)), 4)); print(NAME, m, "own", f("s2"), "| pooled 50 / 75 / 100 %", f("q50"), f("q75"), f("q100"), flush=True)
            r[["id", "ya", "k", "s2", "q50", "q75", "q100"]].to_parquet(f"{R}/{d}/val/cands_s2q_{NAME}.parquet")
