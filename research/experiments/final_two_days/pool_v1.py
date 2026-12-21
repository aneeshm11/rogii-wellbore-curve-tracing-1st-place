"""One keep/drop model for all members: candidates of the members and of two further tracing models on the held-out wells (several views of the same well) and of the further models on wells they never saw.
 pool.py <cfg.json> fold <k>      log-odds at every member's candidates of fold k, model without the wells of the fold
 pool.py <cfg.json> all           model of all wells, log-odds at every member's test candidates (and at the single-copy candidates)
 pool.py <cfg.json> write         tables cands_s2p.parquet next to every member's candidates: share x pooled + (1 - share) x the member's own model, in log-odds
 lib "xgb" = XGBoost, "lgb" = LightGBM, both on the CPU; ww = exponent of the weight 1 / candidates of the well ** ww
 cfg: merged (folder), members {pn: own table or ""}, donors [[name, weight]], unseen [names], own (weight of a member's view), nw (weight of unseen wells), misplaced (file), out, share, trees, seeds, kw, also {folder: pn}"""
import sys, os, time, json; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
F = list(S.FEATS); NF = 5
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sg = lambda z: 1 / (1 + np.exp(-z))


def rows(d, bad, w, ww=0.0):
    d = d[d.counted & d.paired.notna() & ~d.id.isin(bad)]; x = d[F].astype(np.float32); x["paired"] = d.paired.astype(np.int8).values; v = np.full(len(d), float(w))
    if ww: n = d.id.map(d.groupby("id").size()).values.astype(float); v = v * (200.0 / n) ** ww
    x["_w"] = v.astype(np.float32); return x


class Tree:
    def __init__(self, b): self.b = b

    def odds(self, x):
        import xgboost as xgb
        return self.b.predict(xgb.DMatrix(x, nthread=4), output_margin=True)


def fit(q, c):
    if c.get("lib") == "xgb":
        import xgboost as xgb
        dev = c.get("device") or "cpu"; D = xgb.QuantileDMatrix(q[F].values, q.paired.values, weight=q._w.values / float(q._w.mean()), max_bin=256, nthread=6); out = []
        for s in range(int(c.get("seeds", 1))):
            P = dict(objective="binary:logistic", tree_method="hist", device=dev, grow_policy="lossguide", max_leaves=31, max_depth=0, eta=0.03, subsample=0.8, colsample_bytree=0.3, min_child_weight=5.0, reg_lambda=5.0, max_bin=256, seed=s, nthread=6); P.update(c.get("kw", {})); out.append(Tree(xgb.train(P, D, num_boost_round=int(c.get("trees", 800)))))
        return out
    return [lgb.LGBMClassifier(**{**S.LGB, "n_estimators": int(c.get("trees", 800)), "num_leaves": 31, "min_child_samples": 60, **c.get("kw", {}), "random_state": s}).fit(q[F], q.paired, sample_weight=q._w) for s in range(int(c.get("seeds", 1)))]


def score(ms, t):
    x = t[F].astype(np.float32)
    return np.mean([m.odds(x.values) if isinstance(m, Tree) else lg(m.predict_proba(x)[:, 1]) for m in ms], 0).astype(np.float32)


def load(O, c):
    if c.get("lib") == "xgb":
        import xgboost as xgb
        out = []
        for i in range(int(c.get("seeds", 1))): b = xgb.Booster(); b.load_model(f"{O}/pooled_{i}.ubj"); b.set_param({"device": "cpu"}); out.append(Tree(b))
        return out
    return [lgb.Booster(model_file=f"{O}/pooled_{i}.txt") for i in range(int(c.get("seeds", 1)))]


def main(argv):
    c = json.load(open(argv[1])); step = argv[2]; R = c["merged"]; O = c["out"]; os.makedirs(O, exist_ok=True); bad = set(open(c["misplaced"]).read().split()) if c.get("misplaced") else set(); t0 = time.time(); views = list(c["members"]) if float(c["own"]) > 0 else []
    if step in ("fold", "all"):
        V = {m: S.load_table(f"{R}/{m}/val") for m in views}; V.update({d: S.load_table(f"{R}/{d}/val") for d, _ in c["donors"]}); wt = {**{m: float(c["own"]) for m in views}, **{d: float(w) for d, w in c["donors"]}}; first = next(iter(V.values())); ids = np.array(sorted(pd.concat([v.id for v in V.values()]).unique())); fold = pd.Series(np.random.default_rng(0).permutation(len(ids)) % NF, index=ids)
        k = int(argv[3]) if step == "fold" else -1; ex = set(fold.index[fold == k]); q = pd.concat([rows(v[~v.id.isin(ex)], bad, wt[m], float(c.get("ww", 0))) for m, v in V.items()] + [rows(S.load_table(f"{R}/{u}/new"), bad, float(c["nw"]), float(c.get("ww", 0))) for u in c["unseen"]], ignore_index=True); print(f"{step} {k}: {len(q)} rows | {time.time() - t0:.0f}s", flush=True); ms = fit(q, c); del q; print(f"fitted | {time.time() - t0:.0f}s", flush=True)
        for m in c["members"]:
            if step == "fold": t = V[m] if m in V else S.load_table(f"{R}/{m}/val"); t = t[t.id.isin(ex)]; t[["id", "ya", "k"]].assign(q=score(ms, t)).to_parquet(f"{O}/{m}_{k}.parquet")
            else: t = S.load_table(f"{R}/{m}/test"); t[["id", "ya", "k"]].assign(q=score(ms, t)).to_parquet(f"{O}/{m}_test.parquet")
        if step == "all":
            for i, m in enumerate(ms): m.b.save_model(f"{O}/pooled_{i}.ubj") if isinstance(m, Tree) else m.booster_.save_model(f"{O}/pooled_{i}.txt")
        print(f"{step} {k} done | {time.time() - t0:.0f}s", flush=True)
    elif step == "apply":                                        # pool.py <cfg.json> apply <folder> <table>: the model of all wells at the candidates of another folder
        D, tb = argv[3:5]; d = S.load_table(D); ms = load(O, c); h = float(c.get("share", 1.0)); x = d[F].astype(np.float32); z = np.mean([m.odds(x.values) if isinstance(m, Tree) else lg(m.predict(x)) for m in ms], 0); o = pd.read_parquet(f"{D}/{tb}") if h < 1 else None; z = z if o is None else h * z + (1 - h) * lg(d[["id", "ya", "k"]].merge(o[["id", "ya", "k", "s2"]], on=["id", "ya", "k"], how="left", validate="1:1").s2.fillna(0.0).values); d["s2"] = sg(z); d.to_parquet(f"{D}/{tb}"); print(f"{D}: {len(d)} candidates scored, share >= 0.35 {(d.s2 >= 0.35).mean():.3f}", flush=True)
    else:
        a = float(c.get("share", 1.0))
        for m, own in c["members"].items():
            for side, q in (("val", pd.concat([pd.read_parquet(f"{O}/{m}_{k}.parquet") for k in range(NF)], ignore_index=True)), ("test", pd.read_parquet(f"{O}/{m}_test.parquet") if os.path.exists(f"{O}/{m}_test.parquet") else None)):
                if q is None: continue
                z = q.q.values.astype(np.float64)
                if a < 1: s = q.merge(pd.read_parquet(f"{R}/{m}/{side}/{own}", columns=["id", "ya", "k", "s2"]), on=["id", "ya", "k"], how="left", validate="1:1").s2.fillna(0.0).values; z = a * z + (1 - a) * lg(s)
                q[["id", "ya", "k"]].assign(s2=sg(z)).to_parquet(f"{R}/{m}/{side}/{c.get('table', 'cands_s2p.parquet')}")
            print(f"{m}: written", flush=True)


if __name__ == "__main__":
    main(sys.argv)
