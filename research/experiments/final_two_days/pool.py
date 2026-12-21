"""One keep/drop model for all members: candidates of the members and of two further tracing models on the held-out wells (several views of the same well) and of the further models on wells they never saw.
 pool.py <cfg.json> fold <k>      log-odds at every member's candidates of fold k, model without the wells of the fold
 pool.py <cfg.json> all           model of all wells, log-odds at every member's test candidates (and at the single-copy candidates)
 pool.py <cfg.json> second <part>  (cfg "two": 1; members listed in "one" keep the first pass) second pass: inputs are the first-pass scores of the same curve in the other windows of the well, of its window and of the well; its log-odds are averaged with the first pass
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


CX = ["z", "ch_n", "ch_mean", "ch_min", "ch_max", "ch_std", "z_up", "d_up", "z_dn", "d_dn", "win_sum", "win_rank", "win_n50", "well_sum", "well_doubt", "win_doubt", "cnt_dev"] + ["prob", "qual", "rows_frac", "row0", "row1", "max_other", "maxF_hi", "n_dup_hi", "trk_K", "trk_rank", "trk_width", "x_mean", "length", "mode_id", "zw_mean", "cl_med", "cl_topk"]


def context(t, q):
    """inputs of the second pass for a candidate table t with first-pass log-odds q (same row order)"""
    D = t[["id", "ya", "k", "ch"] + [f for f in CX if f in t.columns]].copy().reset_index(drop=True); D["z"] = np.clip(np.asarray(q, float), -9.21, 9.21); D["e"] = 1 / (1 + np.exp(-D.z)); D["o"] = np.arange(len(D)); h = D[D.ch >= 0]; g = h.groupby(["id", "ch"]).z; n = g.transform("size"); s = g.transform("sum")
    D["ch_n"] = n; D["ch_mean"] = ((s - h.z) / np.maximum(n - 1, 1)).where(n > 1); D["ch_min"] = g.transform("min"); D["ch_max"] = g.transform("max"); D["ch_std"] = g.transform("std"); D = D.sort_values(["id", "ch", "ya", "e"], kind="stable").reset_index(drop=True)
    for nm, a in (("up", 1), ("dn", -1)): same = (D.id == D.id.shift(a)) & (D.ch == D.ch.shift(a)) & (D.ch >= 0); D[f"z_{nm}"] = D.z.shift(a).where(same); D[f"d_{nm}"] = ((D.ya - D.ya.shift(a)) * a).where(same)
    D["doubt"] = np.minimum(D.e, 1 - D.e); g = D.groupby(["id", "ya"]); D["win_sum"] = g.e.transform("sum"); D["win_rank"] = g.e.rank(ascending=False, method="first"); D["win_n50"] = (D.e > .5).groupby([D.id, D.ya]).transform("sum"); D["win_doubt"] = g.doubt.transform("mean"); w = D.groupby("id"); D["well_sum"] = w.e.transform("sum") / w.ya.transform("nunique"); D["well_doubt"] = w.doubt.transform("mean"); D["cnt_dev"] = D.win_sum - D.well_sum
    return D.sort_values("o", kind="stable")[CX].astype(np.float32).reset_index(drop=True)


def fit2(x, y, w):
    import xgboost as xgb
    P = dict(objective="binary:logistic", tree_method="hist", device="cpu", grow_policy="lossguide", max_leaves=15, max_depth=0, eta=0.04, subsample=0.8, colsample_bytree=0.5, min_child_weight=20.0, reg_lambda=10.0, seed=0, nthread=8); return Tree(xgb.train(P, xgb.QuantileDMatrix(x, y, weight=w / w.mean(), max_bin=256, nthread=8), num_boost_round=300))


def shift(ids, c):
    """constant log-odds per scan type (cfg "bias": {"pal": -0.4, ...}): the one keep threshold then means a higher or lower one for that type"""
    if not c.get("bias"): return 0.0
    from lib import data
    m = pd.concat([data.wells_table()[["id", "mode"]], data.test_table()[["id", "mode"]]]).set_index("id")["mode"]; return ids.map(m).map(c["bias"]).fillna(0.0).values.astype(float)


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
        V = {m: S.load_table(f"{R}/{m}/val") for m in views}; V.update({d: S.load_table(f"{R}/{d}/val") for d, _ in c["donors"]}); wt = {**{m: float(c["own"]) for m in views}, **{d: float(w) for d, w in c["donors"]}}; first = next(iter(V.values())); two = bool(c.get("two")); U = {u: S.load_table(f"{R}/{u}/new") for u in c["unseen"]}; ids = np.array(sorted(pd.concat([v.id for v in V.values()] + ([v.id for v in U.values()] if two else [])).unique())); fold = pd.Series(np.random.default_rng(0).permutation(len(ids)) % NF, index=ids)
        k = int(argv[3]) if step == "fold" else -1; ex = set(fold.index[fold == k]); q = pd.concat([rows(v[~v.id.isin(ex)], bad, wt[m], float(c.get("ww", 0))) for m, v in V.items()] + [rows(v[~v.id.isin(ex)], bad, float(c["nw"]), float(c.get("ww", 0))) for v in U.values()], ignore_index=True); print(f"{step} {k}: {len(q)} rows | {time.time() - t0:.0f}s", flush=True); ms = fit(q, c); del q; print(f"fitted | {time.time() - t0:.0f}s", flush=True)
        for m in c["members"]:
            if step == "fold": t = V[m] if m in V else S.load_table(f"{R}/{m}/val"); t = t[t.id.isin(ex)]; t[["id", "ya", "k"]].assign(q=score(ms, t)).to_parquet(f"{O}/{m}_{k}.parquet")
            else: t = S.load_table(f"{R}/{m}/test"); t[["id", "ya", "k"]].assign(q=score(ms, t)).to_parquet(f"{O}/{m}_test.parquet")
        if step == "fold" and two:
            for d, side, t in [(d, "val", V[d]) for d, _ in c["donors"]] + [(u, "new", v) for u, v in U.items()]: t = t[t.id.isin(ex)]; t[["id", "ya", "k"]].assign(q=score(ms, t)).to_parquet(f"{O}/{d}@{side}_{k}.parquet")
        if step == "all":
            for i, m in enumerate(ms): m.b.save_model(f"{O}/pooled_{i}.ubj") if isinstance(m, Tree) else m.booster_.save_model(f"{O}/pooled_{i}.txt")
        print(f"{step} {k} done | {time.time() - t0:.0f}s", flush=True)
    elif step == "second":                                       # second prep | second fold <k> | second all | second test <member> | second join
        part = argv[3]
        if part == "prep":
            oof = lambda n: pd.concat([pd.read_parquet(f"{O}/{n}_{k}.parquet") for k in range(NF)], ignore_index=True); X2, Y2, W2, I2, J2 = [], [], [], [], set(); jobs = [(m, "val", float(c["own"])) for m in c["members"] if m not in c.get("one", [])] + [(d, "val", float(w)) for d, w in c["donors"]] + [(u, "new", float(c["nw"])) for u in c["unseen"]]
            for m, side, wt in jobs:
                t = S.load_table(f"{R}/{m}/{side}"); q = t[["id", "ya", "k"]].merge(oof(m if m in c["members"] else f"{m}@{side}"), on=["id", "ya", "k"], how="left", validate="1:1").q.values; assert np.isfinite(q).all(), (m, side); x = context(t, q); r = rows(t, bad, wt, float(c.get("ww", 0))); o = np.flatnonzero((t.counted & t.paired.notna() & ~t.id.isin(bad)).values); assert len(o) == len(r)
                X2.append(x.values[o]); Y2.append(r.paired.values); W2.append(r._w.values); I2.append(t.id.values[o].astype(str)); J2 |= set(t.id.unique())
                if m in c["members"]: t[["id", "ya", "k"]].assign(q=q).to_parquet(f"{O}/{m}_l1.parquet"); np.save(f"{O}/{m}_ctx.npy", x.values)
            I2 = np.concatenate(I2); ids = np.array(sorted(J2)); fold = pd.Series(np.random.default_rng(1).permutation(len(ids)) % NF, index=ids); fold.to_frame("fold").to_parquet(f"{O}/second_fold.parquet"); np.savez(f"{O}/second.npz", x=np.concatenate(X2), y=np.concatenate(Y2), w=np.concatenate(W2), f=fold.reindex(I2).values.astype(np.int8)); print(f"second pass: {len(I2)} rows, {len(ids)} wells | {time.time() - t0:.0f}s", flush=True)
        elif part in ("fold", "all"):
            z = np.load(f"{O}/second.npz"); k = int(argv[4]) if part == "fold" else -1; a = z["f"] != k; b = fit2(z["x"][a], z["y"][a], z["w"][a]); print(f"{part} {k} fitted | {time.time() - t0:.0f}s", flush=True)
            if part == "all": b.b.save_model(f"{O}/second.ubj")
            else:
                fold = pd.read_parquet(f"{O}/second_fold.parquet").fold
                for m in c["members"]:
                    if m in c.get("one", []): continue
                    i = np.flatnonzero(pd.read_parquet(f"{O}/{m}_l1.parquet", columns=["id"]).id.map(fold).values == k); np.save(f"{O}/{m}_l2_{k}.npy", np.column_stack([i, b.odds(np.load(f"{O}/{m}_ctx.npy")[i])]))
        elif part == "test":
            import xgboost as xgb
            m = argv[4]; b = xgb.Booster(); b.load_model(f"{O}/second.ubj"); t = S.load_table(f"{R}/{m}/test"); q = t[["id", "ya", "k"]].merge(pd.read_parquet(f"{O}/{m}_test.parquet"), on=["id", "ya", "k"], how="left", validate="1:1").q.values; t[["id", "ya", "k"]].assign(q=((q + Tree(b).odds(context(t, q).values)) / 2).astype(np.float32)).to_parquet(f"{O}/{m}_test2.parquet"); print(f"{m} test done | {time.time() - t0:.0f}s", flush=True)
        else:
            for m in c["members"]:
                if m in c.get("one", []): continue
                t = pd.read_parquet(f"{O}/{m}_l1.parquet"); v = np.full(len(t), np.nan)
                for k in range(NF): l = np.load(f"{O}/{m}_l2_{k}.npy"); v[l[:, 0].astype(int)] = l[:, 1]
                assert np.isfinite(v).all(); t["q"] = ((t.q + v) / 2).astype(np.float32); t.to_parquet(f"{O}/{m}_val2.parquet")
            print(f"second pass joined | {time.time() - t0:.0f}s", flush=True)
    elif step == "apply":                                        # pool.py <cfg.json> apply <folder> <table>: the model of all wells at the candidates of another folder
        D, tb = argv[3:5]; d = S.load_table(D); ms = load(O, c); h = float(c.get("share", 1.0)); x = d[F].astype(np.float32); z = np.mean([m.odds(x.values) if isinstance(m, Tree) else lg(m.predict(x)) for m in ms], 0)
        if c.get("two"): import xgboost as xgb; b = xgb.Booster(); b.load_model(f"{O}/second.ubj"); z = (z + Tree(b).odds(context(d, z).values)) / 2
        o = pd.read_parquet(f"{D}/{tb}") if h < 1 else None; z = z if o is None else h * z + (1 - h) * lg(d[["id", "ya", "k"]].merge(o[["id", "ya", "k", "s2"]], on=["id", "ya", "k"], how="left", validate="1:1").s2.fillna(0.0).values); d["s2"] = sg(z + shift(d.id, c)); d.to_parquet(f"{D}/{tb}"); print(f"{D}: {len(d)} candidates scored, share >= 0.35 {(d.s2 >= 0.35).mean():.3f}", flush=True)
    else:
        a = float(c.get("share", 1.0))
        for m, own in c["members"].items():
            for side, q in (("val", pd.read_parquet(f"{O}/{m}_val2.parquet") if c.get("two") and m not in c.get("one", []) else pd.concat([pd.read_parquet(f"{O}/{m}_{k}.parquet") for k in range(NF)], ignore_index=True)), ("test", pd.read_parquet(f"{O}/{m}_test{2 if c.get('two') and m not in c.get('one', []) else ''}.parquet") if os.path.exists(f"{O}/{m}_test.parquet") else None)):
                if q is None: continue
                z = q.q.values.astype(np.float64)
                if a < 1: s = q.merge(pd.read_parquet(f"{R}/{m}/{side}/{own}", columns=["id", "ya", "k", "s2"]), on=["id", "ya", "k"], how="left", validate="1:1").s2.fillna(0.0).values; z = a * z + (1 - a) * lg(s)
                z = z + shift(q.id, c); q[["id", "ya", "k"]].assign(s2=sg(z)).to_parquet(f"{R}/{m}/{side}/{c.get('table', 'cands_s2p.parquet')}")
            print(f"{m}: written", flush=True)


if __name__ == "__main__":
    main(sys.argv)
