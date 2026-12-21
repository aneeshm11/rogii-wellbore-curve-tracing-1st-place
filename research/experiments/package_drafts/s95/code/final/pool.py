import os
import sys, os, time, json; sys.path.insert(0, os.environ["RG_CODE"]); sys.path.insert(0, os.environ["RG_CODE"] + "/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
F = list(S.FEATS); NF = 5
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sg = lambda z: 1 / (1 + np.exp(-z))


def rows(d, bad, w):
    d = d[d.counted & d.paired.notna() & ~d.id.isin(bad)]; x = d[F].astype(np.float32); x["paired"] = d.paired.astype(np.int8).values; x["_w"] = np.float32(w); return x


def fit(q, c): return [lgb.LGBMClassifier(**{**S.LGB, "n_estimators": int(c.get("trees", 800)), "num_leaves": 31, "min_child_samples": 60, **c.get("kw", {}), "random_state": s}).fit(q[F], q.paired, sample_weight=q._w) for s in range(int(c.get("seeds", 1)))]


def score(ms, t): return np.mean([lg(m.predict_proba(t[F].astype(np.float32))[:, 1]) for m in ms], 0).astype(np.float32)


if __name__ == "__main__":
    c = json.load(open(sys.argv[1])); step = sys.argv[2]; R = c["merged"]; O = c["out"]; os.makedirs(O, exist_ok=True); bad = set(open(c["misplaced"]).read().split()) if c.get("misplaced") else set(); t0 = time.time(); views = list(c["members"]) if float(c["own"]) > 0 else []
    if step in ("fold", "all"):
        V = {m: S.load_table(f"{R}/{m}/val") for m in views}; V.update({d: S.load_table(f"{R}/{d}/val") for d, _ in c["donors"]}); wt = {**{m: float(c["own"]) for m in views}, **{d: float(w) for d, w in c["donors"]}}; first = next(iter(V.values())); ids = np.array(sorted(pd.concat([v.id for v in V.values()]).unique())); fold = pd.Series(np.random.default_rng(0).permutation(len(ids)) % NF, index=ids)
        k = int(sys.argv[3]) if step == "fold" else -1; ex = set(fold.index[fold == k]); q = pd.concat([rows(v[~v.id.isin(ex)], bad, wt[m]) for m, v in V.items()] + [rows(S.load_table(f"{R}/{u}/new"), bad, float(c["nw"])) for u in c["unseen"]], ignore_index=True); print(f"{step} {k}: {len(q)} rows | {time.time() - t0:.0f}s", flush=True); ms = fit(q, c); del q; print(f"fitted | {time.time() - t0:.0f}s", flush=True)
        for m in c["members"]:
            if step == "fold": t = V[m] if m in V else S.load_table(f"{R}/{m}/val"); t = t[t.id.isin(ex)]; t[["id", "ya", "k"]].assign(q=score(ms, t)).to_parquet(f"{O}/{m}_{k}.parquet")
            else: t = S.load_table(f"{R}/{m}/test"); t[["id", "ya", "k"]].assign(q=score(ms, t)).to_parquet(f"{O}/{m}_test.parquet")
        if step == "all":
            for i, m in enumerate(ms): m.booster_.save_model(f"{O}/pooled_{i}.txt")
        print(f"{step} {k} done | {time.time() - t0:.0f}s", flush=True)
    elif step == "apply":
        D, tb = sys.argv[3:5]; d = S.load_table(D); ms = [lgb.Booster(model_file=f"{O}/pooled_{i}.txt") for i in range(int(c.get("seeds", 1)))]; d["s2"] = sg(np.mean([lg(m.predict(d[F].astype(np.float32))) for m in ms], 0)); d.to_parquet(f"{D}/{tb}"); print(f"{D}: {len(d)} candidates scored, share >= 0.35 {(d.s2 >= 0.35).mean():.3f}", flush=True)
    else:
        a = float(c.get("share", 1.0))
        for m, own in c["members"].items():
            for side, q in (("val", pd.concat([pd.read_parquet(f"{O}/{m}_{k}.parquet") for k in range(NF)], ignore_index=True)), ("test", pd.read_parquet(f"{O}/{m}_test.parquet") if os.path.exists(f"{O}/{m}_test.parquet") else None)):
                if q is None: continue
                z = q.q.values.astype(np.float64)
                if a < 1: s = q.merge(pd.read_parquet(f"{R}/{m}/{side}/{own}", columns=["id", "ya", "k", "s2"]), on=["id", "ya", "k"], how="left", validate="1:1").s2.fillna(0.0).values; z = a * z + (1 - a) * lg(s)
                q[["id", "ya", "k"]].assign(s2=sg(z)).to_parquet(f"{R}/{m}/{side}/{c.get('table', 'cands_s2p.parquet')}")
            print(f"{m}: written", flush=True)
