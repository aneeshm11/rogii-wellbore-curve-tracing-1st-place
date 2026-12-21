"""runs the package's own keep / drop step (final/pool.py: fold 0 and the model of all wells) on the tables of the final run, output in a separate folder, and compares the scores with those used in the final file"""
import sys, json, time, pathlib, numpy as np, pandas as pd
nb = json.load(open(sys.argv[1])); cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]; g = {"__name__": "__main__"}
for i in range(6): exec(compile(cells[i], f"<cell {i}>", "exec"), g)
used = g["TMP"] / "fx" / "pool"; out = pathlib.Path("/workspace/scratch/repro_run/poolcheck"); out.mkdir(parents=True, exist_ok=True); c = json.load(open(used / "cfg.json")); c["out"] = str(out); (out / "cfg.json").write_text(json.dumps(c)); t0 = time.time(); env = dict(MIN_PROB=0, SUB_NDIGITS=1)
g["wait"](*[g["start"]("final/pool.py", out / "cfg.json", *j, log=g["log_of"]("poolcheck_" + "_".join(map(str, j))), **env) for j in (("fold", 0), ("all",))]); print(f"both fits done in {time.time() - t0:.0f}s", flush=True); bad = 0
for m in c["members"]:
    for s in ("0", "test"):
        a, b = pd.read_parquet(used / f"{m}_{s}.parquet"), pd.read_parquet(out / f"{m}_{s}.parquet"); ok = len(a) == len(b) and (a[["id", "ya", "k"]].values == b[["id", "ya", "k"]].values).all(); d = np.abs(a.q.values - b.q.values) if ok else np.array([np.inf]); bad += (not ok) or d.max() > 1e-4; print(f"{m:16s} {s:5s} {len(a)} candidates | same rows {ok} | largest difference in log-odds {d.max():.2e}", flush=True)
print("POOL CHECK:", "identical" if bad == 0 else f"{bad} tables differ")
