"""Executes a package notebook like run_nb.py, but re-uses finished results of an identical earlier run that prep_quick.sh has put in place (tooling only, not shipped).
  python run_nb_quick.py <notebook.ipynb> [first cell] [last cell]      env QUICK_X09=1: also skips the edge tables of the unseen wells"""
import os, sys, json, time, traceback, re, subprocess
nb = json.load(open(sys.argv[1])); cells = [c for c in nb["cells"] if c["cell_type"] == "code"]; a = int(sys.argv[2]) if len(sys.argv) > 2 else 0; b = int(sys.argv[3]) if len(sys.argv) > 3 else len(cells) - 1; g = {"__name__": "__main__"}; t00 = time.time()


class Done:
    def __init__(self, info): self.info = info; self.fh = subprocess.DEVNULL; self.returncode = 0
    def wait(self): return 0


def skip(script, args):
    s = " ".join(map(str, args))
    if script in ("final/inkall.py", "final/period.py", "final/localrep2.py", "final/exact_rep.py", "final/make_masked.py"): return True
    if script == "final/pool.py" and len(args) > 1 and args[1] in ("fold", "all", "second"): assert os.path.exists(f"{g['TMP']}/fx/pool/" + (f"s28s_d12t_{args[2]}.parquet" if args[1] == "fold" else "s28s_d12t_test.parquet" if args[1] == "all" else "s28s_d12t_test2.parquet")); return True
    if "_fmask/test" in s and (script == "tools/merge_dumps.py" or (script == "tools/stage2.py" and args[0] in ("tpart", "tmerge"))): return True
    if os.environ.get("QUICK_X09") == "1" and re.search(r"(merged/x09/new|fs/x09_new|rd_x09|strip_tab_x09|km_x09)", s) and script in ("tools/stage2.py", "tools/rescore_dump.py", "final/km_from_dump.py", "final/rowdiag.py", "final/strip_tab5.py"): return "tpart" not in s and "tmerge" not in s
    return False


from concurrent.futures import ThreadPoolExecutor
DRY = os.environ.get("DRY") == "1"


def par(chains, width):
    """chains of statements: the statements of one chain run one after another, the chains side by side"""
    def go(nm, st):
        for l in st:
            t1 = time.time(); print(f"  [{nm}] start {time.strftime('%H:%M:%S', time.gmtime())} {l.strip()[:110]}", flush=True)
            if not DRY: exec(compile(l, f"<{nm}>", "exec"), g)
            print(f"  [{nm}] done in {time.time() - t1:.0f}s", flush=True)
    with ThreadPoolExecutor(width) as ex:
        for f in [ex.submit(go, nm, st) for nm, st in chains.items()]: f.result()


def special(i, src):
    """side-by-side execution of independent steps; returns False when the cell has to run as it is"""
    L = src.split("\n")
    if i == 10:
        a = [l for l in L if l.startswith("F24, F24_VAL = fuse(")]; b = [l for l in L if l.startswith("F52, F52_VAL = fuse(")]; assert len(a) == len(b) == 1; exec(compile("\n".join(l for l in L if l not in a + b), "<cell 10>", "exec"), g); par({"s24": a, "s52": b}, 2); return True
    if i == 12:
        x, y = next(k for k, l in enumerate(L) if l.startswith("t0 = time.time()")), next(k for k, l in enumerate(L) if l.startswith('print(f"row, stretch')); exec(compile("\n".join(L[:x + 1]), "<cell 12a>", "exec"), g); body = [l for l in L[x + 1:y] if l.strip()]; asg = [l for l in body if not l.startswith(("run(", "shards("))]; assert all(l.startswith("CONF_VAL") for l in asg), asg
        for l in asg: exec(compile(l, "<cell 12b>", "exec"), g)
        body = [l for l in body if l not in asg]; test = [l for l in body if "T1" in l]; val = [l for l in body if l not in test]; assert all('"test"' in l or "_t\"" in l or "rtest" in l for l in test), test; par({"held-out": val, "test": test}, 2); exec(compile("\n".join(L[y:]), "<cell 12c>", "exec"), g); return True
    if i == 13:
        y = next(k for k, l in enumerate(L) if l.startswith("for nm in (")); jobs = []; real = g["run"]; g["run"] = lambda *a, **k: jobs.append((a, k)); exec(compile("\n".join(L[:y]), "<cell 13a>", "exec"), g); g["run"] = real; G = {}
        for a, k in jobs:
            q = str(a[0]); key = f"{os.path.basename(q)} {os.path.basename(str(a[2] if 'rk_pred' in q else a[3]))}" if False else (("rk", str(a[4])) if "rk_train2" in q else ("rk", os.path.basename(str(a[2]))[1:]) if "rk_pred" in q else (os.path.basename(q), os.path.basename(str(a[2])))); G.setdefault(key, []).append((a, k))
        def go(v):
            for a, k in v:
                t1 = time.time(); print(f"  start {time.strftime('%H:%M:%S', time.gmtime())} {a[0]} {os.path.basename(str(a[2]))}", flush=True)
                if not DRY: real(*a, **k)
                print(f"  {a[0]} {os.path.basename(str(a[2]))} done in {time.time() - t1:.0f}s", flush=True)
        with ThreadPoolExecutor(5) as ex:
            for f in [ex.submit(go, v) for v in G.values()]: f.result()
        exec(compile("\n".join(L[y:]), "<cell 13b>", "exec"), g); return True
    return False


for i, c in enumerate(cells):
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]; t0 = time.time()
    if i > b or (i < a and i > 5 and i != 7): continue
    if i == 7: x = 'F24, F24_VAL = fuse("s24_fuse5g", S24, val=True)'; assert src.count(x) == 1; src = src.replace(x, "F24 = F24_VAL = None")
    print(f"\n===== cell {i} start {time.strftime('%H:%M:%S', time.gmtime())} UTC", flush=True)
    try:
        if not special(i, src): exec(compile(src, f"<cell {i}>", "exec"), g)
        if i == 1:
            g["_start"] = g["start"]
            def start(script, *args, _g=g, **kw):
                if skip(script, args): print("  re-used:", script, " ".join(os.path.basename(str(v)) for v in args)[:80], flush=True); return Done((script, args, None))
                return _g["_start"](script, *args, **kw)
            g["start"] = start
        if i == 5:
            def have(pn): return all(os.path.exists(f"{g['WORK']}/runs/merged/{pn}/{w}/{t}") for w in ("val", "test") for t in ("cands.parquet", "cands_s2h.parquet" if "r53f" in pn else "cands_s2.parquet"))
            def pipeline(pn, models): assert have(pn), pn; print("  re-used: keep / drop pipeline", pn, flush=True)
            g["pipeline"] = pipeline; g["transplant"] = lambda *q: print("  re-used: transplant", *q, flush=True); g["hybrid"] = lambda *q: print("  re-used: hybrid", *q, flush=True)
    except Exception:
        traceback.print_exc(); print(f"===== cell {i} FAILED after {time.time() - t0:.0f}s", flush=True); sys.exit(1)
    print(f"===== cell {i} done in {time.time() - t0:.0f}s", flush=True)
print(f"\n===== NOTEBOOK DONE in {time.time() - t00:.0f}s", flush=True)
