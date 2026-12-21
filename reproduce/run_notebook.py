"""Executes the code cells of a package notebook in order, without Jupyter.

  python reproduce/run_notebook.py <notebook.ipynb> [first cell] [last cell] [--set RUN_PREP=True ...]
"""
import json, re, sys, time, traceback

args = [a for a in sys.argv[1:] if not a.startswith("--") and "=" not in a]
sets = dict(a.split("=", 1) for a in sys.argv[1:] if re.match(r"^[A-Z_]+=", a))
cells = [c for c in json.load(open(args[0]))["cells"] if c["cell_type"] == "code"]
first = int(args[1]) if len(args) > 1 else 0; last = int(args[2]) if len(args) > 2 else len(cells) - 1
g = {"__name__": "__main__"}; t00 = time.time()
for i, c in enumerate(cells):
    if not first <= i <= last: continue
    src = "".join(c["source"])
    for k, v in sets.items(): src = re.sub(rf"^{k} = .*$", f"{k} = {v}", src, flags=re.M)
    t0 = time.time(); print(f"\n===== cell {i} start {time.strftime('%H:%M:%S', time.gmtime())} UTC", flush=True)
    try: exec(compile(src, f"<cell {i}>", "exec"), g)
    except Exception: traceback.print_exc(); print(f"===== cell {i} FAILED after {time.time() - t0:.0f}s", flush=True); sys.exit(1)
    print(f"===== cell {i} done in {time.time() - t0:.0f}s", flush=True)
print(f"\n===== NOTEBOOK DONE in {time.time() - t00:.0f}s", flush=True)
