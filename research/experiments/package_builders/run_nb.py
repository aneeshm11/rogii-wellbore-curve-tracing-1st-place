"""Executes the code cells of a notebook in order in one namespace (tooling only, not shipped).
  python run_nb.py <notebook.ipynb> [first_cell] [last_cell]
"""
import os, sys, json, time, traceback

nb = json.load(open(sys.argv[1]))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
b = int(sys.argv[3]) if len(sys.argv) > 3 else len(cells) - 1
g = {"__name__": "__main__"}
t00 = time.time()
for i, c in enumerate(cells):
    if i < a or i > b:
        continue
    if str(i) in os.environ.get("SKIP", "").split(","):
        print(f"===== cell {i} skipped (results of an identical earlier run are in place)", flush=True)
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    t0 = time.time()
    print(f"\n===== cell {i} start {time.strftime('%H:%M:%S', time.gmtime())} UTC", flush=True)
    try:
        exec(compile(src, f"<cell {i}>", "exec"), g)
    except Exception:
        traceback.print_exc()
        print(f"===== cell {i} FAILED after {time.time() - t0:.0f}s", flush=True)
        sys.exit(1)
    print(f"===== cell {i} done in {time.time() - t0:.0f}s", flush=True)
print(f"\n===== NOTEBOOK DONE in {time.time() - t00:.0f}s", flush=True)
