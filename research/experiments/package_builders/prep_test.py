"""cells 0-1 of the package notebook, then its data preparation from the raw competition files (what RUN_PREP = True does)"""
import json, sys, time
nb = json.load(open(sys.argv[1])); cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]; g = {"__name__": "__main__"}
for i in (0, 1): exec(compile(cells[i], f"<cell {i}>", "exec"), g)
for s, a in (("prep/parse_ann.py", ()), ("prep/build_store.py", (8,)), ("prep/agree.py", ())): t = time.time(); g["run"](s, *a, log=g["log_of"]("prep")); print(s, f"{time.time() - t:.0f}s", flush=True)
print("PREP DONE", flush=True)
