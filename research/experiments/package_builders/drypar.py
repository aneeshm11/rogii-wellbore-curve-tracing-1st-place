import os, json, sys
os.environ["DRY"] = "1"; src = open("/workspace/scratch/repro_tools/run_nb_par.py").read(); head = src[:src.index("for i, c in enumerate(cells):\n")]; sys.argv = ["x", "/workspace/rogii/repro/final_s95b/rogii_final_s95b.ipynb"]; ns = {}; exec(compile(head, "par", "exec"), ns); g = ns["g"]; cells = ns["cells"]
from pathlib import Path
import time
T = Path("/workspace/scratch/dry"); g.update(TMP=T, WORK=T, DATA=T, CODE=T, OUT=T, FX=T / "fx", DUP=T / "dup", FE={}, F24=T / "f24", F24_VAL=T / "f24v", F52=T / "f52", F52_VAL=T / "f52v", S24=[("a", "b", "c", 1)], MISPLACED=T / "m", X_DUMPS=[], MORE_WELLS={}, UNSEEN={}, json=json, time=time, log_of=lambda n: str(T / n), run=lambda *a, **k: None, start=lambda *a, **k: None, wait=lambda *a: None, fuse=lambda *a, **k: (1, 2), pd=None, OLD_DEC="")
for i in (10, 12): print("cell", i); ns["special"](i, "".join(cells[i]["source"]))
src = "".join(cells[13]["source"]); src = src[:src.index("for nm in (")] + "for nm in ():\n    pass\n"; print("cell 13"); ns["special"](13, src)
