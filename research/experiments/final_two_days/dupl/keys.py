import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, build_test as B; V = B.V; L = V.L
w0 = sorted(V.KM)[5]; w = L.windows_of(w0, V.KM[w0])[0]; print({k: (type(v).__name__, getattr(v, "shape", None), getattr(v, "dtype", None)) for k, v in w.items()}); print(w["lo"][0][:12], w["hi"][0][:12], w["endr"][0][:4] if "endr" in w else None)
p = L.wc_ident(w, tau=.02, **{k: v for k, v in B.V.SPEC.get("dec", {}).items()}) if False else None
import inspect; print(inspect.signature(L.wc_ident)); print(inspect.getsource(L.windows_of)[:900])
