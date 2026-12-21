"""only the build cell (14) of a package notebook on the finished intermediate results of its work / tmp folders: definitions from cells 0-5 and 7, the needed assignments of cells 11-13, then cell 14 (tooling only)"""
import sys, json, ast, time
nb = json.load(open(sys.argv[1])); cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]; g = {"__name__": "__main__"}


def pick(src, names):
    t = ast.parse(src); L = src.split("\n"); out = []
    for n in t.body:
        if isinstance(n, ast.Assign):
            tg = [x.id for a in n.targets for x in (a.elts if isinstance(a, ast.Tuple) else [a]) if isinstance(x, ast.Name)]
            if set(tg) & set(names): out.append("\n".join(L[n.lineno - 1:n.end_lineno]))
    return "\n".join(out)


for i in range(6): exec(compile(cells[i], f"<cell {i}>", "exec"), g)
x = 'F24, F24_VAL = fuse("s24_fuse5g", S24, val=True)'; assert cells[7].count(x) == 1; exec(compile(cells[7].replace(x, ""), "<cell 7>", "exec"), g); T = g["TMP"] / "fs"
g.update(F24=T / "s24p" / "mtest" / "d", F24_VAL=T / "s24p" / "mval" / "d", F52=T / "s52p" / "mtest" / "d", F52_VAL=T / "s52p" / "mval" / "d", FC=T / "single_copy" / "mtest" / "d"); assert all((g[k] / "fused.parquet").exists() for k in ("F24", "F24_VAL", "F52", "F52_VAL", "FC"))
for i, names in ((11, ("FX", "DUP", "FE")), (12, ("TE",)), (13, ("SPLIT_CUT",))):
    s = pick(cells[i], names); print(f"cell {i}:", s[:700], flush=True); exec(compile(s, f"<cell {i}>", "exec"), g)
    if i == 11:
        L = cells[i].split("\n"); u = ["\n".join(L[n.lineno - 1:n.end_lineno]) for n in ast.parse(cells[i]).body if (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, "attr", "") == "update") or (isinstance(n, ast.Assign) and any(isinstance(x, ast.Subscript) for x in n.targets))]; assert len(u) == 3, u
        for q in u: print("cell 11 setting:", q, flush=True); exec(compile(q, "<cell 11>", "exec"), g)
        import os; assert os.path.exists(os.environ["RF_EXACT"]) and g["BASE_ENV"]["RF_EXACT"] == os.environ["RF_EXACT"]
t0 = time.time(); exec(compile(cells[14], "<cell 14>", "exec"), g); print(f"===== build cell done in {time.time() - t0:.0f}s", flush=True)
