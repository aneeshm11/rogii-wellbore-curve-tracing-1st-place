"""Builds the code folders of the two reproducibility notebooks (tooling only, not shipped).

For every shipped Python file: explicit path rewrites (each asserted to match the expected number of times), then removal of
all comments, docstrings and bare string statements. Safety checks: the stripped file's syntax tree equals the rewritten
file's tree with the same string statements removed, and no '/workspace' path remains.
  python pack.py <out_root>
"""
import ast, io, os, sys, tokenize, shutil, hashlib, json

W = "/workspace/rogii/work"
S = "/workspace/scratch"

E_CODE = 'os.environ["RG_CODE"]'
E_TOOLS = 'os.path.join(os.environ["RG_CODE"], "tools")'

LIB_COMMON = {
    "guard.py": [
        ('SCRATCH = "/workspace/scratch"', 'SCRATCH = os.environ["RG_TMP"]', 1),
        ('MAX_CORES = 10', 'MAX_CORES = int(os.environ.get("RG_MAX_CORES", "10"))', 1),
        ('MAX_RSS_GB = 50.0', 'MAX_RSS_GB = float(os.environ.get("RG_MAX_RSS_GB", "50"))', 1),
        ('RESERVE_GB = 150.0', 'RESERVE_GB = float(os.environ.get("RG_RESERVE_GB", "150"))', 1),
        ('"/workspace/rogii/work/cache/torch"', 'os.path.join(os.environ["RG_WORK"], "cache", "torch")', 1),
        ('"/workspace/rogii/work/cache/hf"', 'os.path.join(os.environ["RG_WORK"], "cache", "hf")', 1),
        ('"/workspace/rogii/work/cache/xdg"', 'os.path.join(os.environ["RG_WORK"], "cache", "xdg")', 1),
        ('"/workspace/rogii/work/cache/mpl"', 'os.path.join(os.environ["RG_WORK"], "cache", "mpl")', 1),
        ('"/workspace/rogii/work/cache/numba"', 'os.path.join(os.environ["RG_WORK"], "cache", "numba")', 1),
    ],
    "imio.py": [
        ('DATA = "/workspace/rogii/data"', 'DATA = os.environ["RG_DATA"]', 1),
        ('root="/workspace/rogii/work/ann/npz"', 'root=os.path.join(os.environ["RG_WORK"], "ann", "npz")', 1),
    ],
    "mt.py": [('"/workspace/rogii/data/metric.py"', 'os.path.join(os.environ["RG_DATA"], "metric.py")', 1)],
    "store.py": [('ROOT = "/workspace/rogii/work/store"', 'ROOT = os.path.join(os.environ["RG_WORK"], "store")', 1)],
    "data.py": [('ANN = "/workspace/rogii/work/ann"', 'ANN = os.path.join(os.environ["RG_WORK"], "ann")', 1)],
    "train.py": [('"/workspace/rogii/work/eda/out/e06_agree.parquet"', 'os.path.join(os.environ["RG_WORK"], "eda", "out", "e06_agree.parquet")', 1)],
}

CPU_FILES = {
    "tools/merge_dumps.py": (f"{W}/tools/merge_dumps.py", [('sys.path.insert(0, "/workspace/rogii/work")', f'sys.path.insert(0, {E_CODE})', 1)]),
    "tools/stage2.py": (f"{W}/tools/stage2.py", [
        ('sys.path.insert(0, "/workspace/rogii/work")', f'sys.path.insert(0, {E_CODE})', 1),
        ('f"/workspace/rogii/work/ann/npz/{wid}.npz"', 'f"{os.environ[\'RG_WORK\']}/ann/npz/{wid}.npz"', 1),
        ('f"/workspace/rogii/data/train_curves_{p}.csv"', 'f"{os.environ[\'RG_DATA\']}/train_curves_{p}.csv"', 4)]),
    "tools/make_sub.py": (f"{W}/tools/make_sub.py", [
        ('sys.path.insert(0, "/workspace/rogii/work")\n', f'sys.path.insert(0, {E_CODE})\n', 1),
        ('sys.path.insert(0, "/workspace/rogii/work/tools")', f'sys.path.insert(0, {E_TOOLS})', 1),
        ('"/workspace/rogii/data/sample_submission.csv"', 'os.path.join(os.environ["RG_DATA"], "sample_submission.csv")', 1)]),
    "tools/rescore_dump.py": (f"{W}/tools/rescore_dump.py", [('sys.path.insert(0, "/workspace/rogii/work")', f'sys.path.insert(0, {E_CODE})', 1)]),
    "tools/fuse_eval.py": (f"{W}/tools/fuse_eval.py", [
        ('sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")',
         f'sys.path.insert(0, {E_CODE}); sys.path.insert(0, {E_TOOLS})', 1),
        ('f"/workspace/rogii/data/train_curves_{p}.csv"', 'f"{os.environ[\'RG_DATA\']}/train_curves_{p}.csv"', 1),
        ('"/workspace/scratch/fuse", exist_ok', 'os.path.join(os.environ["RG_TMP"], "fuse"), exist_ok', 1),
        ('f"/workspace/scratch/fuse/{', 'f"{os.environ[\'RG_TMP\']}/fuse/{', 1)]),
    "tools/fill_table.py": (f"{S}/pkg/fill_table.py", []),
    "bundle/rib_dump.py": (f"{S}/bundle/rib_dump.py", [('sys.path.insert(0, "/workspace/rogii/work")', f'sys.path.insert(0, {E_CODE})', 1)]),
    "bundle/mk_hybrid.py": (f"{S}/bundle/mk_hybrid.py", [
        ("import sys\n", "import os, sys\n", 1),
        ("R = '/workspace/rogii/work/runs/'", 'R = os.path.join(os.environ["RG_WORK"], "runs") + "/"', 1)]),
}

LIB_CPU = ["guard", "imio", "mt", "store", "geom", "data", "targets", "model", "loss", "train", "infer", "ribbon"]


def rewrite(src, rules, name):
    for old, new, n in rules:
        c = src.count(old)
        if c != n:
            raise SystemExit(f"{name}: '{old[:60]}' found {c} times, expected {n}")
        src = src.replace(old, new)
    return src


def _is_str_stmt(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


class DropStr(ast.NodeTransformer):
    def generic_visit(self, node):
        super().generic_visit(node)
        for field in ("body", "orelse", "finalbody"):
            b = getattr(node, field, None)
            if isinstance(b, list) and b and all(isinstance(x, ast.stmt) for x in b):
                nb = [x for x in b if not _is_str_stmt(x)]
                if not nb and field == "body":
                    nb = [ast.Pass()]
                setattr(node, field, nb)
        return node


def strip(src, name):
    tree = ast.parse(src)
    lines = src.split("\n")
    drop = set()
    passes = {}
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            b = getattr(node, field, None)
            if not (isinstance(b, list) and b and all(isinstance(x, ast.stmt) for x in b)):
                continue
            strs = [x for x in b if _is_str_stmt(x)]
            for x in strs:
                first, last = lines[x.lineno - 1], lines[x.end_lineno - 1]
                rest = last[x.end_col_offset:].strip()
                if first[:x.col_offset].strip() or (rest and not rest.startswith("#")):
                    raise SystemExit(f"{name}: string statement shares a line at {x.lineno}")
                drop.update(range(x.lineno, x.end_lineno + 1))
            if strs and len(strs) == len(b):
                if field != "body":
                    raise SystemExit(f"{name}: only strings in {field} at {b[0].lineno}")
                passes[b[0].lineno] = " " * b[0].col_offset + "pass"
    comments = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start[0]] = tok.start[1]
    out = []
    for i, line in enumerate(lines, 1):
        if i in drop:
            if i in passes:
                out.append(passes[i])
            continue
        if i in comments:
            had_code = bool(line[:comments[i]].strip())
            line = line[:comments[i]].rstrip()
            if not had_code:
                continue
        out.append(line.rstrip())
    res, blank = [], 0
    for line in out:
        blank = blank + 1 if not line.strip() else 0
        if blank <= 2:
            res.append(line)
    while res and not res[0].strip():
        res.pop(0)
    text = "\n".join(res).rstrip() + "\n"
    a = ast.dump(DropStr().visit(ast.parse(src)))
    b = ast.dump(ast.parse(text))
    if a != b:
        raise SystemExit(f"{name}: syntax tree changed by stripping")
    if "/workspace" in text:
        raise SystemExit(f"{name}: a /workspace path is left")
    if any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(text).readline)):
        raise SystemExit(f"{name}: comment left")
    return text


def emit(dst, src_text, name, rules=()):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    text = strip(rewrite(src_text, rules, name), name)
    with open(dst, "w") as f:
        f.write(text)
    return hashlib.md5(text.encode()).hexdigest()[:10]


def pack_lib(src_dir, dst_dir, modules, tag):
    os.makedirs(dst_dir, exist_ok=True)
    open(os.path.join(dst_dir, "__init__.py"), "w").close()
    rep = {}
    for m in modules:
        p = os.path.join(src_dir, m + ".py")
        rep[m] = emit(os.path.join(dst_dir, m + ".py"), open(p).read(), f"{tag}/{m}.py", LIB_COMMON.get(m + ".py", []))
    return rep


if __name__ == "__main__":
    out = sys.argv[1]
    kind = sys.argv[2]
    code = os.path.join(out, "code")
    if os.path.exists(code):
        shutil.rmtree(code)
    rep = {"lib": pack_lib(f"{W}/lib", os.path.join(code, "lib"), LIB_CPU, "lib")}
    for rel, (src, rules) in CPU_FILES.items():
        rep[rel] = emit(os.path.join(code, rel), open(src).read(), rel, rules)
    print(json.dumps(rep, indent=1))
