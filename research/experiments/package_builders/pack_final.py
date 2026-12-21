"""Packs the scripts of the final stages (repeated tracks, agreement / confidence sidecars, rankers, selectors, build) into <code folder>/final (tooling only).
  python pack_final.py <code folder>"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack
S = "/workspace/scratch"
FILES = {"period.py": "dup", "make_masked.py": "dup", "mask_score.py": "dup", "gate.py": "dup", "gate_table.py": "dup", "localrep2.py": "dup", "exact_rep.py": "dup", "repfix.py": "g1", "variants_g1.py": "g1", "build_test.py": "g1", "l1lib.py": "diag/L1_metric", "rowdiag.py": "fx",
         "alt_side.py": "fx", "conf_side.py": "fx", "rk_feat.py": "fx", "rk_lab.py": "fx", "rk_train2.py": "fx", "rk_pred.py": "fx", "th_feat.py": "fx", "th_train.py": "fx", "alt_var.py": "fx", "alt_tab.py": "fx", "alt_sel.py": "fx",
         "join_tab2.py": "fx", "join_sel2.py": "fx", "fastbuild.py": "fx", "strip_tab5.py": "fx", "strip_sel7.py": "fx", "strip_sel8.py": "fx", "pool.py": "fx", "inkall.py": "fx", "km_from_dump.py": "fx"}
CODE, TMP, WORK, DATA = 'os.environ["RG_CODE"]', 'os.environ["RG_TMP"]', 'os.environ["RG_WORK"]', 'os.environ["RG_DATA"]'
W = "/workspace/rogii/work"
LIT = re.compile(r"""(?P<pre>f?)(?P<q>["'])(?P<body>/workspace[^"'\n]*)(?P=q)""")


def target(body, name):
    if body in (f"{S}/g1", f"{S}/fx", f"{S}/diag/L1_metric"): return CODE, "/final"
    if body == W: return CODE, ""
    if body == f"{W}/tools": return CODE, "/tools"
    if re.fullmatch(re.escape(f"{S}/fx/") + r"\w+\.py", body): return CODE, "/final/" + body.rsplit("/", 1)[1]
    for p, v, r in ((f"{W}/runs", WORK, "/runs"), ("/workspace/rogii/data", DATA, ""), (f"{S}/fx", TMP, "/fx"), (f"{S}/dup", TMP, "/dup"), (f"{S}/g1/res", TMP, "/g1res"), (f"{S}/dec", TMP, "/dec"),
                    (f"{S}/diag/shared", TMP, "/unused"), ("/workspace/rogii/subs", TMP, "/unused")):
        if body == p or body.startswith(p + "/"): return v, r + body[len(p):]
    raise SystemExit(f"{name}: unmapped path {body}")


def convert(src, name):
    if name == "l1lib.py":
        a = f'OUT = "{S}/diag/L1_metric"'; assert src.count(a) == 1; src = src.replace(a, f'OUT = "{S}/fx/l1"')
    def sub(m):
        var, rest = target(m.group("body"), name)
        if m.group("pre"): return "f\"{os.environ['" + var.split('"')[1] + "']}" + rest + '"'
        return var + (f' + "{rest}"' if rest else "")
    out = []
    for line in src.split("\n"):                                 # nested quotes inside f-strings are handled by hand
        if "dec/G1_{spec['tag']}" in line: line = line.replace(f'f"{S}/dec/G1_{{spec[\'tag\']}}_0.35.parquet"', f'{TMP} + "/dec_" + spec["tag"] + ".parquet"')
        out.append(LIT.sub(sub, line))
    src = "\n".join(out)
    return "import os\n" + src if not re.match(r"\s*import os", src) else src


if __name__ == "__main__":
    dst = os.path.join(sys.argv[1], "final"); os.makedirs(dst, exist_ok=True)
    for f, d in FILES.items():
        raw = open(f"{S}/{d}/{f}").read(); text = pack.strip(convert(raw, f), f); open(os.path.join(dst, f), "w").write(text); compile(text, f, "exec")
    left = [f for f in FILES if "aneesh" in open(os.path.join(dst, f)).read()]; assert not left, left
    print(len(FILES), "files packed,", sum(len(open(os.path.join(dst, f)).read().splitlines()) for f in FILES), "lines, no comment, no machine path")
