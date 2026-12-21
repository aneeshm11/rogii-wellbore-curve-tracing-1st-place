"""Adds the GPU / preparation side to a notebook's code folder (tooling only, not shipped).
  python pack_gpu.py <notebook folder>
"""
import os, re, sys, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack

R = "/workspace/rogii/work/runs"
W = "/workspace/rogii/work"
S = "/workspace/scratch"

VERSIONS = {
    "v_6957989e": f"{R}/c01_r3/src/xlib_c01_r3",
    "v_6bcabb9e": f"{R}/c03_long/src/xlib_c03_long",
    "v_b816ee96": f"{R}/c05_st/src/xlib_c05_st",
    "v_bccc020f": f"{R}/d10_cst/src/xlib_d10_cst",
    "v_5f4cd7a6": f"{R}/g31_cst/src/xlib_g31_cst_fvall",
    "v_6d102955": f"{R}/r51_rib/src/xlib_r51_rib",
    "v_324c499e": f"{R}/r53_ribc/src/xlib_r53_ribc",
    "v_c47f97b9": f"{R}/r51_rib/src/xlib_rib_r51_1796700082",
    "v_09c3a32b": f"{R}/d10t/src/xlib_d10t",
}
SKIP = {"probe.py", "textread.py", "__init__.py"}
STOP_PATCH = ('                log("STOP:", wd_.reason); break\n',
              '                log("STOP:", wd_.reason); break\n'
              '            if cfg.get("stop_step") and step >= int(cfg["stop_step"]):\n'
              '                log("STOP: stop_step"); break\n')

SCRIPTS = {
    "prep/parse_ann.py": f"{W}/eda/e01_parse_ann.py",
    "prep/build_store.py": f"{W}/prep/p01_build_store.py",
    "prep/agree.py": f"{W}/eda/e06_agree.py",
    "tools/make_pseudo.py": f"{W}/tools/make_pseudo.py",
    "tools/pseudo_merge.py": f"{W}/tools/pseudo_merge.py",
    "bundle/rib_regions.py": f"{S}/bundle/rib_regions.py",
    "bundle/mk_ribbon_table.py": f"{S}/bundle/mk_ribbon_table.py",
    "bundle/mk_ribbon_table_all.py": f"{S}/bundle/mk_ribbon_table_all.py",
    "bundle/strand_colors.py": f"{S}/bundle/strand_colors.py",
}

LIT = re.compile(r"""(?P<pre>[rfRF]?)(?P<q>["'])(?P<body>/workspace/(?:work/rogii|scratch/rogii)[^"'\n]*)(?P=q)""")


def env_expr(body, fstring):
    roots = [("/workspace/rogii/work/tools", "TOOLS"), ("/workspace/rogii/data", "RG_DATA"),
             ("/workspace/rogii/work", "RG_WORK"), ("/workspace/scratch", "RG_TMP")]
    if body == "/workspace/rogii/work" and not fstring:
        return 'os.environ["RG_CODE"]'
    for prefix, var in roots:
        if body == prefix or body.startswith(prefix + "/"):
            rest = body[len(prefix):]
            if var == "TOOLS":
                if rest:
                    raise SystemExit(f"unexpected tools path {body}")
                return 'os.path.join(os.environ["RG_CODE"], "tools")'
            if fstring:
                return "f\"{os.environ['" + var + "']}" + rest + "\""
            return f'os.environ["{var}"]' + (f' + "{rest}"' if rest else "")
    raise SystemExit(f"unmapped path {body}")


def rewrite_paths(src, name):
    def sub(m):
        if m.group("pre").lower() == "r":
            raise SystemExit(f"{name}: raw string path")
        return env_expr(m.group("body"), m.group("pre").lower() == "f")
    out = LIT.sub(sub, src)
    if "import os" not in out and "os.environ" in out:
        out = "import os\n" + out
    return out


def pack_versions(code):
    rep = {}
    root = os.path.join(code, "libv")
    os.makedirs(root, exist_ok=True)
    open(os.path.join(root, "__init__.py"), "w").close()
    for ver, src in VERSIONS.items():
        dst = os.path.join(root, ver)
        os.makedirs(dst, exist_ok=True)
        open(os.path.join(dst, "__init__.py"), "w").close()
        for f in sorted(os.listdir(src)):
            if not f.endswith(".py") or f in SKIP:
                continue
            text = open(os.path.join(src, f)).read()
            rules = [(a, b, text.count(a)) for a, b, _ in pack.LIB_COMMON.get(f, [])]
            if ver == "v_bccc020f" and f == "train.py":
                assert text.count(STOP_PATCH[0]) == 1
                rules.append((STOP_PATCH[0], STOP_PATCH[1], 1))
            text = pack.rewrite(text, rules, f"{ver}/{f}")
            text = rewrite_paths(text, f"{ver}/{f}")
            out = pack.strip(text, f"{ver}/{f}")
            open(os.path.join(dst, f), "w").write(out)
        rep[ver] = sorted(x for x in os.listdir(dst) if x.endswith(".py"))
    return rep


def pack_scripts(code):
    for rel, src in SCRIPTS.items():
        text = rewrite_paths(open(src).read(), rel)
        out = pack.strip(text, rel)
        p = os.path.join(code, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(out)


def placeholder(v):
    if not isinstance(v, str):
        return v
    v = v.replace("/workspace/scratch/a01r_init_r3.pt", "{ART}/models/a01r_init_r3.pt")
    v = re.sub(r"^/workspace/rogii/work/runs/([^/]+)/final\.pt$", r"{RUNS}/\1/final.pt", v)
    v = re.sub(r"^/workspace/rogii/work/runs/([^/]+)$", r"{RUNS}/\1", v)
    v = re.sub(r"^/workspace/rogii/work/pseudo/([^/]+)$", r"{PSEUDO}/\1", v)
    v = re.sub(r"^/workspace/rogii/work/(ribbon_table[^/]*|strand_colors[^/]*)$", r"{ART}/bundle/\1", v)
    if "/workspace" in v:
        raise SystemExit(f"unmapped config path {v}")
    return v


def lib_of(run, sub):
    d = os.path.join(R, run, "src", sub)
    h = os.popen(f"cd {d} && cat $(ls *.py | sort) | md5sum").read()[:8]
    ver = "v_" + h
    assert ver in VERSIONS, (run, sub, ver)
    return ver


LINEAGE = ["c01_r3", "c03_long", "c04_st", "c05_st", "c10_long", "c11_st", "c12_long", "d10_cst", "d11_cst", "d12_cst", "g31_cst", "e22_cst",
           "r51_rib", "r53_ribc", "d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]
STOPPED = {"c12_long": 9947}
MEMBERS = ["d10_cst", "d11_cst", "d12_cst", "g31_cst", "e22_cst", "d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]


def configs(code):
    cdir = os.path.join(code, "configs")
    os.makedirs(cdir, exist_ok=True)
    lin = []
    for m in LINEAGE:
        cfg = json.load(open(os.path.join(R, m, "cfg.json")))
        cfg = {k: (placeholder(v) if not isinstance(v, dict) else {kk: placeholder(vv) for kk, vv in v.items()}) for k, v in cfg.items()}
        if m in STOPPED:
            cfg["stop_step"] = STOPPED[m]
        lin.append({"name": m, "lib": lib_of(m, f"xlib_{m}"), "cfg": cfg})
    json.dump(lin, open(os.path.join(cdir, "lineage.json"), "w"), indent=1)
    dumps = []
    for m in MEMBERS:
        for tag in ("fvall", "ftest"):
            src = open(os.path.join(R, m, f"pred_{tag}.py")).read()
            c = json.loads(re.search(r"CFG = json.loads\('(.*)'\)\n", src).group(1))
            sub = re.search(r'import_module\("([^"]+)\.infer"\)', src).group(1)
            dumps.append({"model": m, "tag": tag, "lib": lib_of(m, sub), "wells": "b12" if tag == "fvall" else "test",
                          "px_budget": c["px_budget"], "cores": c["cores"], "threads": c["threads"], "need_gpu_gb": c["need_gpu_gb"], "keep_p": c["keep_p"]})
    json.dump(dumps, open(os.path.join(cdir, "dumps.json"), "w"), indent=1)
    strands = []
    plan = (("r51_rib", "rib_r51.py", "v_c47f97b9", [("regions_val_d10_ok.parquet", "r51_val", None), ("regions_test_d10_ok.parquet", "r51_test", None)]),
            ("r53_ribc", "ribc_r53.py", "v_5f4cd7a6", [("regions_val_d10_ok.parquet", "r53_val_col", True)]),
            ("r53_ribc", "ribt_r53.py", "v_5f4cd7a6", [("regions_test_d10_ok.parquet", "r53_test_col", True)]))
    for run, f, ver, jobs in plan:
        src = open(os.path.join(R, run, f)).read()
        c = json.loads(re.search(r"CFG = json.loads\('(.*)'\)\n", src).group(1))
        got = c.get("jobs") or [{"crops_table": c["crops_table"], "out_dir": c["out_dir"], "by_color": c.get("by_color")}]
        for table, out, bc in jobs:
            hit = [j for j in got if os.path.basename(j["crops_table"]) == table and os.path.basename(j["out_dir"]) == out.split("_", 1)[1]
                   and j.get("by_color") == bc]
            assert len(hit) == 1, (run, f, table, out, got)
        base = {k: v for k, v in c.items() if k not in ("jobs", "crops_table", "out_dir", "by_color", "ckpt")}
        base["ckpt"] = "{MODELS}/" + run + "/final.pt"
        strands.append({"model": run, "lib": ver, "cfg": base,
                        "jobs": [dict(crops_table="{ART}/bundle/" + t, out=o, **({"by_color": bc} if bc is not None else {})) for t, o, bc in jobs]})
    json.dump(strands, open(os.path.join(cdir, "strands.json"), "w"), indent=1)
    return lin, dumps, strands


if __name__ == "__main__":
    folder = sys.argv[1]
    code = os.path.join(folder, "code")
    for d in ("libv", "prep", "configs"):
        if os.path.exists(os.path.join(code, d)):
            shutil.rmtree(os.path.join(code, d))
    rep = pack_versions(code)
    pack_scripts(code)
    lin, dumps, strands = configs(code)
    print({k: len(v) for k, v in rep.items()})
    print([(x["name"], x["lib"]) for x in lin])
    print(sorted({(d["model"], d["lib"]) for d in dumps}))
    print(json.dumps(strands)[:1500])
