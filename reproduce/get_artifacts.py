"""Downloads the published data from Hugging Face and unpacks it into the folder layout that the packages expect.

  python reproduce/get_artifacts.py <target folder> [--what cpu|gpu|train|final_stage|intermediate|all] [--version final|s75|s82] [--source <local copy of the dataset>]

  --version    s75 / s82: the older single-copy predictions that packages/s75 and packages/s81_s82 were built with

  cpu          raw predictions, bundle strands, id lists       -> rebuild the final file on a CPU (about 12 GB)
  gpu          + the 24 models                                  -> also run the tracing models yourself
  train        + the pseudo-label sets                          -> also train the lineage again
  final_stage  test-side results and learned models of the final run (inspection, quick experiments)
  intermediate merged candidates of every model and the members of the fusions (skips the slowest part of the rebuild)
"""
import argparse, os, shutil, sys, tarfile

REPO = "aneeshm44/rogii-wellbore-curve-tracing-1st-place"
SETS = {"cpu": ["dumps/*", "bundle/*", "extra/*"], "gpu": ["models/*"], "train": ["pseudo/*"], "final_stage": ["final_stage/*"], "intermediate": ["intermediate/*"]}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("target"); a.add_argument("--what", default="cpu", choices=["cpu", "gpu", "train", "final_stage", "intermediate", "all"]); a.add_argument("--source", default=None); a.add_argument("--version", default="final", choices=["final", "s75", "s82"])
    a = a.parse_args(); os.makedirs(a.target, exist_ok=True)
    chain = {"cpu": ["cpu"], "gpu": ["cpu", "gpu"], "train": ["cpu", "gpu", "train"], "final_stage": ["final_stage"], "intermediate": ["intermediate"], "all": list(SETS)}[a.what]
    pat = [p for s in chain for p in SETS[s]] + ([f"dumps_versions/{a.version}/*"] if a.version != "final" and "cpu" in chain else [])
    if a.source: src = a.source
    else:
        from huggingface_hub import snapshot_download
        src = snapshot_download(REPO, repo_type="dataset", allow_patterns=pat, local_dir=os.path.join(a.target, "_download"))
    for top in sorted({p.split("/")[0] for p in pat} - {"dumps_versions"}):
        for d, _, fs in os.walk(os.path.join(src, top)):
            for f in sorted(fs):
                p = os.path.join(d, f); rel = os.path.relpath(p, src)
                if f.endswith(".tar"):
                    out = a.target if top not in ("final_stage", "intermediate") else os.path.join(a.target, top)
                    with tarfile.open(p) as t: t.extractall(out, filter="data")
                    print("unpacked", rel, flush=True)
                else:
                    q = os.path.join(a.target, rel); os.makedirs(os.path.dirname(q), exist_ok=True)
                    if not os.path.exists(q): shutil.copy2(p, q)
    if a.version != "final" and "cpu" in chain:
        vd = os.path.join(src, "dumps_versions", a.version)
        for f in sorted(os.listdir(vd)):
            m = f.split("__")[0]; shutil.rmtree(os.path.join(a.target, "dumps", m, "pred_fmask"), ignore_errors=True)
            with tarfile.open(os.path.join(vd, f)) as t: t.extractall(a.target, filter="data")
            print("version", a.version, "of", m, "pred_fmask", flush=True)
    ps = os.path.join(a.target, "pseudo", "s24_carve")
    if os.path.isdir(ps):
        import pandas as pd
        w = pd.read_parquet(f"{ps}/wells.parquet"); w["part"] = w.src.map({"test": "ptest", "val": "pval"}); t = f"{ps}_t"; os.makedirs(t, exist_ok=True); w.to_parquet(f"{t}/wells.parquet")
        if not os.path.exists(f"{t}/npz"): os.symlink("../s24_carve/npz", f"{t}/npz")
    print("ready:", os.path.abspath(a.target), sorted(x for x in os.listdir(a.target) if not x.startswith("_")))


if __name__ == "__main__":
    main()
