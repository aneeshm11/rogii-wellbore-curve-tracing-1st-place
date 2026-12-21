import sys
sys.path.insert(0, "/workspace/rogii/work")
from lib import ribbon
B = "/workspace/scratch/bundle"; ck, out = sys.argv[1], sys.argv[2]
ribbon.main(dict(ckpt=ck, by_color=True, zoom=3, keep_p=0.05, cores=8, no_preflight=True, device="cpu", crops_table=f"{B}/crops_exact60.parquet", out_dir=out, px_budget=2 * 1664 * 1056))
