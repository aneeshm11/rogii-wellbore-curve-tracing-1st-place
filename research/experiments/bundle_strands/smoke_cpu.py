import sys
sys.path.insert(0, "/workspace/rogii/work")
from lib import ribbon
B = "/workspace/scratch/bundle"
ribbon.main(dict(ckpt=f"{B}/r51_s1000.pt", bucket=True, zoom=3, keep_p=0.05, cores=8, no_preflight=True, device="cpu", crops_table=f"{B}/smoke_regions.parquet", out_dir=f"{B}/smoke_sp", px_budget=2 * 1664 * 1056))
