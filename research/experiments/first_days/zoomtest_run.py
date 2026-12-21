import sys
sys.path.insert(0, '/workspace/rogii/work')
from lib import infer
for name, zoom in (('z2', 2), ('z1', 1)):
    cfg = dict(run_dir='/workspace/rogii/work/runs/c03_long', ckpt='/workspace/rogii/work/runs/c03_long/final.pt', out_dir=f'/workspace/scratch/zoomtest/{name}',
               wells=[('fa9f6fd6', None, None), ('f27898ec', None, None)], px_budget=1664 * 1856, cores=8, threads=1, device='cpu', keep_p=0.05, zoom=zoom)
    infer.main(cfg)
