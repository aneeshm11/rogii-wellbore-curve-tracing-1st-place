import sys
sys.path.insert(0, '/workspace/rogii/work')
from lib import infer
cfg = dict(run_dir='/workspace/rogii/work/runs/c07_sc', ckpt='/workspace/rogii/work/runs/c07_sc/final.pt', out_dir='/workspace/scratch/ctxtest/h2',
           wells=[('f8987ec5', None, None), ('f27898ec', None, None)], px_budget=2 * 1664 * 512, cores=8, threads=1, device='cpu', keep_p=0.05, shrink=2, pad=432)
infer.main(cfg)
