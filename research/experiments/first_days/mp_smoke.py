import sys
sys.path.insert(0, '/workspace/rogii/work')
from lib import train
cfg = dict(exp='mp_smoke', run_dir='/workspace/scratch/mp_smoke', backbone='convnext_atto', pretrained=False, steps=4, lr=1e-4, warmup=2, workers=2, val_every=0,
           max_bs=4, min_agree=0.5, ckpt_every=100, log_every=1, seed=1, crop_h=256, px_budget=2 * 256 * 896, dup_iou=0, w_mult=0.0, w_zone=1.0, w_end=1.0, mp_k=4, w_mp=1.0,
           debug_wells=dict(n=6, max_w=900), device='cpu', cores=8, resume=False)
train.main(cfg)
