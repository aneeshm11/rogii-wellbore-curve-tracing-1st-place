import sys, torch
sys.path.insert(0, "/workspace/rogii/work")
from lib import train
torch.set_num_threads(8)
cfg = dict(exp="overfit_cpu", run_dir="/workspace/rogii/work/runs/overfit_cpu", device="cpu", backbone="convnext_atto", pretrained=True,
           crop_h=256, px_budget=2 * 256 * 896, workers=2, n_query=16, dec_layers=3, enc_layers=1, steps=500, warmup=20, lr=3e-4, bb_mult=1.0,
           log_every=20, ckpt_every=500, val_every=0, cores=10, accum=1, max_bs=4, ema=0.99, blend=0.0,
           debug_wells=dict(max_w=896, n=6), p_gray=0.0, p_bw=0.0)
train.main(cfg)
