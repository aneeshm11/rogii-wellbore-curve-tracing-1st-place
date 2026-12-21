import sys, json
sys.path.insert(0, '/workspace/rogii/work')
from lib import infer, data
w = data.wells_table(); v = w[(w.part == 'b12') & (w.H <= 13000) & (w.W <= 1100) & (w.n_curves >= 3)].sort_values('id').head(2)
tr = w[(w.part == 'b03') & (w.H <= 13000) & (w.W <= 1100) & (w.n_curves >= 3)].sort_values('id').head(1)
print('val wells', v.id.tolist(), 'train wells', tr.id.tolist(), flush=True)
for name, d in (('val', v), ('tr', tr)):
    cfg = dict(run_dir='/workspace/rogii/work/runs/c03_long', ckpt='/workspace/rogii/work/runs/c03_long/final.pt', out_dir=f'/workspace/scratch/embtest3/{name}',
               wells=[(i, None, None) for i in d.id], px_budget=1664 * 1728, cores=8, threads=1, device='cpu', keep_p=0.01, dump_emb=True, dump_thr=[0.3, 0.4, 0.6, 0.7])
    infer.main(cfg)
