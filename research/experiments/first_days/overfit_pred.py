import sys, torch, json
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer, data
torch.set_num_threads(8)
w = data.wells_table()
tr = w[w.part != "b12"]
tr = tr[tr.W <= 896].sort_values("id").head(6)
wells = [(r.id, float(r.zone_ymin), float(r.zone_ymax)) for r in tr.itertuples()]
print(tr[["id", "W", "H", "mode", "n_curves"]].to_string())
infer.main(dict(device="cpu", ckpt="/workspace/rogii/work/runs/overfit_cpu/last.pt", out_dir="/workspace/rogii/work/runs/overfit_cpu/pred_train6",
                wells=wells, pad=32, px_budget=1 * 1664 * 896, cores=10, keep_p=0.05))
