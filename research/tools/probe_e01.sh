# GPU 0: 17-minute probe between two steps of the running queue (which waits on runs/HOLD_c05_st_ftest):
# held-out dump of the paused ConvNeXt-B run at its step-16000 EMA. It is the only model that does NOT descend from a01r:
# does an independent member of similar strength to the early model add anything in a late fusion? (the early model, an
# ancestor of everything else, added nothing). The answer decides whether the 5 GPU-hours to finish that run are spent.
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-0"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/c05_st/pred_fvall/DONE ] || ! pgrep -u "$(id -u)" -f "scratch/rogii/j/[p]_1796576869_775.sh" > /dev/null; do sleep 10; done; sleep 12
J=$($P tools/mkrun.py predict e01_cnb e16vall "{\"ckpt\":\"$R/e01_cnb/ema_016000.pt\",\"wells\":\"val_all\",\"px_budget\":$((4*1664*1728)),\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05,\"dump_emb\":true}")
bash $L 0 "$T" "$J" < /dev/null; say "e01_cnb@16k held-out dump launched"
until [ -e $R/e01_cnb/pred_e16vall/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/e01_cnb/pred_e16vall/predict.log 2>/dev/null; do sleep 10; done
say "e01_cnb e16vall: $(ls $R/e01_cnb/pred_e16vall/ 2>/dev/null | grep -v part | grep -c 'npz$') wells dumped"
rm -f $R/HOLD_c05_st_ftest; say "hold released"
