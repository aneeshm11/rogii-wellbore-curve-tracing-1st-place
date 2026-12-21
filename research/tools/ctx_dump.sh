# GPU 0, between the c06 arm and the resumed e01 run: half-resolution, long-context dump of b12 with the scale-augmented
# model c07_sc (windows of 800 half-size rows = one metric window, 432 half-size rows of context above and below).
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-0"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
until grep -q "FT_ARM c06_mp FINISHED" logs/ft_c06.log 2>/dev/null; do sleep 15; done; sleep 20
J=$($P tools/mkrun.py predict c07_sc h2vall "{\"ckpt\":\"$R/c07_sc/final.pt\",\"wells\":\"val_all\",\"px_budget\":$((4*1664*1728)),\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05,\"shrink\":2,\"pad\":432}")
bash $L 0 "$T" "$J" < /dev/null
until [ -e $R/c07_sc/pred_h2vall/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/c07_sc/pred_h2vall/predict.log 2>/dev/null; do sleep 10; done
say "c07_sc h2vall: $(ls $R/c07_sc/pred_h2vall/ | grep -v part | grep -c 'npz$') wells dumped"
say "CTX DUMP FINISHED"
