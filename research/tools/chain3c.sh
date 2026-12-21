# GPU 3, last block of the day: forward-order test dump of the second-generation distilled model c04_st
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-3"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728))
until [ -e $R/c04_st/final.pt ]; do sleep 10; done
until [ -e $R/c03_long/pred_ftest/DONE ] || grep -q EXCEPTION $R/c03_long/pred_ftest/predict.log 2>/dev/null; do sleep 10; done
sleep 10
J=$($P tools/mkrun.py predict c04_st ftest "{\"ckpt\":\"$R/c04_st/final.pt\",\"wells\":\"test\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
bash $L 3 "$T" "$J" < /dev/null; say "c04_st test dump: forward job launched on GPU 3"
say "chain finished"
