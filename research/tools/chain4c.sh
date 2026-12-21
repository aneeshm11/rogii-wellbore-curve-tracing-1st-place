# GPU 4, last block of the day: second-generation distilled model c04_st (c03_long final + pseudo-labels of the
# submitted merged pipeline), its held-out dump, then help with its test dump from the other end of the list
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-4"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728))
until [ -e $R/c03_long/pred_fvall/DONE ] || grep -q -E "EXCEPTION" $R/c03_long/pred_fvall/predict.log 2>/dev/null; do sleep 10; done
sleep 20
J=$($P tools/mkrun.py train c04_st "{\"backbone\":\"convnext_small\",\"steps\":2400,\"lr\":6e-5,\"warmup\":150,\"workers\":6,\"val_every\":0,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":400,\"log_every\":50,\"seed\":7,\"crop_h\":1024,\"px_budget\":$((9*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":1.0,\"init\":\"$R/c03_long/final.pt\",\"pseudo\":\"/workspace/rogii/work/pseudo/s04m_h06_l02\"}")
bash $L 4 "$T" "$J" < /dev/null; say "c04_st training launched"
until grep -q -E "=== done at step|EXCEPTION" $R/c04_st/train.log 2>/dev/null; do sleep 15; done
if ! grep -q "=== done at step" $R/c04_st/train.log; then say "c04_st FAILED: $(grep -A4 EXCEPTION $R/c04_st/train.log | tail -1 | cut -c1-160)"; exit 1; fi
say "c04_st finished"; cp $R/c04_st/last.pt $R/c04_st/final.pt.tmp && mv $R/c04_st/final.pt.tmp $R/c04_st/final.pt; sleep 20
J=$($P tools/mkrun.py predict c04_st fvall "{\"ckpt\":\"$R/c04_st/final.pt\",\"wells\":\"val_all\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
bash $L 4 "$T" "$J" < /dev/null; until [ -e $R/c04_st/pred_fvall/DONE ] || grep -q EXCEPTION $R/c04_st/pred_fvall/predict.log 2>/dev/null; do sleep 10; done; say "c04_st fvall: $(ls $R/c04_st/pred_fvall/*.npz | wc -l) wells"
sleep 15
WL=$($P -I -c "
import sys, json
sys.path.insert(0, '/workspace/rogii/work')
from lib import data
t = data.test_table().sort_values('id')
print(json.dumps([[i, None, None] for i in t.id.values[::-1]]))")
J=$($P tools/mkrun.py predict c04_st ftest "{\"ckpt\":\"$R/c04_st/final.pt\",\"wells\":$WL,\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
bash $L 4 "$T" "$J" < /dev/null; say "c04_st test dump: reverse-order job launched on GPU 4"
# the test dump is complete when all 1000 wells are written and nothing is half-written; only then the pipelines may read it
until [ "$(ls $R/c04_st/pred_ftest/ 2>/dev/null | grep -v part | grep -c 'npz$')" = "1000" ]; do sleep 10; done; sleep 45
mkdir -p $R/c04_st/pred_ftest_all; for f in $R/c04_st/pred_ftest/*.npz; do case "$f" in *.part.npz) ;; *) ln -sf "$f" $R/c04_st/pred_ftest_all/$(basename "$f");; esac; done
[ "$(ls $R/c04_st/pred_ftest_all | grep -c 'npz$')" = "1000" ] && touch $R/c04_st/pred_ftest_all/DONE && say "c04_st test dump complete (1000 wells)"
say "chain finished"
