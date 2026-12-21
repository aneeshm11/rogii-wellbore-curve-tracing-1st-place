# GPU 2 queue: (training-well dumps running) -> plain fine-tune control -> self-training fine-tune (pseudo-labelled b12 + test)
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-2"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
wait_file() { until [ -e "$1" ] || { [ -n "${2:-}" ] && grep -q -E "EXCEPTION|STOP:" "$2" 2>/dev/null; }; do sleep 10; done; [ -e "$1" ]; }
wait_file $R/a01r_s1024/pred_e12tr/DONE $R/a01r_s1024/pred_e12tr/predict.log && say "training-well dumps done" || say "training-well inference FAILED"
sleep 45
BIG=$((4*1664*1728))
FT='"backbone":"convnext_small","steps":3000,"lr":5e-5,"warmup":200,"workers":6,"val_every":1000,"val_batches":30,"max_bs":24,"min_agree":0.5,"ckpt_every":500,"log_every":50,"seed":3,"w_zone":1.0,"w_end":1.0,"crop_h":1024,"px_budget":'$((9*1024*1728))',"init":"'$R'/a01r_s1024/final.pt"'
ft() {   # name, extra json
  J=$($P tools/mkrun.py train $1 "{$FT$2}")
  bash $L 2 "$T" "$J"; until grep -q -E "=== done at step|EXCEPTION" $R/$1/train.log 2>/dev/null; do sleep 20; done
  if grep -q "=== done at step" $R/$1/train.log; then say "$1 finished"; else say "$1 FAILED: $(grep -A3 EXCEPTION $R/$1/train.log | tail -1 | cut -c1-160)"; return 1; fi
  sleep 30
  J=$($P tools/mkrun.py predict $1 vall "{\"ckpt\":\"$R/$1/last.pt\",\"wells\":\"val_all\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30}")
  bash $L 2 "$T" "$J"; wait_file $R/$1/pred_vall/DONE $R/$1/pred_vall/predict.log && say "$1 whole-scan validation dumps done" || say "$1 inference FAILED"
  sleep 30
}
ft d00_ft_plain ''
ft d03_ft_pseudo ',"pseudo":"/workspace/rogii/work/pseudo/e12_h06_l02"'
say "chain finished"
