#!/usr/bin/env bash
# 12-19: after the independent model i02_s201 finishes: dumps (held-out + test, side by side on GPU 2) -> single pipeline ->
# held-out fusions with the six test-adapted members (weights 2 / 6 / 12) and with the s24 family for 1-bit -> stroke-frame scores.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; G=/workspace/scratch/g1; X=/workspace/scratch/gpu2
L=/workspace/launch.sh; TAG="gpu-host-2"; E=i02_s201; PY=/workspace/env/bin/python
say() { echo "$(date -u +%H:%M:%S) $*"; }
S35='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}'
# 1) end of training (or an explicit checkpoint named in USE_CKPT)
until grep -q "=== done at step" $R/$E/train.log 2>/dev/null || [ -s $X/USE_CKPT ]; do sleep 30; done
CK=$R/$E/ema_030000.pt; [ -s $X/USE_CKPT ] && CK=$(cat $X/USE_CKPT)
[ -e "$CK" ] || CK=$(ls -1 $R/$E/ema_*.pt | tail -1)
say "training ended: $(tail -1 $R/$E/train.log | cut -c1-120) | checkpoint $CK"
sleep 20
# 2) dumps
for t in fvall ftest; do
  if [ ! -e $R/$E/pred_$t/DONE ]; then
    wells=test; [ $t = fvall ] && wells=val_all
    $PY tools/mkrun.py predict $E $t "{\"ckpt\": \"$CK\", \"wells\": \"$wells\", \"px_budget\": 11501568, \"cores\": 8, \"threads\": 3, \"need_gpu_gb\": 30, \"keep_p\": 0.05}" > /dev/null
    nohup bash $L 2 "$TAG" $R/$E/pred_$t.py > $X/qsub_$t.out 2>&1 &
    say "dump $t submitted"; sleep 30
  fi
done
until [ -e $R/$E/pred_fvall/DONE ]; do sleep 20; done; say "held-out dump done"
# 3) single pipeline, held-out side first
PN=s60s_i02 MEMBERS="$E" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_s60s_i02.log 2>&1
say "single i02: $(grep -h 'held-out CV' $W/logs/pipe_s60s_i02.log | tail -1 | cut -c1-170)"
# 4) held-out fusions, two at a time
fz() { NAME=$1 MF=$K/mf_$1.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$1.log 2>&1; say "fusion $1 (held-out, plain decode): $(grep -h -E '^\[fused\]' $W/logs/fs_$1.log | cut -c1-170)"; }
fz s60_w2 & fz s60_w6 & wait; fz s60_w12 & fz s61_bw1 & wait; fz s61_bw3
say "reference six-member fusion:        $(grep -h -E '^\[fused\]' $W/logs/fs_s52a_1.log | cut -c1-170)"
# 5) stroke-frame scores (per-mode: 1-bit from s24 unless stated)
for n in s60_w2 s60_w6 s60_w12; do
  Z=/workspace/scratch/fs/$n/mval/d; wts=$(grep -v '^#' $K/mf_$n.txt | grep '|' | cut -d'|' -f8 | paste -sd, -)
  FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$X/fw_$n.log bash cpu.sh 8 tools/fuse_eval.py $Z "{\"fused\":[$wts]}"
  G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/var_$n.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"PM_$n\",$S35}]"
  say "STROKE FRAME $n: $(grep -v -i warn $X/var_$n.log | grep rew | tail -1 | cut -c1-150)"
done
for n in s61_bw1 s61_bw3; do
  Z=/workspace/scratch/fs/$n/mval/d; wts=$(grep -v '^#' $K/mf_$n.txt | grep '|' | cut -d'|' -f8 | paste -sd, -)
  FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$X/fw_$n.log bash cpu.sh 8 tools/fuse_eval.py $Z "{\"fused\":[$wts]}"
  G1_ALT_MODES=bw G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/var_$n.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"BW_$n\",$S35}]"
  say "STROKE FRAME $n (1-bit wells from this fusion, others s24): $(grep -v -i warn $X/var_$n.log | grep rew | tail -1 | cut -c1-150)"
done
say "REFERENCE: production per-mode 0.9234 / 0.9140 (bw 0.910 pal 0.870 rgb 0.925 rgba 0.961); all modes from s24 0.9236 / 0.9135"
# 6) test side of the single pipeline (needed for any test fusion)
until [ -e $R/$E/pred_ftest/DONE ]; do sleep 20; done; say "test dump done"
PN=s60s_i02 MEMBERS="$E" bash $K/pipe_genN.sh > $W/logs/pipe_s60s_i02_full.log 2>&1
say "single i02 test side: $(tail -1 $W/logs/pipe_s60s_i02_full.log | cut -c1-120)"
say "AFTER I02 DONE"
