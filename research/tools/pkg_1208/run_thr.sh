cd /workspace/rogii/work
D=/workspace/rogii/work/runs/merged/s06m2_c03_c04/val; T=$D/cands_s2.parquet
(DEC_JSON='{"row_thr":0.6}' SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/thr_a.log bash cpu.sh 8 tools/dec_eval.py $D $T s2 0.35 "rthr60") &
(DEC_JSON='{"row_thr":0.7}' SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/thr_b.log bash cpu.sh 8 tools/dec_eval.py $D $T s2 0.35 "rthr70") &
wait; echo "THR DONE"
