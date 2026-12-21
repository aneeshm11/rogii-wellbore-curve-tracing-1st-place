cd /workspace/rogii/work
(for c in lfo_base lfo_reg; do SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/lfo_a.log bash cpu.sh 8 tools/dec_eval.py /workspace/rogii/work/runs/merged/s06m2_c03_c04/val /workspace/scratch/pkg/lfo.parquet $c 0.35 "$c"; done) &
(for c in lfo_noid lfo_noid_reg; do SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/lfo_b.log bash cpu.sh 8 tools/dec_eval.py /workspace/rogii/work/runs/merged/s06m2_c03_c04/val /workspace/scratch/pkg/lfo.parquet $c 0.35 "$c"; done) &
wait; echo "EV LFO DONE"
