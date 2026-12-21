cd /workspace/rogii/work
FAM_SET=all DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=/workspace/rogii/work/logs/s2_lfo.log bash cpu.sh 8 /workspace/scratch/pkg/s2_lfo.py runs/merged/s06m2_c03_c04/val /workspace/scratch/pkg/lfo.parquet
echo "LFO DONE"
