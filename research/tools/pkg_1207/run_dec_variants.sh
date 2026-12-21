# per-pair tables of the d10 pipeline under alternative decoders (same kept candidates): which pairs want sweeps, which the centre line
cd /workspace/rogii/work; W=/workspace/rogii/work; G=/workspace/scratch/geo; D=$W/runs/merged/s13s_d10/val
run() { FAM_SET=all MIN_PROB=0 SUB_NDIGITS=1 DEC_JSON="$2" LOG=$W/logs/geo_dv_$1.log bash cpu.sh 8 $G/geo_pairs.py $D $G/pairs_d10_$1.parquet; }
run centre '{"wide":100000.0}' & run w6 '{"wide":6.0}' & run w10 '{"wide":10.0}' & wait
run band8 '{"band_rows":8}' & run band24 '{"band_rows":24}' & run band4 '{"band_rows":4}' & wait
echo "DEC VARIANTS DONE"
