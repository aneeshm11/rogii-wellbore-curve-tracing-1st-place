cd /workspace/rogii/work; W=/workspace/rogii/work; D=$W/runs/merged/s13s_d10/val; T=$D/cands_s2.parquet; G=/workspace/scratch/geo
run() { SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 DEC_JSON="$2" LOG=$W/logs/seam_$3.log bash cpu.sh 8 tools/dec_eval.py $D $T s2 0.35 "seam_$1"; }
( run oracle "{\"cut_file\":\"$G/seam_cuts_oracle.parquet\",\"cut_min\":0.5}" a; run p90 "{\"cut_file\":\"$G/seam_cuts_p.parquet\",\"cut_min\":0.9}" a ) &
( run p70 "{\"cut_file\":\"$G/seam_cuts_p.parquet\",\"cut_min\":0.7}" b; run p50 "{\"cut_file\":\"$G/seam_cuts_p.parquet\",\"cut_min\":0.5}" b ) &
wait; echo "SEAM EVAL DONE"
