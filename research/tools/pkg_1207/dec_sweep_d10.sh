# held-out: is the decoder still at its optimum for the long self-training model? (official metric, d10 single pipeline)
cd /workspace/rogii/work; W=/workspace/rogii/work; D=$W/runs/merged/s13s_d10/val; T=$D/cands_s2.parquet
run() { SUB_NDIGITS=1 FAM_SET=all DEC_JSON="$2" LOG=$W/logs/decsw_$3.log bash cpu.sh 8 tools/dec_eval.py $D $T s2 0.35 "d10_$1"; }
( run base '{}' a; run w2 '{"wide":2.0}' a; run w4 '{"wide":4.0}' a; run g4 '{"max_gap":4}' a; run g1 '{"max_gap":1}' a; run s05 '{"simplify":0.5}' a; run s10 '{"simplify":1.0}' a ) &
( run sx25 '{"sx":-0.25}' b; run sx75 '{"sx":-0.75}' b; run sy2 '{"sy":0.2}' b; run sy6 '{"sy":0.6}' b; run j96 '{"max_jump":96.0}' b; run j40 '{"max_jump":40.0}' b ) &
wait; echo "DECSWEEP DONE"
