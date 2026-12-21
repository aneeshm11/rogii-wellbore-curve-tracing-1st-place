# pseudo-annotations from the d10_cst single pipeline (held-out: out-of-fold scores; test: final model)
cd /workspace/rogii/work
M=/workspace/rogii/work/runs/merged/s13s_d10; PS=/workspace/rogii/work/pseudo
until grep -q "PIPE s13s_d10 FINISHED" /workspace/rogii/work/logs/pipe_s13s_d10.log 2>/dev/null; do sleep 10; done
LOG=/workspace/rogii/work/logs/ps13_val.log bash cpu.sh 8 tools/make_pseudo.py $M/val $PS/s13p_val '{"col":"s2","hi":0.6,"lo":0.2}' &
LOG=/workspace/rogii/work/logs/ps13_test.log bash cpu.sh 8 tools/make_pseudo.py $M/test $PS/s13p_test '{"col":"s2","hi":0.6,"lo":0.2}' & wait
LOG=/workspace/rogii/work/logs/ps13_merge.log bash cpu.sh 2 tools/pseudo_merge.py $PS/s13_h06_l02 val=$PS/s13p_val test=$PS/s13p_test
[ -e $PS/s13_h06_l02/wells.parquet ] && echo "$(date -u +%H:%M:%S) PSEUDO3 DONE" || echo "$(date -u +%H:%M:%S) PSEUDO3 FAILED"
touch /workspace/rogii/work/runs/t31_st/STOP
