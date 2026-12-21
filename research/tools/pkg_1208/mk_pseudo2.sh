# pseudo-annotations for the NEXT self-training step, from the new pair's pipeline (held-out: out-of-fold scores; test: final model)
cd /workspace/rogii/work
M=/workspace/rogii/work/runs/merged/s12m_c10_c11; PS=/workspace/rogii/work/pseudo
until grep -q "PIPE s12m_c10_c11 FINISHED" /workspace/rogii/work/logs/pipe_s12m.log 2>/dev/null; do sleep 30; done
LOG=/workspace/rogii/work/logs/ps12_val.log bash cpu.sh 8 tools/make_pseudo.py $M/val $PS/s12p_val '{"col":"s2","hi":0.6,"lo":0.2}'
LOG=/workspace/rogii/work/logs/ps12_test.log bash cpu.sh 8 tools/make_pseudo.py $M/test $PS/s12p_test '{"col":"s2","hi":0.6,"lo":0.2}'
LOG=/workspace/rogii/work/logs/ps12_merge.log bash cpu.sh 2 tools/pseudo_merge.py $PS/s12_h06_l02 val=$PS/s12p_val test=$PS/s12p_test
echo "PSEUDO2 DONE"
