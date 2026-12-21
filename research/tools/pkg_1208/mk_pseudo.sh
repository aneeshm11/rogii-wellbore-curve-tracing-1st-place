# pseudo-annotations for the next self-training step, from the production pipeline (held-out wells: out-of-fold scores; test: final model)
cd /workspace/rogii/work
M=/workspace/rogii/work/runs/merged/s06m2_c03_c04; PS=/workspace/rogii/work/pseudo
LOG=/workspace/rogii/work/logs/ps11_val.log bash cpu.sh 8 tools/make_pseudo.py $M/val $PS/s11p_val '{"col":"s2","hi":0.6,"lo":0.2}'
LOG=/workspace/rogii/work/logs/ps11_test.log bash cpu.sh 8 tools/make_pseudo.py $M/test $PS/s11p_test '{"col":"s2","hi":0.6,"lo":0.2}'
LOG=/workspace/rogii/work/logs/ps11_merge.log bash cpu.sh 2 tools/pseudo_merge.py $PS/s11_h06_l02 val=$PS/s11p_val test=$PS/s11p_test
echo "PSEUDO DONE"
