# CPU: family-routed keep/drop scores for the production pipeline's test table (submission 9's models)
cd /workspace/rogii/work; W=/workspace/rogii/work; M=$W/runs/merged/s06m2_c03_c04; S=/workspace/rogii/subs/s13_routed
say() { echo "$(date -u +%H:%M:%S) $*"; }
P2='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}'
FAM_SET=all MIN_PROB=0 LOG=$W/logs/rt_fit.log bash cpu.sh 8 tools/stage2.py fit $M/val $S/stage2x.txt $W/runs/a01r_s1024/pred_e12tr "$P2"
say "fit: $(grep fitted $W/logs/rt_fit.log | tail -1)"
FAM_SET=all MIN_PROB=0 LOG=$W/logs/rt_apply.log bash cpu.sh 8 tools/stage2.py apply $M/test $S/stage2x.txt cands_s2x.parquet
say "apply: $(grep scored $W/logs/rt_apply.log | tail -1)"
export CUDA_VISIBLE_DEVICES=""; taskset -c 40-43 /workspace/env/bin/python /workspace/scratch/pkg/route.py $M/test $W/runs/a01r_s1024/pred_e12tr/cands.parquet 3 2>&1 | grep -v -i warn
say "ROUTE DONE"
