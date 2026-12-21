# CPU: family-routed keep/drop scores for one pipeline's test table.   env: PN (name under runs/merged and subs)
cd /workspace/rogii/work; W=/workspace/rogii/work; M=$W/runs/merged/$PN; S=/workspace/rogii/subs/$PN; mkdir -p $S
say() { echo "$(date -u +%H:%M:%S) $*"; }
P2='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}'; OLD='{"wide":4.0,"sx":0,"sy":0}'
until [ -e $M/test/cands_s2.parquet ]; do sleep 15; done
FAM_SET=all MIN_PROB=0 LOG=$W/logs/rt_${PN}_fit.log bash cpu.sh 8 tools/stage2.py fit $M/val $S/stage2x.txt $W/runs/a01r_s1024/pred_e12tr "$P2"
FAM_SET=all MIN_PROB=0 DEC_JSON="$OLD" LOG=$W/logs/rt_${PN}_apply.log bash cpu.sh 8 tools/stage2.py apply $M/test $S/stage2x.txt cands_s2x.parquet
export CUDA_VISIBLE_DEVICES=""; taskset -c 40-43 /workspace/env/bin/python /workspace/scratch/pkg/route.py $M/test $W/runs/a01r_s1024/pred_e12tr/cands.parquet 3 2>&1 | grep -v -i warn
say "ROUTE $PN DONE ($(grep fitted $W/logs/rt_${PN}_fit.log | tail -1 | cut -c1-60))"
