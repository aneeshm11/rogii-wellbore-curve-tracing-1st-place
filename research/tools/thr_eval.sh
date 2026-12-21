# CPU: which threshold should the masks be cut at? env: RUN (run with a pred_fvall dump that carries thr/ sidecars), TAG (early_cv tag)
cd /workspace/rogii/work; R=/workspace/rogii/work/runs; E=/workspace/scratch/early_$TAG
until grep -q "EARLY $TAG FINISHED" logs/early_$TAG.log 2>/dev/null; do sleep 20; done
TAU=$(/workspace/env/bin/python -I -c "import json; print(json.load(open('$E/s2_cv.json'))['best_tau'])")
export LOG=/workspace/rogii/work/logs/thr_$TAG.log; : > $LOG
bash cpu.sh 8 tools/dec_eval.py $R/$RUN/pred_fvall $E/cands_s2.parquet s2 $TAU thr_${TAG}_50 &
for t in 30 40 60 70; do MASK_THR=$t bash cpu.sh 8 tools/dec_eval.py $R/$RUN/pred_fvall $E/cands_s2.parquet s2 $TAU thr_${TAG}_$t & done; wait
# the row-confidence threshold on the same dump (rows whose mask peak is below it count as absent)
for t in 0.6 0.7 0.8; do DEC_JSON="{\"row_thr\":$t}" bash cpu.sh 8 tools/dec_eval.py $R/$RUN/pred_fvall $E/cands_s2.parquet s2 $TAU rowthr_${TAG}_$t & done; wait
echo "THR $TAG FINISHED $(date -u +%H:%M:%S)" >> $LOG
