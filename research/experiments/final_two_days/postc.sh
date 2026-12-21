#!/usr/bin/env bash
# after the build of version C: store the file, independent check, full held-out score, comparison with the submitted file
X=/workspace/scratch/fx; R=/workspace/scratch/repro_run; L=$R/final_s95c.log; U=/workspace/rogii/subs/s95c_pool; P=/workspace/env/bin/python
until grep -q "cell 14 done\|FAILED" $L; do sleep 3; done; grep -q FAILED $L && { echo "BUILD FAILED"; tail -n 25 $L | cut -c1-300; exit 1; }
grep "final_s95c |" $L | cut -c1-330; mkdir -p $U; cp $R/final_s95c/out/final_s95c/submission.csv.zip $U/; cp $R/final_s95c/out/final_s95c/manifest.json $U/ 2>/dev/null
(bash $X/b12frame.sh final_s95c C_full > $X/b12_C.out 2>&1) & ($P -I $X/filecmp.py /workspace/rogii/subs/s84_x09/submission.csv.zip $U/submission.csv.zip $X/filecmp_c.parquet > $X/filecmp_c.log 2>&1) & $P -I $X/finalcheck.py $U/submission.csv.zip > $X/finalcheck_c.log 2>&1; tr '\n' ' ' < $X/finalcheck_c.log; echo; wait
cat $X/b12_C.out; $P -I $X/cmp_res.py X1_20 B_full C_full 2>/dev/null | cut -c1-200; head -3 $X/filecmp_c.log; echo "$(date -u +%H:%M:%S) POST C DONE"
