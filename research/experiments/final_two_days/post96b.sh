#!/usr/bin/env bash
# corrected build of s96, then store (atomic) and check it: official parser, sizes, and all 1,000 scans against version C
R=/workspace/scratch/repro_run; U=/workspace/rogii/subs/s96_pool; X=/workspace/scratch/fx; P=/workspace/env/bin/python
bash /workspace/scratch/repro_tools/start_s96_build.sh; grep "final_s96 |\|rror" $R/final_s96.log | cut -c1-330
cp $R/final_s96/out/final_s96/submission.csv.zip $U/new.part && mv $U/new.part $U/submission.csv.zip; cp $R/final_s96/out/final_s96/manifest.json $U/ 2>/dev/null
$P -I $X/finalcheck.py $U/submission.csv.zip > $X/finalcheck_96.log 2>&1 & $P -I $X/filecmp.py /workspace/rogii/subs/s95c_pool/submission.csv.zip $U/submission.csv.zip $X/filecmp_96.parquet > $X/filecmp_96.log 2>&1 & wait; tr '\n' ' ' < $X/finalcheck_96.log; echo; head -6 $X/filecmp_96.log | cut -c1-250; echo "$(date -u +%H:%M:%S) CHECK S96 DONE"
