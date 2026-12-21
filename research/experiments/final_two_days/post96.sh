#!/usr/bin/env bash
U=/workspace/rogii/subs/s96_pool; X=/workspace/scratch/fx; P=/workspace/env/bin/python
$P -I $X/finalcheck.py $U/submission.csv.zip > $X/finalcheck_96.log 2>&1 & $P -I $X/filecmp.py /workspace/rogii/subs/s95c_pool/submission.csv.zip $U/submission.csv.zip $X/filecmp_96.parquet > $X/filecmp_96.log 2>&1 & wait; echo "$(date -u +%H:%M:%S) CHECK S96 DONE"
