# CPU: do the low-score candidates (class score 0.002 .. 0.05) pay? Same held-out dump, second stage cross-validated
# (5 folds, default model) on the candidate set with and without them. Environment: PV (held-out dump folder)
W=/workspace/rogii/work; cd $W
until [ -e "$PV/DONE" ]; do sleep 20; done
for F in 0.05 0.01; do
  D=/workspace/scratch/floor_$F; rm -rf $D; mkdir -p $D
  for f in "$PV"/*.npz; do ln -s "$f" $D/$(basename "$f"); done
  export LOG=$W/logs/floor_$F.log; : > "$LOG"
  for i in 0 1 2; do MIN_PROB=$F bash cpu.sh 8 tools/stage2.py tpart $D $i 3 & done; wait
  MIN_PROB=$F bash cpu.sh 2 tools/stage2.py tmerge $D 3
  MIN_PROB=$F bash cpu.sh 8 tools/stage2.py cv $D 5
done
