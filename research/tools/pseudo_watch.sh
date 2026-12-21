# CPU: as soon as the held-out and test candidate tables of the new model exist, make better pseudo-annotations for the
# self-training run: out-of-fold second-stage scores on the held-out wells, a held-out-only second stage on test.
# Environment: PV (held-out dump), PT (test dump), PN (name), TV / TT (table logs of the main pipeline to wait for)
W=/workspace/rogii/work; cd $W
until grep -q "^done" "$TV" 2>/dev/null && grep -q "^done" "$TT" 2>/dev/null; do sleep 20; done
export LOG=$W/logs/pseudo_watch_$PN.log; : > "$LOG"
S=/workspace/scratch/pw_$PN; mkdir -p $S
bash cpu.sh 8 tools/stage2.py cv "$PV" 5
bash cpu.sh 8 tools/stage2.py fit "$PV" $S/stage2_valonly.txt
bash cpu.sh 8 tools/stage2.py apply "$PT" $S/stage2_valonly.txt cands_s2_valonly.parquet
rm -rf $S/b12 $S/test
bash cpu.sh 8 tools/make_pseudo.py "$PV" $S/b12 '{"col":"s2","hi":0.6,"lo":0.2}'
bash cpu.sh 8 tools/make_pseudo.py "$PT" $S/test '{"col":"s2","hi":0.6,"lo":0.2,"table":"cands_s2_valonly.parquet"}'
bash cpu.sh 8 tools/eval_pseudo.py $S/b12
bash cpu.sh 2 tools/pseudo_merge.py $W/pseudo/$PN b12_oof=$S/b12 test=$S/test
if [ -e $W/pseudo/$PN/wells.parquet ] && [ "$(ls $W/pseudo/$PN/npz | wc -l)" -gt 800 ] && [ ! -e $W/runs/c02_st/train.log ]; then
  ln -sfn $W/pseudo/$PN $W/pseudo/current && echo "$(date -u +%H:%M:%S) pseudo/current -> $PN" >> "$LOG"
else
  echo "$(date -u +%H:%M:%S) pseudo set NOT switched (incomplete, or the self-training run has already started)" >> "$LOG"
fi
