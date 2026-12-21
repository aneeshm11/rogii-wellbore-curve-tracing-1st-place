# One model -> its seam-cut twin as a pipeline member: seams detected on its own candidates (classifier fitted on held-out
# wells, out-of-fold there, final model for test), candidates cut BEFORE the keep/drop stage, then the usual single pipeline.
# env: RUN (e.g. d10_cst), CMIN (default 0.9), PNPREFIX (default s18c)
cd /workspace/rogii/work; W=/workspace/rogii/work; G=/workspace/scratch/geo; R=$W/runs; B=${RUN%_cst}; C=${B}c_cst; CM=${CMIN:-0.9}
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/$RUN/pred_fvall/DONE ] && [ -e $R/$RUN/pred_ftest/DONE ]; do sleep 20; done
FAM_SET=all PMIN=0.3 LABEL=1 LOG=$W/logs/seamM_${B}_evv.log bash cpu.sh 8 $G/seam_events_p.py $R/$RUN/pred_fvall $G/seamM_${B}_val.parquet &
FAM_SET=all PMIN=0.3 LABEL=0 LOG=$W/logs/seamM_${B}_evt.log bash cpu.sh 8 $G/seam_events_p.py $R/$RUN/pred_ftest $G/seamM_${B}_test.parquet & wait
say "events val: $(grep -v -i warn $W/logs/seamM_${B}_evv.log | tail -2 | tr '\n' ' ' | cut -c1-260)"; say "events test: $(grep -v -i warn $W/logs/seamM_${B}_evt.log | tail -1 | cut -c1-160)"
LOG=$W/logs/seamM_${B}_model.log bash cpu.sh 8 $G/seam_model.py $G/seamM_${B}_val.parquet $G/seamM_${B}_val_p.parquet $G/seamM_${B}.model.txt
say "classifier: $(grep -v -i warn $W/logs/seamM_${B}_model.log | grep -E 'AUC|p >= 0.9:' | tr '\n' ' ' | cut -c1-330)"
LOG=$W/logs/seamM_${B}_apply.log bash cpu.sh 4 $G/seam_apply.py $G/seamM_${B}_test.parquet $G/seamM_${B}.model.txt $G/seamM_${B}_test_cuts.parquet
say "test cuts: $(grep -v -i warn $W/logs/seamM_${B}_apply.log | tail -1 | cut -c1-200)"
rm -rf $R/$C; mkdir -p $R/$C
LOG=$W/logs/seamM_${B}_cutv.log bash cpu.sh 8 $G/cut_dump.py $R/$RUN/pred_fvall $G/seamM_${B}_val_p_cuts.parquet $R/$C/pred_fvall $CM &
LOG=$W/logs/seamM_${B}_cutt.log bash cpu.sh 8 $G/cut_dump.py $R/$RUN/pred_ftest $G/seamM_${B}_test_cuts.parquet $R/$C/pred_ftest $CM & wait
say "cut dumps: val $(grep -v -i warn $W/logs/seamM_${B}_cutv.log | tail -1 | cut -c1-150) || test $(grep -v -i warn $W/logs/seamM_${B}_cutt.log | tail -1 | cut -c1-150)"
PN=${PNPREFIX:-s18c}_$B MEMBERS="$C" bash /workspace/scratch/pkg/pipe_genN.sh
say "SEAM MEMBER $RUN DONE"
