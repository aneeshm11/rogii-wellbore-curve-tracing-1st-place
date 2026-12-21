# held-out test of "cut candidates at detected section seams BEFORE the keep/drop stage" for one model.   env: RUN (e.g. d10_cst)
cd /workspace/rogii/work; W=/workspace/rogii/work; G=/workspace/scratch/geo; R=$W/runs; C=${RUN%_cst}c_cst
say() { echo "$(date -u +%H:%M:%S) $*"; }
FAM_SET=all PMIN=0.3 LABEL=1 LOG=$W/logs/seamP_ev_${RUN}_val.log bash cpu.sh 8 $G/seam_events_p.py $R/$RUN/pred_fvall $G/seamP_${RUN}_val.parquet
say "events: $(grep -v -i warn $W/logs/seamP_ev_${RUN}_val.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
LOG=$W/logs/seamP_model_${RUN}.log bash cpu.sh 8 $G/seam_model.py $G/seamP_${RUN}_val.parquet $G/seamP_${RUN}_val_p.parquet $G/seamP_${RUN}.model.txt
say "classifier: $(grep -v -i warn $W/logs/seamP_model_${RUN}.log | grep -E 'AUC|p >= 0.9:' | tr '\n' ' ' | cut -c1-330)"
rm -rf $R/$C; mkdir -p $R/$C
LOG=$W/logs/seamP_cut_${RUN}_val.log bash cpu.sh 8 $G/cut_dump.py $R/$RUN/pred_fvall $G/seamP_${RUN}_val_p_cuts.parquet $R/$C/pred_fvall 0.9
say "cut dump: $(grep -v -i warn $W/logs/seamP_cut_${RUN}_val.log | tail -1 | cut -c1-200)"
PN=chk1_${C%_cst} MEMBERS="$C" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh
say "SEAM VAL $RUN DONE"
