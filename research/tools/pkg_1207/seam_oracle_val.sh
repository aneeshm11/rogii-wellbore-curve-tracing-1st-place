cd /workspace/rogii/work; W=/workspace/rogii/work; G=/workspace/scratch/geo; R=$W/runs; C=d10co_cst
rm -rf $R/$C; mkdir -p $R/$C
LOG=$W/logs/seamP_cut_d10co_val.log bash cpu.sh 8 $G/cut_dump.py $R/d10_cst/pred_fvall $G/seamP_d10_cst_val_cuts_oracle.parquet $R/$C/pred_fvall 0.5
PN=chk1_d10co MEMBERS="$C" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh
