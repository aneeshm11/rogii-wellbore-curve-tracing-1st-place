cd /workspace/rogii/work
FAM_SET=all DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=/workspace/rogii/work/logs/sg_c02_st.log bash cpu.sh 8 /workspace/scratch/pkg/s2_lab.py runs/c02_st/pred_fvall /workspace/scratch/pkg/single_c02_st.parquet base
SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/sg_c02_st.log bash cpu.sh 8 tools/dec_eval.py runs/c02_st/pred_fvall /workspace/scratch/pkg/single_c02_st.parquet base 0.35 "single_c02_st"
echo "SINGLE2 DONE"
