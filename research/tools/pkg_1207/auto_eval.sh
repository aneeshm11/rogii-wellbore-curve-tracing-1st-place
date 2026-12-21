# CPU, starts by itself when the held-out dumps of the new pair exist: like-for-like single-model pipelines, the swapped
# order, and the late fusion of the new pair's pipeline with submission 9's pipeline (held-out wells only).
cd /workspace/rogii/work; W=/workspace/rogii/work; R=$W/runs; OLD='{"wide":4.0,"sx":0,"sy":0}'
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/c10_long/pred_fvall/DONE ] && [ -e $R/c11_st/pred_fvall/DONE ]; do sleep 20; done
say "held-out dumps present"
single() {
  D=$R/$1/pred_fvall
  if [ ! -e $D/cands.parquet ]; then
    for i in 0 1 2; do MIN_PROB=0.05 DEC_JSON="$OLD" LOG=$W/logs/ae_$1_t$i.log bash cpu.sh 8 tools/stage2.py tpart $D $i 3 & done; wait
    MIN_PROB=0.05 DEC_JSON="$OLD" LOG=$W/logs/ae_$1_t.log bash cpu.sh 2 tools/stage2.py tmerge $D 3
  fi
  FAM_SET=all DEC_JSON="$OLD" LOG=$W/logs/ae_$1.log bash cpu.sh 8 /workspace/scratch/pkg/s2_lab.py runs/$1/pred_fvall /workspace/scratch/pkg/single_$1.parquet base
  SUB_NDIGITS=1 MIN_PROB=0.05 LOG=$W/logs/ae_$1.log bash cpu.sh 8 tools/dec_eval.py runs/$1/pred_fvall /workspace/scratch/pkg/single_$1.parquet base 0.35 "single_$1"
  say "single $1: $(grep -h '^\[single' $W/logs/ae_$1.log | sed 's/DEC {[^}]*}//' | cut -c1-130)"
}
: > logs/ae_c10_long.log; : > logs/ae_c11_st.log
single c10_long & sleep 200; single c11_st & wait
PN=s12r_c11_c10 MEMBERS="c11_st c10_long" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s12r.log 2>&1
say "swapped order (c11, c10): $(grep -h 'tau=0.35\]' $W/logs/pg_s12r_c11_c10_cv.log | cut -c1-120)"
# late fusion new pair + submission 9's pair (held-out)
until [ -e $R/merged/s12m_c10_c11/val/cands_s2.parquet ] && grep -q "^BEST" $W/logs/pg_s12m_c10_c11_cv.log 2>/dev/null; do sleep 20; done
say "new pair: $(grep -h 'tau=0.35\]' $W/logs/pg_s12m_c10_c11_cv.log | cut -c1-120)"
Z=/workspace/scratch/fs/s12_fuse_val; rm -rf $Z; mkdir -p $Z; export LOG=$W/logs/fs_s12_val.log; : > $LOG
N=$R/merged/s12m_c10_c11/val; O=$R/merged/s06m2_c03_c04/val
MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $N $N/cands_s2.parquet s2 $Z/val_0 0.02 &
MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $O $O/cands_s2.parquet s2 $Z/val_1 0.02 & wait
bash cpu.sh 8 tools/merge_dumps.py $Z/mval/d '{"f_min":0.6,"views":[1,1],"rep":"first"}' $Z/val_0 $Z/val_1
SUB_NDIGITS=1 bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d '{"new":[1,0],"f31":[3,1],"f21":[2,1],"f11":[1,1],"old":[0,1]}' 0.3,0.35,0.4
unset LOG; say "fusion: $(grep -h -v -i warn $W/logs/fs_s12_val.log | grep -E '^\[' | cut -c1-150 | tr '\n' ';')"
say "AUTO EVAL FINISHED"
