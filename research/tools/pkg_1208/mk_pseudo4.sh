# pseudo-annotations from the fused pipeline of submission 11 (held-out: fusion of out-of-fold scores; test: final models)
cd /workspace/rogii/work; W=/workspace/rogii/work; Z=/workspace/scratch/fs/s16_fuse3; PS=$W/pseudo
SUB_NDIGITS=1 FUSE_WRITE=1 LOG=$W/logs/ps14_fw.log bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d '{"fused":[2,1,1]}'
LOG=$W/logs/ps14_val.log bash cpu.sh 8 tools/make_pseudo.py $Z/mval/d $PS/s14p_val '{"col":"f","table":"fused.parquet","hi":0.6,"lo":0.2}' &
LOG=$W/logs/ps14_test.log bash cpu.sh 8 tools/make_pseudo.py $Z/mtest/d $PS/s14p_test '{"col":"f","table":"fused.parquet","hi":0.6,"lo":0.2}' & wait
LOG=$W/logs/ps14_merge.log bash cpu.sh 2 tools/pseudo_merge.py $PS/s14_h06_l02 val=$PS/s14p_val test=$PS/s14p_test
[ -e $PS/s14_h06_l02/wells.parquet ] && echo "$(date -u +%H:%M:%S) PSEUDO4 DONE" || echo "$(date -u +%H:%M:%S) PSEUDO4 FAILED"
