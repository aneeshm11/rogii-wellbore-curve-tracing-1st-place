#!/usr/bin/env bash
# wait for a DONE file, then run the three held-out-only evaluations of the distilled model (alone and merged)
W=/workspace/rogii/work; R=$W/runs; cd $W
until [ -e $R/c04_st/pred_fvall/DONE ]; do sleep 10; done
PV=$R/c04_st/pred_fvall TAG=c04 ENDS=0 bash tools/runsh.sh tools/early_cv.sh logs/early_c04.out
TAG=c03f_c04 MV="$R/c03_long/pred_fvall $R/c04_st/pred_fvall" MF=0.05 bash tools/runsh.sh tools/merge_cv.sh logs/mcv_i.out
TAG=c03f_c02_c04 MV="$R/c03_long/pred_fvall $R/c02_st/pred_fvall $R/c04_st/pred_fvall" MF=0.05 bash tools/runsh.sh tools/merge_cv.sh logs/mcv_j.out
TAG=c04_c02 MV="$R/c04_st/pred_fvall $R/c02_st/pred_fvall" MF=0.05 bash tools/runsh.sh tools/merge_cv.sh logs/mcv_k.out
