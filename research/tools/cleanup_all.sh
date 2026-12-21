#!/usr/bin/env bash
# End-of-day cleanup . Stops ONLY this project's processes, by PID:
#   1. queue / pipeline shells: private script copies under /workspace/scratch/j/ and `bash -s` shells fed from tools/
#   2. CPU jobs started through cpu.sh for this project (their working directory is the project's work folder)
#   3. running jobs inside my two GPU hosts are asked to stop through their STOP files (training saves last.pt)
#   4. the shared GPU host process on GPUs 3 and 4 (PIDs from the launcher's pid files)
# Other jobs of this account on the machine are not touched.
W=/workspace/rogii/work; R=$W/runs; ME=$$
echo "== queue / pipeline shells"
for p in $(pgrep -u "$(id -u)" -f 'scratch/rogii/j/p[v_]'); do [ "$p" = "$ME" ] && continue; echo "stop $p ($(readlink /proc/$p/fd/1 2>/dev/null | sed 's#.*/##'))"; kill $p 2>/dev/null; done
for p in $(pgrep -u "$(id -u)" -f '^bash -s$'); do f=$(readlink /proc/$p/fd/0 2>/dev/null); case "$f" in $W/tools/*) echo "stop $p ($(basename $f))"; kill $p 2>/dev/null;; esac; done
sleep 2
echo "== CPU jobs of this project"
for p in $(pgrep -u "$(id -u)" -f 'rogii-cpu'); do if [ "$(readlink /proc/$p/cwd 2>/dev/null)" = "$W" ]; then echo "stop cpu job $p"; kill $p 2>/dev/null; fi; done
echo "== running GPU jobs: STOP files"
for d in $R/*/ $R/*/pred_*/; do
  if [ -e "$d/train.log" ] && ! grep -q -E "=== done at step|EXCEPTION" "$d/train.log"; then touch "$d/STOP"; echo "asked $(basename $d) to stop"; fi
  if [ -e "$d/predict.log" ] && [ ! -e "$d/DONE" ] && ! tail -3 "$d/predict.log" | grep -q -E "=== done|EXCEPTION"; then touch "$d/STOP"; echo "asked $d to stop"; fi
done
sleep 60
echo "== GPU hosts"
for g in 3 4; do
  f="/workspace/gpu_host/.q/gpu-host-${g}.g$g.pid"; p=$(cat "$f" 2>/dev/null)
  if [ -n "$p" ] && kill -0 $p 2>/dev/null; then bash /workspace/launch.sh $g "gpu-host-${g}" stop; else echo "no host on GPU $g"; fi
done
sleep 8
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | awk -F', ' '$1==2||$1==3||$1==4'
echo "left over (mine, this project):"; pgrep -u "$(id -u)" -af "gpu-host[234]|scratch/rogii/j/" | grep -v cleanup | cut -c1-90; for p in $(pgrep -u "$(id -u)" -f 'rogii-cpu'); do [ "$(readlink /proc/$p/cwd 2>/dev/null)" = "$W" ] && echo "cpu job $p"; done; echo "(end of list)"
