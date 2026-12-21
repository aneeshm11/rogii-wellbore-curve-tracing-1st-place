#!/usr/bin/env bash
# one-glance status: GPU 0, my host process, free RAM, and the tail of a run's logs.   usage: tools/status.sh [run_name] [n_lines]
RUN=${1:-}; N=${2:-6}
echo "UTC $(date -u +%H:%M:%S) | IST $(TZ=Asia/Kolkata date +%H:%M)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | awk -F", " "\$1==3||\$1==4" | sed "s/^/gpu /"
UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==0{print $2}')
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | grep "$UUID" | awk -F', ' '{print "   pid " $2 " " $3 " " $4}'
P=$(cat "/workspace/gpu_host/.q/gpu-host-3.g3.pid" 2>/dev/null)
if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then
  ps -o pid,etime,pcpu,rss,nlwp -p "$P" | tail -1 | awk '{printf "host pid %s up %s cpu %s%% rss %.1fG threads %s\n", $1, $2, $3, $4/1048576, $5}'
  echo "   children: $(pgrep -P "$P" | wc -l)"
else echo "host: not running"; fi
free -g | sed -n '2p' | awk '{print "ram avail GB: " $7}'
echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"
if [ -n "$RUN" ]; then
  D=/workspace/rogii/work/runs/$RUN
  [ -f "$D/train.log" ] && { echo "--- $RUN train.log"; grep -v "^$" "$D/train.log" | tail -"$N"; grep VAL "$D/train.log" | tail -3; }
  for f in "$D"/*.joblog; do [ -s "$f" ] && { echo "--- joblog $f"; tail -5 "$f"; }; done
fi
