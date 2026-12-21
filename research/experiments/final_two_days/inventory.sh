#!/usr/bin/env bash
# sizes of my rogii folders (hard links counted once within one du call)
for d in /workspace/rogii /workspace/scratch; do echo "## $d"; du -x -B1M --max-depth=1 $d 2>/dev/null | sort -rn | head -60; done
echo "## work/rogii/work"; du -x -B1M --max-depth=1 /workspace/rogii/work 2>/dev/null | sort -rn | head -20
echo "## runs"; du -x -B1M --max-depth=1 /workspace/rogii/work/runs 2>/dev/null | sort -rn | head -70
echo "## runs/merged"; du -x -B1M --max-depth=1 /workspace/rogii/work/runs/merged 2>/dev/null | sort -rn | head -70
echo "## subs"; du -x -B1M --max-depth=1 /workspace/rogii/subs 2>/dev/null | sort -rn | head -60
echo "## repro"; du -x -B1M --max-depth=1 /workspace/rogii/repro 2>/dev/null | sort -rn
for d in fs fx repro_run dup g1 pkg; do echo "## scratch/$d"; du -x -B1M --max-depth=1 /workspace/scratch/$d 2>/dev/null | sort -rn | head -70; done
echo "INVENTORY DONE $(date -u +%H:%M:%S)"
