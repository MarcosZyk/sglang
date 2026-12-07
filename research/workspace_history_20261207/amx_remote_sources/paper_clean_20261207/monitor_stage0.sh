#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
log=reports/kda_system/paper_clean_20261207/host/stage0_v4_load_snapshots.txt
while pgrep -f '[c]ampaign.py --stage stage0 --run stage0_v4' >/dev/null; do
 date -u >>"$log"
 uptime >>"$log"
 ps -eo pid,ppid,psr,pcpu,pmem,rss,comm --sort=-pcpu | head -30 >>"$log"
 sleep 10
done
date -u >>"$log"
