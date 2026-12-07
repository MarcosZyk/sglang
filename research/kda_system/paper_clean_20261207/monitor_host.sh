#!/usr/bin/env bash
set -euo pipefail
log=$1
while true; do
 date -u >>"$log"
 uptime >>"$log"
 ps -eo pid,ppid,psr,pcpu,pmem,rss,comm --sort=-pcpu | head -30 >>"$log"
 sleep 10
done
