#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
mkdir -p reports/kda_system/paper_clean_20261207/host
exec 9>reports/servegen_evaluation/.pipeline.lock
flock -n 9 || { echo 'benchmark pipeline already running' >&2; exit 73; }
stamp=$(date -u +%Y%m%dT%H%M%SZ)
hostlog=reports/kda_system/paper_clean_20261207/host/$stamp.txt
bash research/kda_system/paper_clean_20261207/record_host_topology.sh "$hostlog.topology.tsv"
was_paused=$(sudo -n docker inspect -f '{{.State.Paused}}' amx-explore)
if [ "$was_paused" = false ]; then sudo -n docker pause amx-explore; fi
monitor_pid=
process_monitor_pid=
cleanup() {
 if [ -n "$process_monitor_pid" ]; then kill "$process_monitor_pid" 2>/dev/null || true; wait "$process_monitor_pid" 2>/dev/null || true; fi
 if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; fi
 date -u >>"$hostlog"
 uptime >>"$hostlog"
 ps -eo pid,ppid,psr,pcpu,pmem,rss,comm --sort=-pcpu | head -25 >>"$hostlog"
 if [ "$was_paused" = false ]; then sudo -n docker unpause amx-explore; fi
}
trap cleanup EXIT
date -u >"$hostlog"
uptime >>"$hostlog"
ps -eo pid,ppid,psr,pcpu,pmem,rss,comm --sort=-pcpu | head -25 >>"$hostlog"
sudo -n docker inspect -f '{{.Id}} {{.Image}} {{json .HostConfig.CpusetCpus}}' amx-a3b-bench >>"$hostlog"
if command -v mpstat >/dev/null; then
 mpstat -P ALL 1 2 >>"$hostlog"
 mpstat -P ALL 10 >"$hostlog.mpstat" &
 monitor_pid=$!
fi
bash research/kda_system/paper_clean_20261207/monitor_host.sh "$hostlog.processes" &
process_monitor_pid=$!
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 119 "$@"
