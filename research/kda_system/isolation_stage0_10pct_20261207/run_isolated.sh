#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
mode=${1:?smoke or stage0}; run=${2:?unique run name}
out=reports/kda_system/isolation_stage0_10pct_20261207/$run
mkdir -p "$out"
exec 9>reports/servegen_evaluation/.pipeline.lock
flock -n 9 || { echo 'benchmark pipeline already running' >&2; exit 73; }
helper=amx-isolation-control
monitor_pid=
cleanup() {
 touch "$out/isolation/STOP" 2>/dev/null || true
 if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; fi
 for n in $(seq 1 60); do
  if [ -f "$out/isolation/restored.json" ]; then break; fi
  sleep 1
 done
 sudo -n docker logs "$helper" >"$out/helper.log" 2>&1 || true
 if [ ! -f "$out/isolation/restored.json" ]; then
  sudo -n docker stop -t 60 "$helper" >>"$out/helper.log" 2>&1 || true
 fi
 sudo -n docker rm "$helper" >>"$out/helper.log" 2>&1 || true
}
trap cleanup EXIT
seconds=7200
if [ "$mode" = smoke ]; then seconds=1; fi
sudo -n docker run -d --name "$helper" --privileged --user=0:0 --userns=host --pid=host --cgroupns=host --network=none \
 --cpuset-cpus=0-7,30-47,69-87,109-115,120-127,150-167,189-207,229-235 \
 -e LD_PRELOAD= -e OMP_NUM_THREADS=1 --entrypoint /opt/.venv/bin/python \
 -v /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research:/workspace \
 -v /proc:/hostproc:ro -v /sys/fs/cgroup:/hostcgroup:rw -v /proc/irq:/hostirq:rw -v /var/run/docker.sock:/docker.sock \
 sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503 \
 /workspace/research/kda_system/isolation_stage0_10pct_20261207/isolation_control.py \
 --out "/workspace/$out/isolation" --wrapper-pid "$$" --max-seconds "$seconds"
for n in $(seq 1 180); do
 if [ -f "$out/isolation/ready.json" ]; then break; fi
 if [ -f "$out/isolation/session_error.json" ]; then cat "$out/isolation/session_error.json"; exit 2; fi
 state=$(sudo -n docker inspect -f '{{.State.Running}}' "$helper")
 if [ "$state" != true ]; then sudo -n docker logs "$helper"; exit 2; fi
 sleep 1
done
test -f "$out/isolation/ready.json"
if [ "$mode" = smoke ]; then
 for n in $(seq 1 180); do
  if [ -f "$out/isolation/restored.json" ]; then cat "$out/isolation/restored.json"; exit 0; fi
  sleep 1
 done
 exit 2
fi
mpstat -P ALL 10 >"$out/host.mpstat" &
monitor_pid=$!
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python research/kda_system/isolation_stage0_10pct_20261207/run_stage0.py --run "$run"
