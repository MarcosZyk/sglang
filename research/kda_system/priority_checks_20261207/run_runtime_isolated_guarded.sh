#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
mode=${1:?smoke, warm or stage}; run=${2:?unique run}; cores=${3:?physical cores}
config=${4:-adjudication}; loads=${5:-3}; start_load=${6:-0}
out=reports/kda_system/priority_checks_20261207/$run
mkdir -p "$out"
if [ -e "$out/isolation/snapshot.json" ] || [ -e "$out/campaign.json" ]; then
 echo "run directory already contains evidence; use a new suffix" >&2; exit 77
fi
cp "$0" "$out/runner_wrapper.sh"
exec 9>reports/servegen_evaluation/.pipeline.lock
flock -n 9 || { echo 'benchmark pipeline already running' >&2; exit 73; }
case "$cores" in
 32) housekeeping=0-7,19-47,59-87,98-115,120-127,139-167,179-207,218-235 ;;
 48) housekeeping=0-7,24-47,64-87,104-115,120-127,144-167,184-207,224-235 ;;
 64) housekeeping=0-7,30-47,69-87,109-115,120-127,150-167,189-207,229-235 ;;
 80) housekeeping=0-7,35-47,75-87,114-115,120-127,155-167,195-207,234-235 ;;
 *) exit 2 ;;
esac
helper=amx-isolation-control
monitor_pid=
msr_pid=
helper_started=false
cleanup() {
 if [ "$helper_started" != true ]; then return; fi
 if [ -n "$msr_pid" ]; then
  touch "$out/MSR_STOP" 2>/dev/null || true
  for n in $(seq 1 30); do
   if ! kill -0 "$msr_pid" 2>/dev/null; then break; fi
   sleep 0.1
  done
  sudo -n kill -TERM -- "-$msr_pid" 2>/dev/null || true
  wait "$msr_pid" 2>/dev/null || true
 fi
 touch "$out/isolation/STOP" 2>/dev/null || true
 if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; fi
 for n in $(seq 1 120); do
  if [ -f "$out/isolation/restored.json" ]; then break; fi
  sleep 1
 done
 sudo -n docker logs "$helper" >"$out/helper.log" 2>&1 || true
 if [ ! -f "$out/isolation/restored.json" ]; then
  sudo -n docker stop -t 60 "$helper" >>"$out/helper.log" 2>&1 || true
 fi
 if [ -f "$out/isolation/restored.json" ]; then
  # restored.json is committed before the helper logs its final event and exits.
  # Wait for exit so a successful cleanup cannot leave a running named helper.
  for n in $(seq 1 60); do
   helper_running=$(sudo -n docker inspect -f '{{.State.Running}}' "$helper" 2>/dev/null || echo false)
   if [ "$helper_running" != true ]; then break; fi
   sleep 1
  done
  sudo -n docker logs "$helper" >"$out/helper.log" 2>&1 || true
  sudo -n docker rm "$helper" >>"$out/helper.log" 2>&1 || true
 fi
}
trap cleanup EXIT
seconds=14400
if [ "$mode" = smoke ]; then seconds=1; fi
sudo -n docker run -d --name "$helper" --privileged --user=0:0 --userns=host --pid=host --cgroupns=host --network=none \
 --cpuset-cpus="$housekeeping" -e LD_PRELOAD= -e OMP_NUM_THREADS=1 --entrypoint /opt/.venv/bin/python \
 -v /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research:/workspace \
 -v /proc:/hostproc:ro -v /sys/fs/cgroup:/hostcgroup:rw -v /proc/irq:/hostirq:rw -v /var/run/docker.sock:/docker.sock \
 sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503 \
 /workspace/research/kda_system/priority_checks_20261207/isolation_control.py \
 --out "/workspace/$out/isolation" --wrapper-pid "$$" --max-seconds "$seconds" --cores "$cores"
helper_started=true
for n in $(seq 1 180); do
 if [ -f "$out/isolation/ready.json" ]; then break; fi
 if [ -f "$out/isolation/session_error.json" ]; then cat "$out/isolation/session_error.json"; exit 2; fi
 state=$(sudo -n docker inspect -f '{{.State.Running}}' "$helper")
 if [ "$state" != true ]; then sudo -n docker logs "$helper"; exit 2; fi
 sleep 1
done
test -f "$out/isolation/ready.json"
if [ "$mode" = runtime ] || [ "$mode" = profile ] || [ "$config" = prefill_trend ] || [[ "$config" = decode_scaling* ]] || [[ "$config" = decode_capped* ]]; then
 msr_interval=1
 if [ "$mode" = profile ]; then msr_interval=0.1; fi
 setsid sudo -n docker exec -e LD_PRELOAD= "$helper" python /workspace/research/kda_system/priority_checks_20261207/msr_sample.py \
  --out "/workspace/$out" --cores "$cores" --interval "$msr_interval" >"$out/msr_sampler.log" 2>&1 &
 msr_pid=$!
fi
if [ "$mode" = smoke ]; then
 for n in $(seq 1 180); do
  if [ -f "$out/isolation/restored.json" ]; then cat "$out/isolation/restored.json"; exit 0; fi
  sleep 1
 done
 exit 2
fi
mpstat -P ALL 10 >"$out/host.mpstat" &
monitor_pid=$!
if [ "$mode" = runtime ]; then
 sudo -n docker exec -e LD_PRELOAD= -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 -e OMP_PROC_BIND=false -e MKL_NUM_THREADS=1 \
  -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 116-119 \
  python research/kda_system/priority_checks_20261207/build_runtime_diag.py
 sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
  python research/kda_system/priority_checks_20261207/runtime_diagnostics.py \
  --cores "$cores" --out "/workspace/$out/runtime_diagnostics.json"
elif [ "$mode" = warm ]; then
 sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python research/kda_system/priority_checks_20261207/run_protocol_check.py \
 --config "research/kda_system/priority_checks_20261207/$config.json" --load "$start_load" --loads "$loads" --dest "/workspace/$out"
elif [ "$mode" = profile ]; then
 # Diagnose both the short-input synchronization penalty and the long-input trend.
 capture_run=$config
 if [ "$capture_run" = prefill_trend_v1 ]; then capture_run=adjudication_v3; fi
 sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python research/kda_system/priority_checks_20261207/profile_prefill.py \
 --capture-root "/workspace/reports/kda_system/priority_checks_20261207/$capture_run/load0/captures" --out "/workspace/$out/profile.json"
else
 campaign=run_campaign.py
 if [ "$config" = s3_t8 ]; then
  sudo -n docker exec -e LD_PRELOAD= -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 -e OMP_PROC_BIND=false -e MKL_NUM_THREADS=1 \
   -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 116-119 \
   python research/kda_system/priority_checks_20261207/build_t8.py
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
   python research/kda_system/priority_checks_20261207/validate_t8.py \
   reports/kda_system/priority_checks_20261207/adjudication_v3/load0/captures --output "/workspace/$out/t8_preflight.json" --cores "$cores"
  campaign=run_campaign_t8.py
 fi
 if [[ "$config" = decode_capped* ]]; then
  sudo -n docker exec -e LD_PRELOAD= -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 -e OMP_PROC_BIND=false -e MKL_NUM_THREADS=1 \
   -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 116-119 \
   python research/kda_system/priority_checks_20261207/build_capped.py
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
   python research/kda_system/priority_checks_20261207/validate_capped.py \
   "reports/kda_system/priority_checks_20261207/scaling_b0_p${cores}/load0/captures" --output "/workspace/$out/capped_preflight.json" --cores "$cores"
  campaign=run_campaign_capped.py
 fi
 if [ "$config" = prefill_trend ]; then
  sudo -n docker exec -e LD_PRELOAD= -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 -e OMP_PROC_BIND=false -e MKL_NUM_THREADS=1 \
   -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 116-119 \
   python research/kda_system/priority_checks_20261207/build_balanced.py
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
   python research/kda_system/priority_checks_20261207/validate_balanced.py \
   reports/kda_system/priority_checks_20261207/adjudication_v3/load0/captures --output "/workspace/$out/balanced_preflight.json" --cores "$cores"
  campaign=run_campaign_balanced.py
 fi
 sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "research/kda_system/priority_checks_20261207/$campaign" \
 --config "research/kda_system/priority_checks_20261207/$config.json" --dest "/workspace/$out" --loads "$loads" --start-load "$start_load"
fi

test ! -e "$out/isolation/session_error.json"
test ! -e "$out/isolation/restored.json"
