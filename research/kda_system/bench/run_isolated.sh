#!/usr/bin/env bash
# Host Docker orchestration for one explicitly selected configuration.
set -euo pipefail
project=/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
cd "$project"
config=${1:?config path relative to project}; out=${2:?unique output path relative to project}
cores=${3:?physical core count}; seconds=${4:?time budget seconds}
runner=${5:-service}
case "$runner" in service|decode_cost|decode_workload|prefill_ablation|llama_prefill|subnormal|section3) ;; *) exit 2 ;; esac
case "$config" in *..*|/*) exit 2;; esac
case "$out" in *..*|/*) exit 2;; esac
case "$cores" in 32|48|64|80) ;; *) exit 2 ;; esac
worker_order=${6:-clustered}
case "$worker_order" in clustered|interleaved) ;; *) exit 2 ;; esac
# Read the same allocation function used by the privileged helper, in Docker.
housekeeping=$(sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 amx-a3b-bench-isolated \
 /opt/.venv/bin/python /workspace/research/kda_system/bench/cpu_plan.py --cores "$cores" --order "$worker_order" --field housekeeping)
client_cpu=$(sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 amx-a3b-bench-isolated \
 /opt/.venv/bin/python /workspace/research/kda_system/bench/cpu_plan.py --cores "$cores" --order "$worker_order" --field client_cpu)

test -f "$config"
test ! -e "$out"
mkdir -p "$out"
exec 9>research/kda_system/.experiment.lock
flock -n 9 || exit 73
helper=amx-isolation-control
bench=amx-a3b-bench-isolated
started=false
client_pid=
cleanup() {
 local code=$?
 trap - EXIT INT TERM
 if [ -f "$out/client.pid" ]; then
  read -r runner_pid < "$out/client.pid"
  case "$runner_pid" in ''|*[!0-9]*) ;; *)
   sudo -n docker exec -u 1458538:495 "$bench" kill -TERM "$runner_pid" 2>/dev/null || true ;;
  esac
 fi
 if [ -n "$client_pid" ]; then wait "$client_pid" 2>/dev/null || true; fi
 if [ "$started" = true ]; then
  touch "$out/isolation/STOP"
  for ((n=0;n<60;n++)); do
   [ -f "$out/isolation/restored.json" ] && break
   sleep 1
  done
  if [ ! -f "$out/isolation/restored.json" ]; then
   sudo -n docker stop -t 45 "$helper" >/dev/null || true
  fi
  sudo -n docker logs "$helper" >"$out/helper.log" 2>&1 || true
  if [ -f "$out/isolation/restored.json" ]; then
   for ((n=0;n<60;n++)); do
    state=$(sudo -n docker inspect -f '{{.State.Running}}' "$helper")
    [ "$state" != true ] && break
    sleep 1
   done
   sudo -n docker exec -e LD_PRELOAD= "$bench" /opt/.venv/bin/python -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["complete"] and not r["errors"] and not r["affinity_mismatches"],r' "/workspace/$out/isolation/restored.json" || code=2
   sudo -n docker rm "$helper" >/dev/null || code=2
  else
   code=2
  fi
 fi
 exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
sudo -n docker run -d --name "$helper" --privileged --user=0:0 --userns=host --pid=host --cgroupns=host --network=none \
 --cpuset-cpus="$housekeeping" -e LD_PRELOAD= -e OMP_NUM_THREADS=1 --entrypoint /opt/.venv/bin/python \
 -v "$project:/workspace" -v /proc:/hostproc:ro -v /sys/fs/cgroup:/hostcgroup:rw -v /proc/irq:/hostirq:rw -v /var/run/docker.sock:/docker.sock \
 sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503 \
 /workspace/research/kda_system/bench/isolation_control.py \
 --out "/workspace/$out/isolation" --wrapper-pid "$$" --max-seconds "$seconds" --cores "$cores" --worker-order "$worker_order" --bench-name "$bench" >/dev/null
started=true
for ((n=0;n<180;n++)); do
 [ -f "$out/isolation/ready.json" ] && break
 test ! -f "$out/isolation/session_error.json"
 state=$(sudo -n docker inspect -f '{{.State.Running}}' "$helper")
 test "$state" = true
 sleep 1
done
test -f "$out/isolation/ready.json"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -e AMX_BENCH_WORKER_ORDER="$worker_order" -w /workspace "$bench" /bin/bash -c \
 'printf "%s\n" "$$" > "$1/client.pid"; if [ "$3" = section3 ]; then exec taskset -c "$4" /opt/.venv/bin/python research/kda_system/bench/section3_inversion.py --config "$2" --dest "$1/results" --isolation-dir "$1/isolation"; elif [ "$3" = decode_cost ]; then exec taskset -c "$4" /opt/.venv/bin/python research/kda_system/bench/diagnose_decode_cost.py --config "$2" --dest "$1"; elif [ "$3" = subnormal ]; then exec taskset -c "$4" /opt/.venv/bin/python research/kda_system/bench/diagnose_subnormal.py --config "$2" --dest "$1/results" --isolation-dir "$1/isolation"; elif [ "$3" = llama_prefill ]; then exec taskset -c "$4" /opt/.venv/bin/python research/kda_system/bench/compare_llama_prefill.py --config "$2" --dest "$1" --isolation-dir "$1/isolation"; elif [ "$3" = prefill_ablation ]; then exec taskset -c "$4" /opt/.venv/bin/python research/kda_system/bench/diagnose_prefill.py --config "$2" --dest "$1" --isolation-dir "$1/isolation"; elif [ "$3" = decode_workload ]; then exec taskset -c "$4" /opt/.venv/bin/python research/kda_system/bench/diagnose_decode_workload.py --config "$2" --dest "$1"; else exec taskset -c "$4" /opt/.venv/bin/python research/kda_system/bench/run_once.py --config "$2" --dest "$1" --isolation-dir "$1/isolation"; fi' \
 _ "/workspace/$out" "/workspace/$config" "$runner" "$client_cpu" &
client_pid=$!
wait "$client_pid"
client_pid=
if [ "$runner" = service ]; then
 sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace "$bench" taskset -c "$client_cpu" \
  /opt/.venv/bin/python research/kda_system/bench/analyze.py "/workspace/$out/load0"
fi
