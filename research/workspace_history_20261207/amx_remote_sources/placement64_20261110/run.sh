#!/usr/bin/env bash
# Holds one Docker pipeline lock across own service pause, worker, restoration.
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
out=reports/kda_system/placement64_20261110
mode=${AMX_PLACEMENT_MODE:-validate}
rep=${AMX_PLACEMENT_REP:-0}
case "$mode" in validate|benchmark) ;; *) exit 2 ;; esac
tag="${mode}_r${rep}"
pipe="$out/lock_${tag}.fifo"
ready="$out/lock_${tag}_ready.json"
done="$out/lock_${tag}_done.json"
restore_kimi=0
restore_sglang=0
guard_pid=0
pipe_created=0
receipt(){
 local label=$1
 docker inspect --format '{"name":{{json .Name}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-a3b-bench amx-kimi-linear amx-sglang |
 docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import sys,json;from pathlib import Path;p=Path(sys.argv[1]);assert not p.exists();p.write_text(json.dumps([json.loads(s) for s in sys.stdin],indent=2)+"\n")' "$out/${tag}_services_${label}.json"
}
cleanup(){
 local rc=$?
 trap - EXIT INT TERM
 set +e
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear || rc=1; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang || rc=1; fi
 if [ "$guard_pid" != 0 ] && [ -f "$ready" ]; then
  receipt restored || rc=1
  if kill -0 "$guard_pid" 2>/dev/null; then
   printf 'release\n' > "$pipe"
   wait "$guard_pid" || rc=1
  fi
 fi
 if [ "$pipe_created" = 1 ] && [ -p "$pipe" ]; then rm "$pipe"; fi
 exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [ -e "$pipe" ] || [ -e "$ready" ] || [ -e "$done" ]; then exit 2; fi
mkfifo "$pipe"
pipe_created=1
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -u research/kda_system/placement64_20261110/lock_guard.py --ready "$ready" --pipe "$pipe" --done "$done" &
guard_pid=$!
while [ ! -f "$ready" ]; do
 if ! kill -0 "$guard_pid" 2>/dev/null; then wait "$guard_pid"; exit 1; fi
 sleep 0.1
done
receipt before
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-kimi-linear)" = 'true false' ]; then docker pause amx-kimi-linear; restore_kimi=1; fi
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-sglang)" = 'true false' ]; then docker pause amx-sglang; restore_sglang=1; fi
receipt paused
if [ "$mode" = validate ]; then
 docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 python research/kda_system/placement64_20261110/worker.py --mode binding-only
 docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 python research/kda_system/placement64_20261110/worker.py --mode validate
else
 docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 python research/kda_system/placement64_20261110/worker.py --mode benchmark --rep "$rep"
fi
