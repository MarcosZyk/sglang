#!/usr/bin/env bash
# Host performs Docker orchestration only; every program runs inside Docker.
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
out=${AMX_FLOW_MODEL_OUT:-reports/kda_system/flow_model_v10_20261110}
restore_kimi=0
restore_sglang=0
frozen=0
ipc_ready=0
guard_ready=0
receipt() {
 local filename=$1
 docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-a3b-bench amx-kimi-linear amx-sglang |
 docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import sys,json;from pathlib import Path;p=Path(sys.argv[1])/sys.argv[2];p.write_text(json.dumps([json.loads(x) for x in sys.stdin],indent=2)+"\n")' "$out" "$filename"
}
stop_own_controller() {
 docker exec -i -e LD_PRELOAD= -e AMX_FLOW_MODEL_OUT="$out" -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python - <<'PY'
import json,os,signal,time
from pathlib import Path
d=Path(os.environ["AMX_FLOW_MODEL_OUT"]);file=d/"status.json"
if not file.exists():raise SystemExit(0)
s=json.loads(file.read_text());pid=s["pid"];proc=Path("/proc")/str(pid)
if not proc.exists():raise SystemExit(0)
cmd=(proc/"cmdline").read_bytes().split(b"\0")
if not any(b"flow_model_v10_campaign.py" in x for x in cmd):raise SystemExit("Refusing to signal a PID whose command no longer matches our controller")
try:os.kill(pid,signal.SIGTERM)
except ProcessLookupError:raise SystemExit(0)
for _ in range(200):
 if not proc.exists():raise SystemExit(0)
 time.sleep(.2)
# Only our own stored server process group is eligible for escalation.
for server in s.get("servers",[]):
 try:os.killpg(server["pid"],signal.SIGKILL)
 except ProcessLookupError:pass
try:os.kill(pid,signal.SIGKILL)
except ProcessLookupError:pass
PY
}
guard_verify() {
 docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_lock_guard.py validate --attempt "$out" --phase "$1"
}
cleanup() {
 local rc=$?
 trap - EXIT INT TERM
 set +e
 if [ "$guard_ready" = 1 ]; then guard_verify before_cleanup || rc=1; fi
 if [ "$frozen" = 1 ]; then stop_own_controller || rc=1; fi
 if [ "$ipc_ready" = 1 ]; then
  if docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_ipc.py --clean-delta "$out/shm_before.json" --attempt "$out" --report "$out/ipc_cleanup.json"; then
   guard_verify after_ipc_cleanup || rc=1
  else rc=1; fi
 fi
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear || rc=1; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang || rc=1; fi
 if [ "$frozen" = 1 ]; then
  receipt service_restoration.json || rc=1
  guard_verify after_service_restoration || rc=1
  if [ "$rc" = 0 ]; then
   docker exec -e LD_PRELOAD= -e AMX_FLOW_MODEL_OUT="$out" -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_analyze.py --audit || rc=1
  fi
 fi
 if [ "$guard_ready" = 1 ]; then
  docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_lock_guard.py release --attempt "$out" || rc=1
 fi
 exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Acquire a persistent same-UID FIFO guard before any standby snapshot/pause.
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_lock_guard.py start --attempt "$out"
guard_ready=1
guard_verify before_preparation

docker exec -e LD_PRELOAD= -e AMX_FLOW_MODEL_OUT="$out" -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_prepare.py
frozen=1
# Reserve enough private IPC space before touching either standby service.
# v9 uses24 main/warm4 and two separate untimed numerical cohorts.
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_ipc.py --snapshot "$out/shm_before.json" --min-free 419430400
ipc_ready=1
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v10_ipc.py --freeze-plan "$out"
guard_verify before_standby_snapshot
receipt service_before.json
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-kimi-linear)" = 'true false' ]; then
 docker pause amx-kimi-linear
 restore_kimi=1
fi
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-sglang)" = 'true false' ]; then
 docker pause amx-sglang
 restore_sglang=1
fi
receipt service_paused.json
guard_verify after_standby_pause
docker exec -e LD_PRELOAD= -e AMX_FLOW_MODEL_OUT="$out" -e AMX_FLOW_EXTERNAL_GUARD=1 -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 sh -c 'exec python research/kda_system/flow_model_v10_campaign.py > "$AMX_FLOW_MODEL_OUT/campaign.log" 2>&1'
