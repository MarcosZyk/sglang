#!/usr/bin/env bash
# Host performs Docker orchestration only; every program runs inside Docker.
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
out=${AMX_FLOW_MODEL_OUT:-reports/kda_system/flow_model_v4_20261110}
restore_kimi=0
restore_sglang=0
frozen=0
ipc_ready=0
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
if not any(b"flow_model_v3_campaign.py" in x for x in cmd):raise SystemExit("Refusing to signal a PID whose command no longer matches our controller")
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
cleanup() {
 local rc=$?
 trap - EXIT INT TERM
 set +e
 if [ "$frozen" = 1 ]; then stop_own_controller || rc=1; fi
 if [ "$ipc_ready" = 1 ]; then
  docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_ipc_lifecycle.py --clean-delta "$out/shm_before.json" --attempt "$out" --report "$out/ipc_cleanup.json" || rc=1
 fi
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear || rc=1; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang || rc=1; fi
 if [ "$frozen" = 1 ]; then
  receipt service_restoration.json || rc=1
  if [ "$rc" = 0 ]; then
   docker exec -e LD_PRELOAD= -e AMX_FLOW_MODEL_OUT="$out" -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v3_analyze.py --audit || rc=1
  fi
 fi
 exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Fail before changing standby state if the serialized experiment slot is busy.
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import fcntl;from pathlib import Path;f=Path("reports/servegen_evaluation/.pipeline.lock").open("a+");fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);print("PIPELINE FREE")'
docker exec -e LD_PRELOAD= -e AMX_FLOW_MODEL_OUT="$out" -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_v3_prepare.py
frozen=1
# Reserve enough private IPC space before touching either standby service.
# v3 measurement/source logic remains unchanged; this is common lifecycle repair.
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_ipc_lifecycle.py --snapshot "$out/shm_before.json" --min-free 419430400
ipc_ready=1
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/flow_model_ipc_lifecycle.py --freeze-plan "$out"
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
docker exec -e LD_PRELOAD= -e AMX_FLOW_MODEL_OUT="$out" -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 sh -c 'exec python research/kda_system/flow_model_v3_campaign.py > "$AMX_FLOW_MODEL_OUT/campaign.log" 2>&1'
