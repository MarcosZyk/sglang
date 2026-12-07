#!/usr/bin/env bash
# Only Docker orchestration on host. One loaded model, nine environment phases.
set -euo pipefail
restore_kimi=0
restore_sglang=0
campaign_exec_pid=
restore() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "$campaign_exec_pid" ] && kill -0 "$campaign_exec_pid" 2>/dev/null; then
    docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import json,os,signal;from pathlib import Path;p=Path("reports/kda_system/matched_environment_20261109/status.json");j=json.loads(p.read_text());pid=j.get("server_pid");os.killpg(pid,signal.SIGTERM) if pid else None' || true
  fi
  if [ "$restore_kimi" = 1 ] && [ "$(docker inspect --format '{{.State.Paused}}' amx-kimi-linear)" = true ]; then docker unpause amx-kimi-linear; fi
  if [ "$restore_sglang" = 1 ] && [ "$(docker inspect --format '{{.State.Paused}}' amx-sglang)" = true ]; then docker unpause amx-sglang; fi
  docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];Path("reports/kda_system/matched_environment_20261109/service_restoration.json").write_text(json.dumps(rows,indent=2)+"\n");assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows)'
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -m py_compile research/kda_system/matched_environment_campaign.py research/kda_system/environment_model_runtime.py
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/matched_environment_campaign.py --freeze
docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];Path("reports/kda_system/matched_environment_20261109/service_before.json").write_text(json.dumps(rows,indent=2)+"\n");assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows)'
docker pause amx-kimi-linear
restore_kimi=1
docker pause amx-sglang
restore_sglang=1
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 0-119 python research/kda_system/matched_environment_campaign.py &
campaign_exec_pid=$!
previous_phase=-1
while kill -0 "$campaign_exec_pid" 2>/dev/null; do
  phase_line=$(docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import json;from pathlib import Path;o=Path("reports/kda_system/matched_environment_20261109");s=o/"status.json";q=o/"environment_request.json";j=json.loads(s.read_text()) if s.exists() else {};r=json.loads(q.read_text()) if q.exists() else {};print("DONE" if j.get("complete") or j.get("error") else str(r["phase_id"])+" "+r["phase"] if r else "WAIT")')
  if [ "$phase_line" = DONE ]; then break; fi
  if [ "$phase_line" != WAIT ]; then
    read -r phase_id phase_name <<< "$phase_line"
    if [ "$phase_id" != "$previous_phase" ]; then
      for container_name in amx-kimi-linear amx-sglang; do
        paused=$(docker inspect --format '{{.State.Paused}}' "$container_name")
        if [ "$phase_name" = paused ] && [ "$paused" = false ]; then docker pause "$container_name"; fi
        if [ "$phase_name" != paused ] && [ "$paused" = true ]; then docker unpause "$container_name"; fi
      done
      docker inspect --format '{"name":{{json .Name}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json,datetime;from pathlib import Path;o=Path("reports/kda_system/matched_environment_20261109");r=json.loads((o/"environment_request.json").read_text());r.update(containers=[json.loads(x) for x in sys.stdin],utc=datetime.datetime.now(datetime.timezone.utc).isoformat());p=o/"environment_ack.json";t=p.with_suffix(".tmp");t.write_text(json.dumps(r,indent=2)+"\n");t.replace(p)'
      previous_phase=$phase_id
    fi
  fi
  sleep 2
done
wait "$campaign_exec_pid"
campaign_exec_pid=
