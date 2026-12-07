#!/usr/bin/env bash
set -euo pipefail
restore_kimi=0
restore_sglang=0
restore() {
 local rc=$?
 trap - EXIT INT TERM
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang; fi
 docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-explore amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;d=Path("reports/kda_system/bridge_diagnosis_20261109");rows=[json.loads(x) for x in sys.stdin];(d/"allocation_service_restoration.json").write_text(json.dumps(rows,indent=2)+"\n");old=json.loads((d/"allocation_service_before.json").read_text());assert all(a["state"]["Pid"]==b["state"]["Pid"] and a["cpus"]==b["cpus"] and not b["state"]["Paused"] for a,b in zip(old,rows))'
 exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-explore amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows);Path("reports/kda_system/bridge_diagnosis_20261109/allocation_service_before.json").write_text(json.dumps(rows,indent=2)+"\n")'
docker pause amx-kimi-linear
restore_kimi=1
docker pause amx-sglang
restore_sglang=1
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -m py_compile research/kda_system/bridge_allocation_worker.py research/kda_system/bridge_allocation_campaign.py
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python research/kda_system/bridge_allocation_campaign.py
