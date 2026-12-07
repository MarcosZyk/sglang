#!/usr/bin/env bash
# Host only orchestrates Docker. All preparation, verification and inference in Docker.
set -euo pipefail
restore_kimi=0
restore_sglang=0
restore() {
 local rc=$?
 trap - EXIT INT TERM
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang; fi
 docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];d=Path("reports/kda_system/bridge_model_20261109");d.mkdir(exist_ok=True);(d/"service_restoration.json").write_text(json.dumps(rows,indent=2)+"\n");assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows)'
 exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/validate_resident_bridge.py
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/prepare_bridge_model.py
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -m py_compile research/kda_system/bridge_model_campaign.py research/kda_system/bridge_model_runtime.py research/kda_system/resident_bridge.py
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/bridge_model_campaign.py --freeze
docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];Path("reports/kda_system/bridge_model_20261109/service_before.json").write_text(json.dumps(rows,indent=2)+"\n");assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows)'
docker pause amx-kimi-linear
restore_kimi=1
docker pause amx-sglang
restore_sglang=1
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 0-119 python research/kda_system/bridge_model_campaign.py
