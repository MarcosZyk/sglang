#!/usr/bin/env bash
# Host side: Docker orchestration only. Analysis and benchmark programs run in Docker.
set -euo pipefail
restore_kimi=0
restore_sglang=0
restore() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear; fi
  if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang; fi
  docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];Path("reports/kda_system/clean_diagnosis_20261109/service_restoration.json").write_text(json.dumps(rows,indent=2)+"\n");assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows)'
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];Path("reports/kda_system/clean_diagnosis_20261109/service_before.json").write_text(json.dumps(rows,indent=2)+"\n");assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows)'
docker exec -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/clean_model_campaign.py --freeze
docker exec -u 1458538:495 -w /workspace amx-explore taskset -c 30 python research/kda_system/clean_kernel_campaign.py --freeze
docker exec -u 1458538:495 -w /workspace amx-explore taskset -c 30 python research/kda_system/clean_kernel_worker.py --cores 1 --rep 0 --wait PASSIVE --validate
docker pause amx-kimi-linear
restore_kimi=1
docker pause amx-sglang
restore_sglang=1
docker inspect --format '{"name":{{json .Name}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-kimi-linear amx-sglang | docker exec -i -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json,datetime;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];assert all(x["state"]["Paused"] for x in rows);Path("reports/kda_system/clean_diagnosis_20261109/quiesced.json").write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),containers=rows),indent=2)+"\n")'
docker exec -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 0-119 python research/kda_system/clean_model_campaign.py
docker exec -u 1458538:495 -w /workspace amx-explore taskset -c 30 python research/kda_system/clean_kernel_campaign.py
docker exec -u 1458538:495 -w /workspace amx-explore taskset -c 30 python research/kda_system/clean_thread_campaign.py
