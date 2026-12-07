#!/usr/bin/env bash
set -euo pipefail
restore_kimi=0
restore_sglang=0
restore() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear; fi
  if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang; fi
  docker inspect --format '{"name":{{json .Name}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];d=Path("reports/kda_system/bridge_diagnosis_20261109");(d/"service_restoration.json").write_text(json.dumps(rows,indent=2)+"\n");before=json.loads((d/"service_before.json").read_text());assert all(a["state"]["Pid"]==b["state"]["Pid"] and a["cpus"]==b["cpus"] and not b["state"]["Paused"] for a,b in zip(before,rows))'
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang | docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json,hashlib,datetime;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];d=Path("reports/kda_system/bridge_diagnosis_20261109");d.mkdir(exist_ok=False);assert all(x["state"]["Running"] and not x["state"]["Paused"] for x in rows);(d/"service_before.json").write_text(json.dumps(rows,indent=2)+"\n");fs=["research/kda_system/bridge_phase_probe.py","research/kda_system/run_bridge_probe.sh","research/kda_system/balanced_affinity_causal.py",".cache/affinity_probe/probe.so"];(d/"probe_plan.json").write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),frozen_before_timing=True,hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in fs},cores=64,tokens=2048),indent=2)+"\n")'
docker pause amx-kimi-linear
restore_kimi=1
docker pause amx-sglang
restore_sglang=1
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore bash -c 'flock reports/servegen_evaluation/.pipeline.lock taskset -c 0-119 python research/kda_system/bridge_phase_probe.py --cores 64 --tokens 2048 --out reports/kda_system/bridge_diagnosis_20261109/probe_c64.json'
