#!/usr/bin/env bash
# Host shell only orchestrates Docker; all checks, inference and analysis in Docker.
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
out=reports/kda_system/full_revalidation_20261110
restore_kimi=0
restore_sglang=0
frozen=0
receipt() {
 local filename=$1
 docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}},"memory":{{.HostConfig.Memory}}}' amx-explore amx-a3b-bench amx-kimi-linear amx-sglang |
 docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-explore taskset -c 30 python -c 'import sys,json;from pathlib import Path;rows=[json.loads(x) for x in sys.stdin];d=Path(sys.argv[1]);(d/sys.argv[2]).write_text(json.dumps(rows,indent=2)+"\n")' "$out" "$filename"
}
restore() {
 local rc=$?
 trap - EXIT INT TERM
 set +e
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear || rc=1; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang || rc=1; fi
 if [ "$frozen" = 1 ]; then
  receipt service_restoration.json || rc=1
  if [ "$rc" = 0 ]; then
   docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/full_revalidation_campaign.py --out "$out" --audit || rc=1
  fi
 fi
 exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Fail before pausing anything if another authorized campaign holds the common lock.
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import fcntl;from pathlib import Path;p=Path("reports/servegen_evaluation/.pipeline.lock");f=p.open("a+");fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);print("PIPELINE FREE")'
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -m py_compile research/kda_system/full_revalidation_campaign.py research/kda_system/full_revalidation_runtime.py research/kda_system/full_revalidation_analyze.py
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/full_revalidation_campaign.py --out "$out" --freeze
frozen=1
receipt service_before.json
# Only pause our two standby services; preserve services initially paused.
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-kimi-linear)" = 'true false' ]; then
 docker pause amx-kimi-linear
 restore_kimi=1
fi
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-sglang)" = 'true false' ]; then
 docker pause amx-sglang
 restore_sglang=1
fi
receipt service_paused.json
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 sh -c 'exec python research/kda_system/full_revalidation_campaign.py --out reports/kda_system/full_revalidation_20261110 > reports/kda_system/full_revalidation_20261110/campaign.log 2>&1'
