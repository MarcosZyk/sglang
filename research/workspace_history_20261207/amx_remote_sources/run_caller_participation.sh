#!/usr/bin/env bash
# Host Docker orchestration only; analyses/lock/benchmark run inside Docker.
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
out=reports/kda_system/caller_participation_20261110
rep=${AMX_CALLER_REP:-0}
restore_kimi=0
restore_sglang=0
receipt(){
 local label=$1
 docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-a3b-bench amx-kimi-linear amx-sglang |
 docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import sys,json;from pathlib import Path;p=Path(sys.argv[1]);p.write_text(json.dumps([json.loads(x) for x in sys.stdin],indent=2)+"\n")' "$out/caller_participation_r${rep}_services_${label}.json"
}
cleanup(){
 local rc=$?
 trap - EXIT INT TERM
 set +e
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear || rc=1; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang || rc=1; fi
 receipt restored || rc=1
 exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import fcntl;from pathlib import Path;f=Path("reports/servegen_evaluation/.pipeline.lock").open("a+");fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);print("PIPELINE FREE")'
receipt before
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-kimi-linear)" = 'true false' ]; then docker pause amx-kimi-linear; restore_kimi=1; fi
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-sglang)" = 'true false' ]; then docker pause amx-sglang; restore_sglang=1; fi
receipt paused
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 python -c 'import fcntl,subprocess,sys,json,hashlib;from pathlib import Path;f=Path("reports/servegen_evaluation/.pipeline.lock").open("a+");fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);out=Path("reports/kda_system/caller_participation_20261110");worker="research/kda_system/caller_participation/worker.py"
if not (out/"binding.json").exists():subprocess.run(["python",worker,"--mode","binding-only"],check=True)
if not (out/"validation.json").exists():subprocess.run(["python",worker,"--mode","validate"],check=True)
validation=json.loads((out/"validation.json").read_text());assert validation["complete"] and validation["worker_source_sha256"]==hashlib.sha256(Path(worker).read_bytes()).hexdigest()
subprocess.run(["python",worker,"--mode","benchmark","--rep",sys.argv[1]],check=True)' "$rep"
