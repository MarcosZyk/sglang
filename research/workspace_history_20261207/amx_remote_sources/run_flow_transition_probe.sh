#!/bin/sh
set -eu
out=reports/kda_system/flow_exploration_20261110
restore_kimi=0
restore_sglang=0
receipt(){
 docker inspect --format '{"name":{{json .Name}},"image":{{json .Image}},"state":{{json .State}},"cpus":{{json .HostConfig.CpusetCpus}}}' amx-a3b-bench amx-kimi-linear amx-sglang |
 docker exec -i -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'import sys,json;from pathlib import Path;p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps([json.loads(x) for x in sys.stdin],indent=2)+"\n")' "$out/$1"
}
cleanup(){
 rc=$?
 trap - EXIT INT TERM
 if [ "$restore_kimi" = 1 ]; then docker unpause amx-kimi-linear || rc=1; fi
 if [ "$restore_sglang" = 1 ]; then docker unpause amx-sglang || rc=1; fi
 receipt transition_probe_services_restored.json || rc=1
 exit "$rc"
}
trap cleanup EXIT INT TERM
receipt transition_probe_services_before.json
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-kimi-linear)" = 'true false' ]; then docker pause amx-kimi-linear; restore_kimi=1; fi
if [ "$(docker inspect --format '{{.State.Running}} {{.State.Paused}}' amx-sglang)" = 'true false' ]; then docker pause amx-sglang; restore_sglang=1; fi
receipt transition_probe_services_paused.json
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 8-39,48-79,88-119 python -c 'import fcntl,subprocess;from pathlib import Path;f=Path("reports/servegen_evaluation/.pipeline.lock").open("a+");fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);subprocess.run(["python","research/kda_system/flow_decode_confirmation.py","--prefix","transition_probe","--cores","64","--rep","0"],check=True)'
