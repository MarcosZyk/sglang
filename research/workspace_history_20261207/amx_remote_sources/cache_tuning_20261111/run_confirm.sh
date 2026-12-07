#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT='/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research'
cd "$PROJECT_ROOT"
stage="$1"
case "$stage" in final_confirm|padding_confirm) ;; *) exit 64 ;; esac
OUT="reports/kda_system/cache_tuning_20261111/$stage"
mkdir -p "$OUT"
exec 9>reports/servegen_evaluation/.pipeline.lock
if ! /usr/bin/flock -n 9; then
 echo 'Shared pipeline lock is busy; no project services were changed.' >&2
 exit 75
fi
printf '%s\n' "$$" > "$OUT/host_lock_holder.pid"
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/cache_tuning_20261111/prepare_confirm.py "$stage"
docker inspect amx-a3b-bench amx-kimi-linear amx-sglang amx-explore > "$OUT/containers_before.json"
paused_ids=()
cleanup(){
 local rc=$?
 trap - EXIT INT TERM
 set +e
 docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/cache_tuning_20261111/cleanup.py "$stage"
 local cleanup_rc=$?
 for id in "${paused_ids[@]}"; do docker unpause "$id"; done
 docker inspect amx-a3b-bench amx-kimi-linear amx-sglang amx-explore > "$OUT/containers_after.json"
 docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python research/kda_system/cache_tuning_20261111/restore_check.py "$stage"
 local restore_rc=$?
 if [[ "$rc" == 0 && ( "$cleanup_rc" != 0 || "$restore_rc" != 0 ) ]]; then rc=1; fi
 printf '%s\n' "$rc" > "$OUT/host_exit_code"
 exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for name in amx-kimi-linear amx-sglang amx-explore; do
 if [[ "$(docker inspect -f '{{.State.Running}} {{.State.Paused}}' "$name")" == 'true false' ]]; then
  id=$(docker inspect -f '{{.Id}}' "$name")
  paused_ids+=("$id")
  docker pause "$id"
 fi
done
docker inspect amx-a3b-bench amx-kimi-linear amx-sglang amx-explore > "$OUT/containers_during.json"
docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 bash -lc 'ps -eo pid,ppid,psr,pcpu,args' > "$OUT/benchmark_container_processes_before.txt"
while read -r cores rep; do
 docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/cache_tuning_20261111/bench_worker_confirm.py --stage "$stage" --cores "$cores" --rep "$rep"
done < <(docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench taskset -c 30 python -c 'from pathlib import Path; import json,sys; p=json.loads((Path("reports/kda_system/cache_tuning_20261111")/sys.argv[1]/"plan.json").read_text()); print("\n".join(str(x["cores"])+" "+str(x["rep"]) for x in p["configs"]))' "$stage")
