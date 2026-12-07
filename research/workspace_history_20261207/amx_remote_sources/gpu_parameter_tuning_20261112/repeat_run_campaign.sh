#!/usr/bin/env bash
# Host operations are limited to Docker orchestration, lock and metadata.
set -euo pipefail
cd '/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research'
stage="${1:?new repeat campaign directory}"
OUT="reports/kda_system/gpu_parameter_tuning_20261112/$stage"
mkdir -p "$OUT"
exec 9>reports/servegen_evaluation/.pipeline.lock
if ! /usr/bin/flock -n 9; then
 echo 'Shared pipeline lock is busy; no services changed.' >&2
 exit 75
fi
printf '%s\n' "$$" > "$OUT/host_lock_holder.pid"
docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench taskset -c 30 python research/kda_system/gpu_parameter_tuning_20261112/repeat_prepare.py "$stage"
docker inspect amx-a3b-bench amx-kimi-linear amx-sglang amx-explore > "$OUT/containers_before.json"
paused_ids=()
cleanup(){
 local rc=$?
 trap - EXIT INT TERM
 set +e
 docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench taskset -c 30 python research/kda_system/gpu_parameter_tuning_20261112/cleanup.py "$stage"
 local cleanup_rc=$?
 for id in "${paused_ids[@]}"; do docker unpause "$id"; done
 docker inspect amx-a3b-bench amx-kimi-linear amx-sglang amx-explore > "$OUT/containers_after.json"
 docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench taskset -c 30 python research/kda_system/gpu_parameter_tuning_20261112/restore_check.py "$stage"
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
docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench taskset -c 30 python -c 'import json,sys; p=json.load(open("reports/kda_system/gpu_parameter_tuning_20261112/"+sys.argv[1]+"/plan.json")); print("\n".join(str(x["cores"])+" "+str(x["rep"]) for x in p["configs"]))' "$stage" > "$OUT/worker_order.txt"
if [[ ! -f reports/kda_system/gpu_parameter_tuning_20261112/SGLANG_FRONTEND_VALIDATION.json ]]; then
 docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench python research/kda_system/gpu_parameter_tuning_20261112/validate_frontend.py
fi
while read -r cores rep; do
 docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench python research/kda_system/gpu_parameter_tuning_20261112/repeat_worker.py --stage "$stage" --cores "$cores" --rep "$rep"
done < "$OUT/worker_order.txt"
