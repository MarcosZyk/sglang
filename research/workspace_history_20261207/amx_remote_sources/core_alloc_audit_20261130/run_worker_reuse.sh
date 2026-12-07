#!/usr/bin/env bash
set -euo pipefail
project=/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
cd "$project"
mkdir -p reports/kda_system/core_alloc_audit_20261130
exec 9>reports/servegen_evaluation/.pipeline.lock
if ! /usr/bin/flock -n 9; then
  echo "Shared pipeline lock is busy" >&2
  exit 75
fi
paused=()
restore() {
  rc=$?
  trap - EXIT INT TERM
  set +e
  for name in "${paused[@]}"; do sudo -n docker unpause "$name"; done
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for name in amx-kimi-linear amx-sglang amx-explore; do
  status=$(sudo -n docker inspect -f '{{.State.Running}} {{.State.Paused}}' "$name" 2>/dev/null || true)
  if [[ "$status" == "true false" ]]; then
    sudo -n docker pause "$name"
    paused+=("$name")
  fi
done
sudo -n docker exec -u 1458538:495 -w /workspace amx-a3b-bench /opt/.venv/bin/python research/kda_system/core_alloc_audit_20261130/build_worker_reuse.py
for rep in 0 1 2; do
  sudo -n docker exec -u 1458538:495 -w /workspace amx-a3b-bench /opt/.venv/bin/python research/kda_system/core_alloc_audit_20261130/bench_worker_reuse.py --rep "$rep"
done
