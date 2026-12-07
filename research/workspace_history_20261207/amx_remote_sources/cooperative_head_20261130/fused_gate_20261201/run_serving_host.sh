#!/usr/bin/env bash
set -euo pipefail
AMX_PROJECT_ROOT='/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research'
cd "$AMX_PROJECT_ROOT"
exec 9>reports/servegen_evaluation/.pipeline.lock
flock -n 9
was_paused=$(sudo -n docker inspect amx-explore --format '{{.State.Paused}}')
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ "$was_paused" == false ]]; then
    sudo -n docker unpause amx-explore
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$was_paused" == false ]]; then
  sudo -n docker pause amx-explore
fi
for seed in 3401 3403 3407; do
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/cooperative_head_20261130/fused_gate_20261201/serve_ab.py \
      --seed "$seed"
done
