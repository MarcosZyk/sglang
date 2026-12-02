#!/usr/bin/env bash
set -euo pipefail
AMX_PROJECT_ROOT='/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research'
cd "$AMX_PROJECT_ROOT"
mkdir -p reports/kda_system/three_step_ablation_20261202
exec 9>reports/servegen_evaluation/.pipeline.lock
flock -n 9
was_paused=$(sudo -n docker inspect amx-explore --format '{{.State.Paused}}')
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ "$was_paused" == false ]]; then sudo -n docker unpause amx-explore; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$was_paused" == false ]]; then sudo -n docker pause amx-explore; fi
sudo -n docker inspect amx-a3b-bench >reports/kda_system/three_step_ablation_20261202/container_inspect.json
for seed in 31 32 33; do
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/three_step_ablation_20261202/validate_replay.py --seed "$seed"
done
for seed in 0 1 2; do
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/three_step_ablation_20261202/run_serving.py --seed "$seed" --variant paired --warmups 2 --rounds 3
done
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
  python research/kda_system/three_step_ablation_20261202/analyze.py
