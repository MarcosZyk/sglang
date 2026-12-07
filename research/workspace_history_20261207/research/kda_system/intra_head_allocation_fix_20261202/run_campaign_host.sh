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
  if [[ "$was_paused" == false ]]; then sudo -n docker unpause amx-explore; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$was_paused" == false ]]; then sudo -n docker pause amx-explore; fi
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
  python research/kda_system/intra_head_allocation_fix_20261202/validate.py
for seed in 0 1 2; do
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/intra_head_allocation_fix_20261202/run_serving.py --seed "$seed" --variant paired --warmups 2 --rounds 4
done
for variant in head_value_only head_private_window head_team; do
  sudo -n docker exec -e LD_PRELOAD= -e AMX_HEAD_DIAG_OBSERVER=1 -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/intra_head_allocation_fix_20261202/run_serving.py --seed 2 --variant "$variant" --warmups 1 --requests 2
done
