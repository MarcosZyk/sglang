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
for case in head_value_only:0 head_private_window:0 head_team:0 head_team:1 head_private_window:1 head_value_only:1; do
  variant=${case%:*}
  seed=${case#*:}
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/intra_head_diagnosis_20261201/run_prep_serving.py --seed "$seed" --variant "$variant"
done
for variant in head_value_only head_private_window head_team; do
  sudo -n docker exec -e LD_PRELOAD= -e AMX_HEAD_DIAG_OBSERVER=1 -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/intra_head_diagnosis_20261201/run_prep_serving.py --seed 2 --variant "$variant" --warmups 1 --requests 2
done
