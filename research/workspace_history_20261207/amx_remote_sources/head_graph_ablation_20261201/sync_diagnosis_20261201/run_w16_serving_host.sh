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
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
  python research/kda_system/head_graph_ablation_20261201/sync_diagnosis_20261201/validate_w16.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
  python research/kda_system/head_graph_ablation_20261201/sync_diagnosis_20261201/build_graph_w16.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
  python -m py_compile research/kda_system/head_graph_ablation_20261201/sync_diagnosis_20261201/run_w16_serving.py research/kda_system/head_graph_ablation_20261201/sync_diagnosis_20261201/runtime_study_w16.py
for spec in head_team8:0 head_team16:0 head_team16:1 head_team8:1 head_team8:2 head_team16:2; do
  variant=${spec%%:*}
  seed=${spec##*:}
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/head_graph_ablation_20261201/sync_diagnosis_20261201/run_w16_serving.py \
      --variant "$variant" --seed "$seed"
done
