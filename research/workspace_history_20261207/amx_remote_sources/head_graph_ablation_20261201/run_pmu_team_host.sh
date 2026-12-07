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
  python -m py_compile research/kda_system/head_graph_ablation_20261201/pmu_team_mode.py
out=reports/kda_system/head_graph_ablation_20261201/reconcile_ratio
for run in warm_0 idle_0 idle_1 warm_1; do
  mode=${run%%_*}
  sudo -n perf stat -D 5000 \
    -e cycles,ref-cycles,instructions,cache-misses,cache-references \
    -C 8-29,48-68,88-108 -- \
    sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
      python research/kda_system/head_graph_ablation_20261201/pmu_team_mode.py --mode "$mode" \
      2>&1 | tee "$out/pmu_team_${run}.txt"
done
