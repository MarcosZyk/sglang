#!/usr/bin/env bash
set -euo pipefail
AMX_PROJECT_ROOT='/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research'
cd "$AMX_PROJECT_ROOT"
exec 9>reports/servegen_evaluation/.pipeline.lock
flock -n 9
was_paused=$(sudo -n docker inspect amx-explore --format '{{.State.Paused}}')
sampler_pid=''
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$sampler_pid" ]]; then
    kill "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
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
taskset -c 200 python3 research/kda_system/head_graph_ablation_20261201/env_audit_20261201/sample_host.py \
  --out reports/kda_system/head_graph_ablation_20261201/env_audit_20261201/host_samples.jsonl &
sampler_pid=$!
sleep 1
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
  python -m py_compile research/kda_system/head_graph_ablation_20261201/env_audit_20261201/run_audit_serving.py
for spec in head_value_only:0 head_team:0 head_team:1 head_value_only:1; do
  variant=${spec%%:*}
  seed=${spec##*:}
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/head_graph_ablation_20261201/env_audit_20261201/run_audit_serving.py \
      --variant "$variant" --seed "$seed"
done
