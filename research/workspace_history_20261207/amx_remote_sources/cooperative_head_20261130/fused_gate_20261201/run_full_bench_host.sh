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
capture_dir=$(find reports/kda_system/cooperative_head_20261130/fused_gate_20261201 \
  -maxdepth 1 -type d -name 'capture_*' | sort | tail -1)
test -n "$capture_dir"
grep -q '"complete": true' "$capture_dir/status.json"
trace="/workspace/$capture_dir/raw_a3b_layer1_4096.pt"
out="/workspace/reports/kda_system/cooperative_head_20261130/fused_gate_20261201"
for seed in 3501 3502 3503; do
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python research/kda_system/cooperative_head_20261130/fused_gate_20261201/bench_full_operator.py \
      --trace "$trace" --out "$out/full_bench_seed_${seed}.json" \
      --seed "$seed" --rounds 24
done
