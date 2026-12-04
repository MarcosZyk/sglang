#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
exec 9>reports/servegen_evaluation/.pipeline.lock
flock -n 9
was_paused=$(sudo -n docker inspect amx-explore --format '{{.State.Paused}}')
cleanup(){ local rc=$?; trap - EXIT INT TERM; if [[ "$was_paused" == false ]]; then sudo -n docker unpause amx-explore; fi; exit "$rc"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$was_paused" == false ]]; then sudo -n docker pause amx-explore; fi
# Each pilot can replace the same capture path. Validate the final tensor before sealing its SHA.
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/core_scaling_20261204/numerical_check.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/core_scaling_20261204/analyze.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/core_scaling_20261204/render.py
