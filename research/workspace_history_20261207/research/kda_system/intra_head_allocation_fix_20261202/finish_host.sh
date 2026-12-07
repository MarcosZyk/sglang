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
if [[ "$was_paused" == false ]]; then sudo -n docker pause amx-explore; fi
for program in record_environment.py analyze.py apply_delivery.py validate_delivery.py finalize_report.py; do
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
    python "research/kda_system/intra_head_allocation_fix_20261202/$program"
done
