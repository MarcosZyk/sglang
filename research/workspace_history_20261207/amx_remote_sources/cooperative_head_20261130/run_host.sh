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
case "${1:-validate}" in
  validate)
    sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
      python research/kda_system/cooperative_head_20261130/validate.py
    ;;
  bench)
    shift
    if (( $# == 0 )); then set -- 4096 6843 8192; fi
    for length in "$@"; do
      for rep in 0 1 2; do
        sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
          python research/kda_system/cooperative_head_20261130/bench.py \
          --length "$length" --rep "$rep" --output-mode 0
      done
    done
    ;;
  bench_output1)
    for rep in 0 1 2; do
      sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
        python research/kda_system/cooperative_head_20261130/bench.py \
        --length 4096 --rep "$rep" --output-mode 1
    done
    ;;
  stress)
    for rep in 0 1 2; do
      sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
        python research/kda_system/cooperative_head_20261130/stress_correctness.py --rep "$rep"
    done
    ;;
  profile_w8)
    sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
      python research/kda_system/cooperative_head_20261130/profile_w8.py
    ;;
  partner)
    for rep in 0 1 2; do
      sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
        python research/kda_system/cooperative_head_20261130/bench_partner.py --rep "$rep"
    done
    ;;
  pairing)
    for rep in 0 1 2; do
      sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench \
        python research/kda_system/cooperative_head_20261130/bench_pairing.py --rep "$rep"
    done
    ;;
  *)
    echo "usage: $0 {validate|stress|bench [length...]|bench_output1|pairing|partner|profile_w8}" >&2
    exit 2
    ;;
esac
