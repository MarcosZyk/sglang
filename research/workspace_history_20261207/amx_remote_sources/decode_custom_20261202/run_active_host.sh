#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
exec 9>reports/servegen_evaluation/.pipeline.lock
flock 9
was_paused=$(sudo -n docker inspect amx-explore --format '{{.State.Paused}}')
cleanup(){ local rc=$?; trap - EXIT INT TERM; if [[ "$was_paused" == false ]]; then sudo -n docker unpause amx-explore; fi; exit "$rc"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$was_paused" == false ]]; then sudo -n docker pause amx-explore; fi
for seed in 31 32 33; do
 sudo -n docker exec -e LD_PRELOAD= -e AMX_DECODE_OMP_WAIT_POLICY=ACTIVE -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_custom_20261202/benchmark.py --seed "$seed" --rounds 9
done
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_custom_20261202/analyze.py
