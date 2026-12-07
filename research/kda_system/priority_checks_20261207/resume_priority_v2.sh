#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
research=research/kda_system/priority_checks_20261207
bash "$research/run_isolated_guarded.sh" stage prefill_trend_v2 64 prefill_trend 3 0
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/model_components.py" /workspace/reports/kda_system/priority_checks_20261207/prefill_trend_v2
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/finalize_session.py" --run prefill_trend_v2 --config "$research/prefill_trend.json"
bash "$research/run_isolated_guarded.sh" profile prefill_profile_v1 64 prefill_trend_v2
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/finalize_session.py" --run prefill_profile_v1 --config "$research/prefill_trend.json" --diagnostic
bash "$research/run_decode_blocks_guarded.sh"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/logical_bytes.py"
echo PRIORITY_PRIMARY_COLLECTION_COMPLETE
