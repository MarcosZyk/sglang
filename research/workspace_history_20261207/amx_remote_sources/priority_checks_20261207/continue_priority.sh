#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
research=research/kda_system/priority_checks_20261207
# Wait for the already running adjudication wrapper, including its restoration.
exec 8>reports/servegen_evaluation/.pipeline.lock
flock 8
flock -u 8
exec 8>&-
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/recommend_final.py" /workspace/reports/kda_system/priority_checks_20261207/adjudication_v3
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/model_components.py" /workspace/reports/kda_system/priority_checks_20261207/adjudication_v3
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/finalize_session.py" --run adjudication_v3 --config "$research/adjudication.json"
for run in protocol_warm_v1 protocol_warm_v2 protocol_teardown_v3 topology_smoke_p32_v1 topology_smoke_p80_v1 adjudication_v1 adjudication_v2; do
 sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
  python "$research/finalize_session.py" --run "$run" --config "$research/warm_protocol.json" --diagnostic
done
# These five direct edges study S3 even if the recommendation is Shared.
bash "$research/run_isolated.sh" stage prefill_trend_v1 64 prefill_trend 3 0
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/model_components.py" /workspace/reports/kda_system/priority_checks_20261207/prefill_trend_v1
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/finalize_session.py" --run prefill_trend_v1 --config "$research/prefill_trend.json"
bash "$research/run_isolated.sh" profile prefill_profile_v1 64 prefill_trend_v1
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/finalize_session.py" --run prefill_profile_v1 --config "$research/prefill_trend.json" --diagnostic
bash "$research/run_decode_blocks.sh"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/logical_bytes.py"
echo PRIORITY_PRIMARY_COLLECTION_COMPLETE
