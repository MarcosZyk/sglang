#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
research=research/kda_system/priority_checks_20261207
while [ ! -f "$research/evidence/primary_and_capped_done.json" ]; do sleep 10; done
bash "$research/run_isolated_guarded.sh" stage s3_t8_v1 64 s3_t8 3 0
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/model_components.py" /workspace/reports/kda_system/priority_checks_20261207/s3_t8_v1
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/finalize_session.py" --run s3_t8_v1 --config "$research/s3_t8.json"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/summarize_t8.py"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/verify_evidence.py"
echo PRIORITY_WITH_REQUIRED_T8_COMPLETE
