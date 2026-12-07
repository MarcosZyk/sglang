#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
research=research/kda_system/priority_checks_20261207
# Run only once the 12 primary decode sessions have been jointly audited.
while [ ! -f reports/kda_system/priority_checks_20261207/scaling_summary/publication_check.json ]; do sleep 10; done
selected_cores=$(sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/plan_capped.py")
for cores in $selected_cores; do
 case "$cores" in 48|64|80) ;; *) exit 2 ;; esac
 run=decode_capped_p${cores}_v1
 bash "$research/run_isolated_guarded.sh" stage "$run" "$cores" "decode_capped$cores" 3 0
 sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
  python "$research/finalize_session.py" --run "$run" --config "$research/decode_capped$cores.json"
done
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/summarize_priority.py"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/summarize_pmu.py"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/summarize_capped.py"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/verify_evidence.py"
echo PRIORITY_ALL_DIAGNOSES_COLLECTED
