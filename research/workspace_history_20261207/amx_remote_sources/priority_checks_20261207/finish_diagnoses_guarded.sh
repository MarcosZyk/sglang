#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
research=research/kda_system/priority_checks_20261207
while [ ! -f "$research/evidence/all_priority_done.json" ]; do sleep 10; done
if sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python -c 'import json; from pathlib import Path; raise SystemExit(0 if json.loads(Path("research/kda_system/priority_checks_20261207/evidence/capped_plan.json").read_text())["triggered"] else 1)'; then
 for cores in 32 48 64 80; do
  run=runtime_p${cores}_v1
  bash "$research/run_runtime_isolated_guarded.sh" runtime "$run" "$cores"
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
   python "$research/finalize_session.py" --run "$run" --config "$research/decode_scaling$cores.json" --diagnostic
 done
fi
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/diagnose_results.py"
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 python "$research/verify_evidence.py"
echo PRIORITY_FINAL_CAUSE_ANALYSIS_COMPLETE
