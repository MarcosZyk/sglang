#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
research=research/kda_system/priority_checks_20261207
for block in 0 1 2; do
 case "$block" in
 0) order="32 64 80 48" ;;
 1) order="48 80 64 32" ;;
 2) order="80 32 48 64" ;;
 esac
 for cores in $order; do
  run=scaling_b${block}_p${cores}
  bash "$research/run_isolated_guarded.sh" stage "$run" "$cores" "decode_scaling$cores" 1 "$block"
  sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
   python "$research/finalize_session.py" --run "$run" --config "$research/decode_scaling$cores.json" --loads 1
 done
done
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench-isolated taskset -c 119 \
 python "$research/aggregate_scaling.py" --plan "$research/scaling_plan.json" \
 --out /workspace/reports/kda_system/priority_checks_20261207/scaling_summary
