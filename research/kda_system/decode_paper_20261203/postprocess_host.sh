#!/usr/bin/env bash
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
exec 9>reports/servegen_evaluation/.pipeline.lock
flock 9
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_paper_20261203/validate_64step.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_paper_20261203/analyze.py
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/decode_paper_20261203/render.py
