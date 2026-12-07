#!/usr/bin/env bash
# Recreate only the disposable isolated container after host restoration.
# The original benchmark container stays mounted/running for its read-only venv.
set -euo pipefail
cd /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research
if sudo -n docker inspect amx-isolation-control >/dev/null 2>&1; then
 echo "isolation helper still exists; wait for restoration" >&2
 exit 2
fi
sudo -n docker rename amx-a3b-bench-isolated amx-a3b-bench-isolated-noinit
sudo -n docker stop -t 30 amx-a3b-bench-isolated-noinit
sudo -n docker run -d --init --name amx-a3b-bench-isolated \
 --user=1458538:495 --cgroupns=host --cgroup-parent=amxexperiment.slice \
 --cpuset-cpus=8-29,48-68,88-108,116-119,128-149,168-188,208-228,236-239 \
 --shm-size=8g -w /workspace -e LD_PRELOAD= \
 -v /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research:/workspace \
 -v /var/lib/docker/overlay2/669af459da43c368fc24050382bf50bc11788901e03744cebe6351ddc11bc541/merged/opt/.venv:/opt/.venv:ro \
 --entrypoint /bin/sleep \
 sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503 infinity
