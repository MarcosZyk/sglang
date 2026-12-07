"""Low-rate host telemetry for the fixed-arm KDA serving experiment."""
from pathlib import Path
import argparse
import json
import os
import signal
import time

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
CPUS = list(range(128, 150)) + list(range(168, 190)) + list(range(208, 228))
assert len(CPUS) == 64
PROCESS_NAMES = {"qemu-kvm", "pouchd", "slo-agent", "kubelet", "opencode"}
TICKS = os.sysconf("SC_CLK_TCK")
stopping = False

def stop(_signum, _frame):
    global stopping
    stopping = True

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)

def cpu_ticks():
    result = {}
    with open("/proc/stat") as stream:
        for line in stream:
            name, *fields = line.split()
            if name.startswith("cpu") and name[3:].isdigit():
                cpu = int(name[3:])
                if cpu in CPUS:
                    result[cpu] = [int(x) for x in fields[:10]]
    assert set(result) == set(CPUS)
    return result

def discover_processes():
    result = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            name = (proc / "comm").read_text().strip()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if name in PROCESS_NAMES:
            result[int(proc.name)] = name
    return result

def process_ticks(pids):
    result = {}
    for pid in pids:
        try:
            raw = (Path("/proc") / str(pid) / "stat").read_text()
            fields = raw.rsplit(") ", 1)[1].split()
            result[pid] = int(fields[11]) + int(fields[12])
        except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError):
            pass
    return result

def vmstat():
    wanted = {"pgmajfault", "pgscan_kswapd", "pgscan_direct", "pswpin", "pswpout"}
    result = {}
    with open("/proc/vmstat") as stream:
        for line in stream:
            name, value = line.split()
            if name in wanted:
                result[name] = int(value)
    return result

def available_gib():
    with open("/proc/meminfo") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return None

pids = discover_processes()
args.out.parent.mkdir(parents=True, exist_ok=True)
previous_cpu = cpu_ticks()
previous_proc = process_ticks(pids)
previous_vm = vmstat()
previous_epoch = time.time()
with args.out.open("w") as output:
    output.write(json.dumps({"kind": "metadata", "cpus": CPUS,
                             "background_pids": pids, "interval_s": 0.5}) + "\n")
    output.flush()
    while not stopping:
        time.sleep(0.5)
        now_epoch = time.time()
        now_cpu = cpu_ticks()
        now_proc = process_ticks(pids)
        now_vm = vmstat()
        per_cpu = {}
        for cpu in CPUS:
            before, after = previous_cpu[cpu], now_cpu[cpu]
            total = sum(after[:8]) - sum(before[:8])
            if total <= 0:
                continue
            idle = after[3] + after[4] - before[3] - before[4]
            guest = after[8] - before[8]
            per_cpu[cpu] = {
                "busy_pct": 100 * (total - idle) / total,
                "guest_pct": 100 * guest / total,
            }
        elapsed = now_epoch - previous_epoch
        by_name = {}
        for pid, name in pids.items():
            if pid in now_proc and pid in previous_proc:
                cores = (now_proc[pid] - previous_proc[pid]) / (TICKS * elapsed)
                by_name[name] = by_name.get(name, 0.0) + max(0.0, cores)
        record = {
            "kind": "sample",
            "start_epoch_s": previous_epoch,
            "end_epoch_s": now_epoch,
            "target_guest_core_equiv": sum(x["guest_pct"] for x in per_cpu.values()) / 100,
            "target_busy_core_equiv": sum(x["busy_pct"] for x in per_cpu.values()) / 100,
            "target_max_guest_pct": max((x["guest_pct"] for x in per_cpu.values()), default=0),
            "target_max_busy_pct": max((x["busy_pct"] for x in per_cpu.values()), default=0),
            "target_guest_top": sorted(
                ((cpu, round(row["guest_pct"], 2)) for cpu, row in per_cpu.items()),
                key=lambda pair: pair[1], reverse=True
            )[:5],
            "background_process_core_equiv": by_name,
            "host_load1": float(Path("/proc/loadavg").read_text().split()[0]),
            "mem_available_gib": available_gib(),
            "vmstat_delta": {key: now_vm.get(key, 0) - previous_vm.get(key, 0)
                             for key in set(now_vm) | set(previous_vm)},
        }
        output.write(json.dumps(record, separators=(",", ":")) + "\n")
        output.flush()
        previous_cpu, previous_proc, previous_vm, previous_epoch = (
            now_cpu, now_proc, now_vm, now_epoch
        )
