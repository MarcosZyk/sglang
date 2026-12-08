"""Keep non-compute serving processes off the OpenMP core budget."""
from pathlib import Path
import os

RESERVED = (116, 117, 118)
AUXILIARY_NAMES = ("ZMQbg/", "pt_tcpstore", "gloo_tcp_loop", "pt_gloo_runloop")


def snapshot(root_pid):
    processes = {}
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit():
            continue
        try:
            stat = (folder / "stat").read_text()
            fields = stat[stat.rfind(")") + 2:].split()
            processes[int(folder.name)] = (int(fields[1]), (folder / "comm").read_text().strip())
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    descendants = {root_pid}
    while True:
        children = {pid for pid, (ppid, _) in processes.items() if ppid in descendants}
        if children <= descendants:
            break
        descendants |= children
    records = []
    for pid in sorted(descendants):
        try:
            for folder in (Path("/proc") / str(pid) / "task").iterdir():
                try:
                    tid = int(folder.name)
                    records.append({"pid": pid, "tid": tid, "process": processes[pid][1],
                                    "thread": (folder / "comm").read_text().strip(),
                                    "cpus": sorted(os.sched_getaffinity(tid))})
                except (FileNotFoundError, ProcessLookupError):
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
    return records


def isolate(root_pid, compute_cpus, support_cpus=RESERVED):
    support_cpus=tuple(support_cpus)
    assert set(support_cpus).isdisjoint(compute_cpus)
    before = snapshot(root_pid)
    schedulers = {r["pid"] for r in before if r["process"].startswith("sglang::schedul")}
    assert len(schedulers) == 1, ("expected one TP1 compute scheduler", schedulers)
    scheduler = next(iter(schedulers))
    support_pids = sorted({r["pid"] for r in before} - schedulers)
    placement = {pid: support_cpus[i % len(support_cpus)] for i, pid in enumerate(support_pids)}
    changed = []
    for row in before:
        cpu = placement.get(row["pid"])
        if row["pid"] == scheduler and row["thread"].startswith(AUXILIARY_NAMES):
            cpu = support_cpus[0]
        if cpu is None:
            continue
        try:
            os.sched_setaffinity(row["tid"], {cpu})
            assert os.sched_getaffinity(row["tid"]) == {cpu}
            changed.append({"pid": row["pid"], "tid": row["tid"], "before": row["cpus"], "after": [cpu]})
        except ProcessLookupError:
            continue
    after = snapshot(root_pid)
    assert all(set(r["cpus"]).isdisjoint(compute_cpus)
               for r in after if r["pid"] != scheduler)
    return {"compute_scheduler_pid": scheduler, "reserved_support_cpus": list(support_cpus),
            "before": before, "changed": changed, "after": after,
            "scope": "P counts compute workers; serving support processes use three separate reserved cores."}
