"""Reclaim unreferenced project DeepSpeed IPC buffers before model restart."""
from pathlib import Path
import datetime
import fcntl
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
OUT = ROOT / "reports/kda_system/gpu_graph_ab_v1_20261130"
OUT.mkdir(parents=True, exist_ok=True)
prefix = "deepspeed_allreduce_buffer_"
with LOCK.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    own_pid = os.getpid()
    active = []
    fd_targets = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if pid == own_pid:
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
            if b"sglang" in cmdline or b"launch_server" in cmdline or b"paired_8k.py" in cmdline:
                active.append((pid, cmdline[:200].decode(errors="replace")))
            for fd in (proc / "fd").iterdir():
                try:
                    fd_targets.add(os.readlink(fd))
                except (FileNotFoundError, PermissionError):
                    pass
        except (FileNotFoundError, PermissionError):
            pass
    if active:
        raise RuntimeError(f"Refusing cleanup with active serving processes: {active[:8]}")
    selected = []
    for path in sorted(Path("/dev/shm").glob(prefix + "*")):
        if not path.is_file() or path.stat().st_uid != os.getuid():
            continue
        if str(path) in fd_targets or str(path) + " (deleted)" in fd_targets:
            raise RuntimeError(f"Live IPC buffer cannot be removed: {path}")
        selected.append((path, path.stat().st_size))
    for path, _ in selected:
        path.unlink()
    report = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "container_uid": os.getuid(),
        "removed_count": len(selected),
        "removed_bytes": sum(size for _, size in selected),
        "removed": [{"name": path.name, "bytes": size} for path, size in selected],
        "selection": "Owned /dev/shm/deepspeed_allreduce_buffer_* with no live file descriptor",
    }
    name = "shm_cleanup_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json"
    (OUT / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"removed_count": report["removed_count"],
                      "removed_bytes": report["removed_bytes"],
                      "receipt": str(OUT / name)}))
