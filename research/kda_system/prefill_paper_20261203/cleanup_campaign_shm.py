"""Release only the four closed IPC buffers created by this campaign."""
from pathlib import Path
import json, os, time
assert Path("/.dockerenv").exists()
DEST=Path("/workspace/reports/kda_system/prefill_paper_20261203")
statuses=[json.loads(p.read_text()) for p in (DEST/"serving").glob("*/status.json")]
for d in statuses:
    assert not Path(f"/proc/{d['server_pid']}").exists(), ("server still alive",d["server_pid"])
names=[f"deepspeed_allreduce_buffer_1458538_0.0.0.0_{port}_0" for port in (22864,24780,28743,29300)]
targets=[Path("/dev/shm")/name for name in names]
stats={p:(p.stat().st_dev,p.stat().st_ino) for p in targets}
assert all(p.stat().st_uid==1458538 for p in targets)
for proc in Path("/proc").iterdir():
    if not proc.name.isdecimal():continue
    try:
        cmd=(proc/"cmdline").read_bytes().replace(b"\0",b" ")
    except (FileNotFoundError,PermissionError):continue
    assert b"-m sglang.launch_server" not in cmd, ("live serving process",proc.name)
    try:fds=list((proc/"fd").iterdir())
    except (FileNotFoundError,PermissionError):continue
    for fd in fds:
        try:s=fd.stat()
        except (FileNotFoundError,PermissionError):continue
        assert (s.st_dev,s.st_ino) not in stats.values(), ("IPC still open",fd)
    try:maps=(proc/"maps").read_text()
    except (FileNotFoundError,PermissionError):continue
    assert all(str(p) not in maps for p in targets), ("IPC still mapped",proc.name)
record={"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "cause":"Third load failed before any warmup/main requests: SIGBUS at load snapshot creation, /dev/shm 100% full.",
        "removed":[{"name":p.name,"bytes":p.stat().st_size,"mtime":p.stat().st_mtime} for p in targets],
        "scope":"Only terminated pilot/main0/main1/failed-main2 buffers; old unrelated IPC files retained."}
for p in targets:p.unlink()
record["free_bytes_after"]=os.statvfs("/dev/shm").f_bavail*os.statvfs("/dev/shm").f_frsize
(DEST/"startup_recovery.json").write_text(json.dumps(record,indent=2)+"\n")
print("PAPER_CAMPAIGN_IPC_RECOVERED",json.dumps(record),flush=True)
