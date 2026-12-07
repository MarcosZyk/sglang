"""Lightweight Docker-side progress and cgroup observations; no benchmark work."""
from pathlib import Path
import json, time
assert Path("/.dockerenv").exists()
DEST = Path("/workspace/reports/kda_system/prefill_paper_20261203")
limit = time.monotonic() + 14400
while time.monotonic() < limit:
    loads = []
    for p in sorted((DEST / "serving").glob("main_*/status.json")):
        d = json.loads(p.read_text())
        loads.append({"name": p.parent.name, "seed": d["seed"], "pairs": len(d["pairs"]),
                      "warmups": len(d["warmups"]), "complete": d["complete"],
                      "active": d.get("active"), "error": d.get("error")})
    m = Path("/sys/fs/cgroup/memory")
    stat = dict(x.split() for x in (m / "memory.stat").read_text().splitlines())
    row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "loads": loads,
           "memory_failcnt": int((m / "memory.failcnt").read_text()),
           "memory_usage": int((m / "memory.usage_in_bytes").read_text()),
           "memory_limit": int((m / "memory.limit_in_bytes").read_text()),
           "pgmajfault": int(stat["pgmajfault"]), "rss": int(stat["rss"]),
           "swap": int(stat["swap"])}
    with (DEST / "campaign_observations.jsonl").open("a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")
    print("PAPER_PROGRESS", json.dumps(row, separators=(",", ":")), flush=True)
    latest={d["seed"]:d for d in loads}
    if any(d["error"] for d in latest.values()):
        raise SystemExit(1)
    if (DEST / "publication_check.json").exists():
        print("PAPER_CAMPAIGN_FINISHED", flush=True)
        break
    time.sleep(45)
else:
    raise SystemExit("Monitoring deadline reached")
