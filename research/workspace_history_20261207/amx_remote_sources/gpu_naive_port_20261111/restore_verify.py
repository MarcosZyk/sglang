from pathlib import Path
import datetime,json
assert Path("/.dockerenv").exists()
O=Path("/workspace/reports/kda_system/gpu_naive_port_20261111/benchmark_verify")
before={x["Name"]:x for x in json.loads((O/"containers_before.json").read_text())}
after={x["Name"]:x for x in json.loads((O/"containers_after.json").read_text())}
checks={name:dict(same_container=b["Id"]==after[name]["Id"],same_pause=b["State"]["Paused"]==after[name]["State"]["Paused"],same_running=b["State"]["Running"]==after[name]["State"]["Running"],image=b["Image"],cpuset=b["HostConfig"]["CpusetCpus"]) for name,b in before.items()}
complete=all(x["same_container"] and x["same_pause"] and x["same_running"] for x in checks.values())
(O/"ENVIRONMENT_RESTORED.json").write_text(json.dumps(dict(complete=complete,checks=checks,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+"\n")
assert complete,checks
print("PROJECT SERVICES RESTORED",list(checks),flush=True)
