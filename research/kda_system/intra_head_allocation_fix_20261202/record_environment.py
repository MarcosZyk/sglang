"""Capture input/launch provenance without changing host settings."""
from pathlib import Path
import hashlib,json,os,platform,datetime
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");OUT=ROOT/"reports/kda_system/intra_head_allocation_fix_20261202"
campaign=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
plan=json.loads((campaign/"plan.json").read_text());payload=json.loads((campaign/"payload.json").read_text())
case=next(c for c in plan["cases"] if c["case_id"]=="L_B1")
source=payload[case["requests"][0]]["input_ids"]
ids=(source+source[1:]*2)[:8192]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cpu_quota():
    v2=Path("/sys/fs/cgroup/cpu.max")
    if v2.exists(): return v2.read_text().strip()
    for directory in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct", "/sys/fs/cgroup"):
        q=Path(directory)/"cpu.cfs_quota_us";period=Path(directory)/"cpu.cfs_period_us"
        if q.exists(): return {"quota_us":q.read_text().strip(), "period_us":period.read_text().strip() if period.exists() else None}
    return "CPU quota files not mounted"
info={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "kernel":platform.uname()._asdict(),"plan_sha256":sha(campaign/"plan.json"),
 "payload_sha256":sha(campaign/"payload.json"),"input_ids":ids,
 "input_ids_sha256":hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),
 "model_revision":plan["model_revision"],"original_command":plan["original_command"],
 "cpu_max":cpu_quota(),
 "source_manifest":{str(p.relative_to(ROOT)):sha(p) for p in
  (ROOT/"research/kda_system/intra_head_allocation_fix_20261202/patch_and_build.py",
   ROOT/"research/kda_system/intra_head_allocation_fix_20261202/build_serving.py",
   ROOT/"research/kda_system/intra_head_allocation_fix_20261202/run_serving.py",
   ROOT/"research/kda_system/intra_head_allocation_fix_20261202/runtime_study_prep.py")},
 "host_settings_changed":False}
(OUT/"environment.json").write_text(json.dumps(info,indent=2)+"\n")
print("ENVIRONMENT_RECORDED",info["cpu_max"],info["input_ids_sha256"],flush=True)
