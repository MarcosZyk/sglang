"""Freeze measurement inputs; stop only owned workers and verify service restoration."""
from common_breakdown import *
import ast,argparse,signal
p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","cleanup","restore","gate"]);p.add_argument("stage");a=p.parse_args()
D=O/a.stage
if a.action=="prepare":
    D.mkdir(parents=True,exist_ok=True);assert not (D/"plan.json").exists()
    files=[S/n for n in ["common_breakdown.py","management_long.py","worker.py","run_long.sh"]]
    for f in files:
        if f.suffix==".py":ast.parse(f.read_text())
    receipts=[R/"reports/kda_system/gpu_parameter_tuning_20261112/BUILD.json",
              R/"reports/kda_system/gpu_parameter_tuning_20261112/BUILD_PADDED.json",
              R/"reports/kda_system/cache_tuning_20261111/BUILD_kda_cache_profile.json"]
    files += [O/c/n for c in ["confirm_01","confirm_02","confirm_03"] for n in ["plan.json","COHORT_GATE.json","ENVIRONMENT_RESTORED.json"]]
    files+=receipts
    for f in receipts:
        b=json.loads(f.read_text());assert b["complete"]
        files += [R/n for n in b["hashes"]]
    files += [R/n for n in [
        "research/kda_system/cache_tuning_20261111/kda_cache.cpp",
        "research/kda_system/gpu_parameter_tuning_20261112/common.py",
        "research/kda_system/gpu_parameter_tuning_20261112/padded_common.py",
        ".cache/torch_extensions/kda_cache_20261111/kda_cache.so",
        "reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json",
        "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",
        "research/kda_system/balanced_affinity.py",".cache/affinity_probe/probe.so"]]
    plan={"sampling_rationale":"Three 7-window cohorts exceeded the fixed 5% numeric A/A criterion; increase only windows to 21. Kernels, geometries, parameters, gates, warmups and timing boundaries remain fixed.","frozen_before_timing":True,"utc":utc(),"stage":a.stage,"scope":"Matched five-geometry complete KDA + additive phase diagnosis.",
          "configs":[{"cores":64,"rep":n} for n in range(3)],"cases":CASES,"bridge_cases":["M_B1","L_B1"],
          "gpu_parameters":PARAMS,"amx":{"chunk":32,"mode":7,"tuning":447,"variant":13},
          "seed":2026111606,"windows":21,"trials":4,"warmups":1,"AA_limit":.05,"observer_relative_limit":.15,
          "max_cohorts":2,"state":"Shared trained Q/K/V, activated gates, zero FP32 initial state; full-team reset and one warmup before every timed call.",
          "controls":"Adjacent A/A numeric replicas; profile/numeric clocks measured in the same randomized windows. Same-C64 AMX bridge on two longer singletons.",
          "input_provenance":"Existing five ServeGen length geometries. Captured trained layer-0 inputs repeated modulo 4096; operator workload, not model serving or independently retokenized raw production requests.",
          "hashes":{str(f.relative_to(R)):sha(f) for f in dict.fromkeys(files)}}
    write(D/"plan.json",plan);print("FROZEN",a.stage,len(plan["hashes"]),"files",flush=True)
elif a.action=="gate":
    rows=[]
    for rep in range(3):
        rec=json.loads((D/f"worker_c64_r{rep}.json").read_text());assert rec["complete"]
        rows.append({"rep":rep,"numeric_AA":rec["all_AA_pass"],
                     "observer_limit":rec["all_observers_within_limit"],"sha256":sha(D/f"worker_c64_r{rep}.json")})
    ok=all(x["numeric_AA"] and x["observer_limit"] for x in rows)
    write(D/"COHORT_GATE.json",{"complete":True,"accepted":ok,"workers":rows,"utc":utc()})
    print("COHORT",a.stage,"ACCEPTED" if ok else "REJECTED",flush=True)
    sys.exit(0 if ok else 2)
elif a.action=="cleanup":
    path=D/"active_worker.json";rec={"complete":True,"stopped_owned_worker":False,"utc":utc()}
    if path.exists():
        w=json.loads(path.read_text());pid=w["pid"]
        if not w["complete"] and Path(f"/proc/{pid}").exists():
            tick=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
            cmd=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            assert tick==w["start_tick"] and w["worker_rel"].encode() in cmd
            assert w["plan_sha256"]==sha(D/"plan.json") and Path(f"/proc/{pid}").stat().st_uid==os.getuid()
            os.kill(pid,signal.SIGTERM);rec["stopped_owned_worker"]=True
            for _ in range(40):
                if not Path(f"/proc/{pid}").exists():break
                time.sleep(.05)
            if Path(f"/proc/{pid}").exists():
                assert Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]==tick
                os.kill(pid,signal.SIGKILL)
    write(D/"WORKER_CLEANUP.json",rec)
else:
    before={x["Name"]:x for x in json.loads((D/"containers_before.json").read_text())}
    after={x["Name"]:x for x in json.loads((D/"containers_after.json").read_text())}
    checks={n:{"same_id":x["Id"]==after[n]["Id"],"same_running":x["State"]["Running"]==after[n]["State"]["Running"],
               "same_paused":x["State"]["Paused"]==after[n]["State"]["Paused"],"same_image":x["Image"]==after[n]["Image"],
               "same_cpuset":x["HostConfig"]["CpusetCpus"]==after[n]["HostConfig"]["CpusetCpus"]} for n,x in before.items()}
    ok=all(all(v.values()) for v in checks.values())
    write(D/"ENVIRONMENT_RESTORED.json",{"complete":ok,"checks":checks,"utc":utc()});assert ok,checks
    print("SERVICES RESTORED",flush=True)
