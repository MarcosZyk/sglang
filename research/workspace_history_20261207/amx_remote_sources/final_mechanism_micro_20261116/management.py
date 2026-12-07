"""Freeze final-C32 deletion controls; retain scoped cleanup and restoration checks."""
from micro_common import *
import ast,argparse,signal
p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","cleanup","restore","gate"]);p.add_argument("stage");a=p.parse_args()
D=O/a.stage
if a.action=="prepare":
    D.mkdir(parents=True,exist_ok=True);assert not (D/"plan.json").exists()
    base_dir=R/"reports/kda_system/tuned_amx_breakdown_20261116"
    base_plan=json.loads((base_dir/"confirm_long_01/plan.json").read_text())
    for f,h in base_plan["hashes"].items():assert sha(R/f)==h,f
    files=[R/f for f in base_plan["hashes"]]+[S/n for n in ["micro_common.py","management.py","worker.py","run_campaign.sh"]]
    files += [base_dir/n for n in ["BREAKDOWN_SUMMARY.json","FINAL_DATA_AUDIT.json","confirm_long_01/COHORT_GATE.json"]]
    for f in S.glob("*.py"):ast.parse(f.read_text())
    plan={"frozen_before_timing":True,"utc":utc(),"stage":a.stage,
          "scope":"Final-C32 component-deletion controls; stage and complete-call evidence explain the selected operator design.",
          "configs":[{"cores":64,"rep":n} for n in range(3)],"cases":CASES,"arms":ARMS,
          "chunk":32,"mode":7,"common_low_tuning_bits":31,
          "seed":2026111638,"windows":21,"trials":4,"warmups":1,"AA_limit":.05,"observer_relative_limit":.15,"max_cohorts":2,
          "state":"Captured trained layer-0 operands, shared zero FP32 initial state; reset and one warmup outside each call.",
          "controls":"Each removed technique compared with final v13 at the same C32. Unchanged ownership, direct solve, output initialization, ordinary fixes and matrix support. A/A replicas for each arm, bitwise own-observer validation, three fresh processes.",
          "producer_phase_boundary":"Sum incoming production and incoming packing (phases 3+4): conversion moves between these intervals when direct BF16 production is disabled.",
          "primary_reference":"Published matched final tuned-GPU-flow/C32-AMX breakdown remains unchanged; these within-AMX controls identify local mechanism effects.",
          "hashes":{str(f.relative_to(R)):sha(f) for f in dict.fromkeys(files)}}
    write(D/"plan.json",plan);print("FROZEN FINAL MICRO",a.stage,len(plan["hashes"]),"files",flush=True)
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
