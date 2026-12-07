"""Create immutable stage plans, clean up owned workers, and check restoration."""
from capacity_common import *
import ast,signal
a=argparse.ArgumentParser();a.add_argument("action",choices=["prepare","cleanup","restore","orders"]);a.add_argument("stage");args=a.parse_args()
P=O/args.stage
if args.action=="prepare":
    P.mkdir(parents=True,exist_ok=True);assert not (P/"plan.json").exists()
    for f in S.glob("*.py"):ast.parse(f.read_text())
    design=json.loads((O/"DESIGN_PLAN.json").read_text())
    for f,h in design["hashes"].items():assert sha(R/f)==h,f
    files=[S/n for n in ["capacity_common.py","campaign_management_v2.py","run_campaign_v2.sh","validate_v2.py"]]
    files += [O/n for n in ["DESIGN_PLAN.json","SOURCE_DERIVATION.json","kda_gpu_capacity_BUILD.json","kda_gpu_capacity_profile_BUILD.json"]]
    files += [R/f for f in design["hashes"]]
    for n in ["kda_gpu_capacity_BUILD.json","kda_gpu_capacity_profile_BUILD.json"]:
        files += [R/f for f in json.loads((O/n).read_text())["hashes"]]
    files += [R/"research/kda_system/balanced_affinity.py",R/".cache/affinity_probe/probe.so"]
    plan={"frozen_before_timing":True,"utc":utc(),"stage":args.stage,"design_sha256":sha(O/"DESIGN_PLAN.json")}
    if args.stage=="validate_v2":
        plan["scope"]="Untimed numerical and source-copy checks."
    elif args.stage=="pilot":
        assert json.loads((O/"validate_v2/VALIDATION.json").read_text())["complete"]
        files += [O/"validate_v2/VALIDATION.json",O/"validate_v2/ENVIRONMENT_RESTORED.json",S/"pilot_worker.py"]
        plan.update(scope="Diagnostic pilot. Not publication benchmark evidence.",
                    configs=[{"cores":c,"rep":0} for c in [64,32,48,80,96]],cases=design["cases"],seed=2026111227,
                    pilot_policy={"warmups":1,"initial_timed_trials":2,"repeat_short_below_ms":100,"short_trials":4,
                                  "profile_trials":2,"profile_expensive_above_ms":1000,"expensive_profile_trials":1},
                    state="Shared zero FP32 initial state; reset/warmup outside the numerical-core clock.",
                    observer="Separate bitwise-validated observer. Eight wall and eight process CPU phase times; not part of speedup clocks.")
    elif args.stage.startswith("confirm"):
        choice=json.loads((O/"CONFIRM_SELECTION.json").read_text())
        assert choice["frozen_before_confirmation"]
        files += [O/"CONFIRM_SELECTION.json",O/"PILOT_SUMMARY.json",S/"confirm_worker.py"]
        cases=choice["cases"]
        plan.update(scope="Fresh-process matched confirmation of capacity-derived chunks; complete KDA numeric core.",
                    configs=[{"cores":c,"rep":rep} for rep in range(3) for c in dict.fromkeys(x["cores"] for x in cases)],
                    cases=cases,seed=2026111229,windows=7,trials=4,warmups=1,AA_limit=.05,
                    state="Same zero initial FP32 state, full-team reset and per-arm warmups outside clock.",
                    baseline="Same GPU-flow port, ordinary support identical. C64 anchor and capacity-derived parameters; AMX unchanged.")
    else:raise ValueError(args.stage)
    plan["hashes"]={str(f.relative_to(R)):sha(f) for f in dict.fromkeys(files)}
    write(P/"plan.json",plan)
    print("FROZEN",args.stage,len(plan.get("configs",[])),"workers",flush=True)
elif args.action=="orders":
    plan=json.loads((P/"plan.json").read_text())
    print("\n".join(str(x["cores"])+" "+str(x["rep"]) for x in plan["configs"]))
elif args.action=="cleanup":
    p=P/"active_worker.json";receipt={"complete":True,"stopped_owned_worker":False,"utc":utc()}
    if p.exists():
        active=json.loads(p.read_text());pid=active["pid"]
        if not active["complete"] and Path(f"/proc/{pid}").exists():
            tick=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
            cmd=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            assert tick==active["start_tick"] and active["worker_rel"].encode() in cmd
            assert active["plan_sha256"]==sha(P/"plan.json") and Path(f"/proc/{pid}").stat().st_uid==os.getuid()
            os.kill(pid,signal.SIGTERM);receipt["stopped_owned_worker"]=True
            for _ in range(40):
                if not Path(f"/proc/{pid}").exists():break
                time.sleep(.05)
            if Path(f"/proc/{pid}").exists():
                assert Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]==tick
                os.kill(pid,signal.SIGKILL)
    write(P/"WORKER_CLEANUP.json",receipt)
else:
    before={x["Name"]:x for x in json.loads((P/"containers_before.json").read_text())}
    after={x["Name"]:x for x in json.loads((P/"containers_after.json").read_text())}
    checks={name:{"same_container":x["Id"]==after[name]["Id"],"same_running":x["State"]["Running"]==after[name]["State"]["Running"],
                 "same_paused":x["State"]["Paused"]==after[name]["State"]["Paused"],"same_image":x["Image"]==after[name]["Image"],
                 "same_cpuset":x["HostConfig"]["CpusetCpus"]==after[name]["HostConfig"]["CpusetCpus"]} for name,x in before.items()}
    ok=all(all(v.values()) for v in checks.values())
    write(P/"ENVIRONMENT_RESTORED.json",{"complete":ok,"checks":checks,"utc":utc()});assert ok,checks
    print("SERVICES RESTORED",list(checks),flush=True)
