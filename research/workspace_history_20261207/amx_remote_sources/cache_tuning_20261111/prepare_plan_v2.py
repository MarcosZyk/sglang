"""Freeze the staged small search/confirmation plan before any accepted timing."""
from pathlib import Path
import argparse,ast,datetime,json
from common_v2 import *
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("stage",choices=["screen_v2","final"]);a=p.parse_args()
P=O/a.stage;P.mkdir(parents=True,exist_ok=True);assert not (P/"plan.json").exists(),"Use a new campaign directory"
build=json.loads((O/"BUILD.json").read_text());assert build["complete"]
for name,h in build["hashes"].items():assert sha(R/name)==h,name
validation=json.loads((O/"VALIDATION.json").read_text());assert validation["complete"]
old=json.loads((R/"reports/kda_system/gpu_naive_port_v5_20261111/benchmark/plan.json").read_text())
all_cases=old["prefill_cases"]
def arm(v,C=64,name=None,module="kda_cache"):return dict(name=name or f"cache_v{v}_C{C}",module=module,variant=v,chunk=C)
if a.stage=="screen_v2":
 cases=[x for x in all_cases if x["name"] in ["M_B1","L_B1"]]
 arms=[arm(13,name="v1_C64"),arm(13,name="v2_control_C64",module="kda_cache_v2"),arm(29,name="v2_barrier_C64",module="kda_cache_v2"),arm(13,32,"v1_C32"),arm(29,32,"v2_barrier_C32",module="kda_cache_v2")]
 for output_mode in [1,2]:
  for label in ["A","B"]:
   x=arm(0,name=f"current_output{output_mode}_{label}",module="kda_flow");x["output_mode"]=output_mode;arms.append(x)
  x=arm(13,name=f"v1_output{output_mode}");x["output_mode"]=output_mode;arms.append(x)
 profile_arms=[arm(0),arm(13),arm(13,module="kda_cache_v2"),arm(29,module="kda_cache_v2"),arm(29,32,module="kda_cache_v2")]
 for output_mode in [1,2]:
  x=arm(0);x["output_mode"]=output_mode;profile_arms.append(x)
 selected={"64":cases};configs=[dict(cores=64,rep=0)];windows=7;count=4;profile_calls=5;sensitivity=[]
else:
 choice=json.loads((O/"SELECTED_DESIGN.json").read_text());v=choice["variant"];C=choice["chunk"]
 assert choice["frozen_before_confirmation"] and v in range(32) and C in [16,32,64,128]
 cases=all_cases
 module=choice["module"]
 arms=[arm(0),arm(v,64,"tuned_same_C64",module),arm(0,C,"control_at_selected_chunk"),arm(v,C,"tuned",module)]
 profile_arms=[arm(0),arm(v,64,module=module),arm(0,C),arm(v,C,module=module)]
 sensitivity=[arm(v,64,"tuned_same_C64",module),arm(v,C,"tuned",module)]
 selected={str(c):cases if c==64 else [x for x in cases if x["name"] in ["M_B1","M_B4_ragged"]] for c in [32,48,64,80,96]}
 configs=[dict(cores=c,rep=r) for r,order in enumerate([[64,32,96,48,80],[80,48,96,32,64],[64,96,32,80,48]]) for c in order]
 windows=11;count=6;profile_calls=5
files=[Path(__file__),S/"common.py",S/"bench_worker_v2.py",S/"run_campaign_v2.sh",S/"common_v2.py",O/"BUILD_V2.json",O/"VALIDATION_V2.json",S/"cleanup.py",S/"restore_check.py",S/"validate.py",S/"probe_hardware.py",O/"BUILD.json",O/"VALIDATION.json",O/"HARDWARE_AND_PMU.json",R/TRACE,R/"research/kda_system/balanced_affinity.py",R/".cache/affinity_probe/probe.so",R/"research/kda_system/TIMING_PROTOCOL.md",R/"models/Kimi-Linear-48B-A3B-Instruct/config.json"]
files += [R/name for name in build["hashes"]]
v2_build=json.loads((O/"BUILD_V2.json").read_text());files += [R/name for name in v2_build["hashes"]]
assert json.loads((O/"VALIDATION_V2.json").read_text())["complete"]
if a.stage=="final":files.append(O/"SELECTED_DESIGN.json")
for f in files:
 if f.suffix==".py":ast.parse(f.read_text())
plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=a.stage,seed=2026111111,configs=configs,selected_by_core=selected,arms=arms,sensitivity_arms=sensitivity,profile_arms=profile_arms,windows=windows,calls_per_window=count,warmup_calls=2,profile_calls=profile_calls,heads=32,Dk=128,Dv=128,independent_processes_per_core=1 if a.stage=="screen_v2" else 3,
 source_ids="Unchanged minimal ServeGen sample-ID geometries; q/k/v/g/beta use captured A3B trained layer0 rows with modulo replay beyond4096 rows",state_condition="Initial canonical state zeros; real output/scratch allocations and packing inside the operator; reset and own-arm warmup outside timing",
 controls=dict(A_A_limit=.05,randomized_windows=True,balanced_physical_domains=True,LD_PRELOAD_cleared=True,separate_observer_DSO=True,pipeline_lock=True,standby_pause_restore=True),
 hashes={str(f.relative_to(R)):sha(f) for f in files},
 scope="Complete CPU KDA numerical operator on captured trained A3B operands. This stage tunes the existing AMX candidate, not the GPU-port baseline. Profile clocks use a separate binary. No full-model, production request replay, GPU hardware, or SLO claim is inferred.")
write(P/"plan.json",plan);print("FROZEN",a.stage,"processes",len(configs),"geometry cells",sum(len(selected[str(x["cores"])]) for x in configs),"arms",len(arms)+2,flush=True)
