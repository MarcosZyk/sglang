"""Opt-in whole-prefill-operator replay of final policies, without serving route changes."""
from pathlib import Path
import argparse,importlib.util,json,random,statistics,subprocess,sys,time
assert Path("/.dockerenv").exists()
from team_common import ROOT,HERE,setup,env_for,sha
DEST=ROOT/"reports/kda_system/adaptive_core_20261204"
p=argparse.ArgumentParser();p.add_argument("--cores",type=int);p.add_argument("--seed",type=int);a=p.parse_args()
selection=json.loads((DEST/"final_selection.json").read_text())
if a.cores is None:
 for seed in (30,31,32):
  order=[32,48,64,80];random.Random(seed).shuffle(order)
  for n in order:
   subprocess.run([sys.executable,str(HERE/"graph_benchmark.py"),"--cores",str(n),"--seed",str(seed)],env=env_for(n),check=True,timeout=180)
 (DEST/"graph_runs.json").write_text(json.dumps({"complete":True,"cores":[32,48,64,80],"seeds":[30,31,32]},indent=2)+"\n")
 print("BUDGET_GRAPH_CAMPAIGN_COMPLETE",flush=True);sys.exit()
n=a.cores;torch,workers,_,manifest=setup(n)
build=ROOT/".cache/torch_extensions/kda_budget_graph_20261204"
receipt=json.loads((build/"receipt.json").read_text());assert sha(build/"kda_budget_graph_20261204.so")==receipt["binary_sha256"]
torch.ops.load_library(str(build/"kda_budget_graph_20261204.so"))
old=torch.ops.kda_paper_prefill;new=torch.ops.kda_budget_graph
path=ROOT/"reports/kda_system/core_scaling_20261204/captures/L16384.pt"
capture_sha=sha(path)
assert capture_sha==json.loads((ROOT/"reports/kda_system/core_scaling_20261204/numerical_validation.json").read_text())["capture_sha256"]
raw=torch.load(path,map_location="cpu",weights_only=False)["args"]
raw[10]=raw[10].clone();raw[11]=raw[11].clone();conv_initial=raw[10].clone();state_initial=raw[11].clone()
T=raw[0].size(0);H=raw[11].size(1);assert (T,H)==(16384,32) and not raw[17]
old.reserve_forward_workspace(raw[0],T,H);new.reserve_forward_workspace(raw[0],T,H)
modes={"frozen":0,"uniform1":1,"balanced":2,"queue32":3,"team_shared":4}
name=selection["by_core"][str(n)]["variant"]
def reset():raw[10].copy_(conv_initial);raw[11].copy_(state_initial)
def invoke(which,profile=False):
 return old.forward(*raw,3,profile) if which=="baseline" else new.forward(*raw,modes[which],profile)
# Test complete convolution/gate/core/norm outputs and both state aliases.
torch.manual_seed(88+n)
state_initial.normal_(0,.01);conv_initial.normal_(0,.01)
reset();ref=invoke("baseline")[0].clone();sr=raw[11].clone();cr=raw[10].clone()
checks=[]
for candidate in modes:
 reset();out,_=invoke(candidate)
 checks.append({"variant":candidate,"output_bitwise":torch.equal(out,ref),"state_bitwise":torch.equal(raw[11],sr),"conv_state_bitwise":torch.equal(raw[10],cr)})
 assert all(checks[-1][k] for k in ("output_bitwise","state_bitwise","conv_state_bitwise")),checks[-1]
 del out
del ref,sr,cr
# Restore the exact captured initial states for timing.
saved=torch.load(path,map_location="cpu",weights_only=False)["args"]
conv_initial.copy_(saved[10]);state_initial.copy_(saved[11]);del saved
poolpath=ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
assert sha(poolpath)==manifest[str(poolpath.relative_to(ROOT))]
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",poolpath);pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,8<<30)
assert pool.reserve(T*H*128*2,4) and pool.reserve(T*H*128*2*3,4);pool.activate()
def effective(which):return "baseline" if which=="frozen" else which
for candidate in ("baseline",effective(name)):
 for _ in range(6):
  reset();result=invoke(candidate);del result
def counts():return {"old":int(torch.ops.kda_head_reuse.scratch_growth_count()),"adaptive":int(torch.ops.kda_adaptive.growth()),"team":int(torch.ops.kda_budget_team.growth()),"pool_misses":int(pool.stats()["misses"])}
before=counts()
def block(which):
 samples=[]
 for _ in range(3):
  reset();t0=time.perf_counter_ns();result=invoke(which)
  samples.append((time.perf_counter_ns()-t0)/1e6);del result
 return {"samples_ms":samples,"median_ms":statistics.median(samples)}
pairs=[]
for r in range(3):
 b=block("baseline");c=block(effective(name));e=block("baseline");base=(b["median_ms"]+e["median_ms"])/2
 pairs.append({"round":r,"variant":name,"before":b,"candidate":c,"after":e,"baseline_ms":base,"speedup":base/c["median_ms"],"aa_relative":abs(b["median_ms"]-e["median_ms"])/base})
phases=[]
for r in range(3):
 for which in ("baseline",effective(name)):
  reset();result=invoke(which,True);times=result[1].tolist();del result
  assert len(times)==5
  phases.append({"rep":r,"variant":which,"prepare_ms":times[0],"short_conv_ms":times[1],"gate_beta_ms":times[2],"recurrence_ms":times[3],"gated_norm_ms":times[4],"total_ms":sum(times)})
after=counts();assert after==before,(before,after);pool.deactivate()
record={"complete":True,"cores":n,"seed":a.seed,"variant":name,"pairs":pairs,"phases":phases,
 "checks":checks,"workers":workers,"receipt":receipt,"capture_sha256":capture_sha,
 "zero_warm_scratch_growth":True,"zero_pool_misses":True,"counter_before":before,"counter_after":after,
 "selection_sha256":sha(DEST/"final_selection.json"),"script_sha256":sha(__file__)}
(DEST/f"graph_c{n}_seed{a.seed}.json").write_text(json.dumps(record,indent=2)+"\n")
print("BUDGET_GRAPH_BENCH",n,a.seed,name,round(statistics.median(r["speedup"] for r in pairs),4),"max_AA",round(max(r["aa_relative"] for r in pairs),4),flush=True)
