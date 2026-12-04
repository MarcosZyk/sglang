"""Exact-input A/C/A screen and independent confirmation. Docker only."""
from pathlib import Path
import argparse,importlib.util,json,math,random,statistics,subprocess,sys,time
assert Path("/.dockerenv").exists()
from team_common import ROOT,HERE,setup,exact,call,env_for,sha
DEST=ROOT/"reports/kda_system/adaptive_core_20261204";DEST.mkdir(parents=True,exist_ok=True)
cfg=json.loads((HERE/"config.json").read_text());cfg["candidates"] += ["team_shared","frozen"]
p=argparse.ArgumentParser();p.add_argument("--phase",choices=("screen","confirm"),default="confirm")
p.add_argument("--cores",type=int);p.add_argument("--seed",type=int);p.add_argument("--choice")
a=p.parse_args()
if a.cores is None:
 phase=a.phase
 chosen=json.loads((DEST/"final_selection.json").read_text())["by_core"] if phase=="confirm" else {}
 records=[]
 for seed in cfg[phase+"_seeds"]:
  order=list(cfg["cores"]);random.Random(seed).shuffle(order)
  for n in order:
   cmd=[sys.executable,str(Path(__file__).resolve()),"--phase",phase,"--cores",str(n),"--seed",str(seed)]
   if phase=="confirm":cmd += ["--choice",chosen[str(n)]["variant"]]
   subprocess.run(cmd,env=env_for(n),check=True,timeout=180)
   records.append(json.loads((DEST/f"final_{phase}_c{n}_seed{seed}.json").read_text()))
 if phase=="screen":
  selection={"complete":True,"rule":"Highest median paired speedup in screening; confirmation uses independent seeds. No serving route change.","by_core":{}}
  for n in cfg["cores"]:
   scores={}
   for name in cfg["candidates"]:
    rows=[r for x in records if x["cores"]==n for r in x["pairs"] if r["variant"]==name]
    scores[name]=statistics.median(r["speedup"] for r in rows)
   best=max(scores,key=scores.get)
   selection["by_core"][str(n)]={"variant":best,"screen_median_speedups":scores}
  (DEST/"final_selection.json").write_text(json.dumps(selection,indent=2)+"\n")
 (DEST/f"final_{phase}_runs.json").write_text(json.dumps({"complete":True,"runs":[{"cores":r["cores"],"seed":r["seed"],"file":f'final_{phase}_c{r["cores"]}_seed{r["seed"]}.json'} for r in records]},indent=2)+"\n")
 print("ADAPTIVE_CAMPAIGN_COMPLETE",phase,flush=True)
 sys.exit()
n=a.cores;seed=a.seed
torch,workers,receipt,manifest=setup(n)
vals,raw,capture_sha=exact(torch);initial=vals[5].clone()
names=cfg["candidates"] if a.phase=="screen" else [a.choice]
assert all(name in cfg["candidates"] for name in names)
poolpath=ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
assert sha(poolpath)==manifest[str(poolpath.relative_to(ROOT))]
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",poolpath)
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,8<<30);assert pool.reserve(vals[0].numel()*2,4);pool.activate()
def reset():vals[5].copy_(initial)
def invoke(name,profile=False):
 reset();return call(torch,vals,name,cfg["window"],profile)
for name in ["frozen"]+names:
 for _ in range(6):
  result=invoke(name);del result
pool_before=dict(pool.stats())
growth_before={"frozen":int(torch.ops.kda_head_reuse.scratch_growth_count()),"adaptive":int(torch.ops.kda_adaptive.growth()),"shared":int(torch.ops.kda_budget_team.growth())}
def block(name):
 samples=[]
 for _ in range(5):
  reset();t0=time.perf_counter_ns();result=call(torch,vals,name,cfg["window"])
  samples.append((time.perf_counter_ns()-t0)/1e6);del result
 return {"samples_ms":samples,"median_ms":statistics.median(samples)}
schedule=[(name,r) for name in names for r in range(cfg["rounds"])]
random.Random(seed*100+n).shuffle(schedule)
pairs=[]
for name,r in schedule:
 before=block("frozen");candidate=block(name);after=block("frozen")
 baseline=(before["median_ms"]+after["median_ms"])/2
 pair={"variant":name,"round":r,"before":before,"candidate":candidate,"after":after,
 "baseline_ms":baseline,"speedup":baseline/candidate["median_ms"],
 "aa_relative":abs(before["median_ms"]-after["median_ms"])/baseline}
 pairs.append(pair)
profiles=[]
for name in ["frozen"]+names:
 for r in range(3):
  result=invoke(name,True);m=result[2].tolist();del result
  if name=="frozen":
   cc=[int(x[14]) for x in m];pc=[int(x[13]) for x in m]
   prep=sum(x[4] for x in m);consume=sum(x[5] for x in m)
   loop=max(x[7] for x in m);idle=None
  else:
   cc=[int(x[3]) for x in m];pc=[int(x[2]) for x in m]
   prep=sum(x[8] for x in m);consume=sum(x[9] for x in m)
   loop=max(x[10] for x in m);idle=sum(x[7] for x in m)/max(1,sum(x[6] for x in m))
  profiles.append({"variant":name,"rep":r,"rows":m,
   "workers_with_consume":sum(x>0 for x in cc),"workers_with_prepare":sum(x>0 for x in pc),
   "consume_histogram":{str(c):cc.count(c) for c in sorted(set(cc))},
   "prepare_chunks":sum(pc),"consume_chunks":sum(cc),
   "prepare_worker_wall_sum_ms":prep,"consume_worker_wall_sum_ms":consume,
   "max_worker_loop_ms":loop,"idle_scan_fraction":idle if name=="queue32" else None,"team_wait_worker_wall_sum_ms":sum(x[7] for x in m)*1e-6 if name=="team_shared" else None})
growth_after={"frozen":int(torch.ops.kda_head_reuse.scratch_growth_count()),"adaptive":int(torch.ops.kda_adaptive.growth()),"shared":int(torch.ops.kda_budget_team.growth())}
assert growth_before==growth_after
pool_after=dict(pool.stats());assert pool_after["misses"]==pool_before["misses"];pool.deactivate()
record={"complete":True,"phase":a.phase,"cores":n,"seed":seed,"window":cfg["window"],
 "pairs":pairs,"profiles":profiles,"workers":workers,"receipt":receipt,"capture_sha256":capture_sha,
 "script_sha256":sha(__file__),"config_sha256":sha(HERE/"config.json"),"selection_sha256":sha(DEST/"final_selection.json"),
 "zero_warm_scratch_growth":True,"zero_pool_misses":True,"pool_before":pool_before,"pool_after":pool_after}
(DEST/f"final_{a.phase}_c{n}_seed{seed}.json").write_text(json.dumps(record,indent=2)+"\n")
print("ADAPTIVE_BENCH",a.phase,n,seed,{name:round(statistics.median(r["speedup"] for r in pairs if r["variant"]==name),4) for name in names},"max_AA",round(max(r["aa_relative"] for r in pairs),4),flush=True)
