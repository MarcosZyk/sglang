"""Check full-hook clock exclusion and real decode parity. Docker; no model load."""
from pathlib import Path
import argparse,ast,contextvars,hashlib,json,sys
assert Path("/.dockerenv").exists()
pkg=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(pkg))
from bench.layer_clock import CacheExclusion
p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);args=p.parse_args()
for rel in ("bench/layer_clock.py","bench/run_once.py","runtime/serving.py"):
 ast.parse((pkg/rel).read_text(),filename=rel)
context=contextvars.ContextVar("functional_layer",default=None)
class Hook:
 calls=0
 policy="test"
 def __call__(self,value,fail=False):
  self.calls+=1;value.append(self.calls)
  if fail:raise ValueError("original hook failure")
  return value
h=Hook();ticks=iter((100,900,1000,1500))
timed=CacheExclusion(h,context,clock=lambda:next(ticks))
outside=[];assert timed(outside) is outside and outside==[1] and timed.calls==1
row={"cache_excluded_ns":0,"cache_excluded_calls":0};token=context.set(row)
inside=[];assert timed(inside) is inside and inside==[2] and timed.calls==2
assert row=={"cache_excluded_ns":800,"cache_excluded_calls":1}
try:timed([],fail=True)
except ValueError as e:assert str(e)=="original hook failure"
else:raise AssertionError("Hook exception swallowed")
assert row=={"cache_excluded_ns":1300,"cache_excluded_calls":2}
context.reset(token)
import torch
from runtime import decode
from bench.decode_cache import ColdDecodeCache
torch.set_num_threads(4);torch.set_num_interop_threads(1)
fixture=pkg/"inputs/fixtures/decode.pt"
original=torch.load(fixture,weights_only=False)["args"]
cold=ColdDecodeCache();wrapped=CacheExclusion(cold,context)
def call(name,hook):
 values=list(original)
 for i in (10,11):values[i]=original[i].clone(memory_format=torch.preserve_format)
 decode.BEFORE_KERNEL=hook;decode.OP.reset_cpp_clocks(True)
 row={"cache_excluded_ns":0,"cache_excluded_calls":0};token=context.set(row)
 try:
  out,_=decode.forward(values,name,False)
  cpp,n=decode.OP.read_cpp_clock(0);assert n==1 and cpp>0
 finally:context.reset(token)
 result=(out.clone(),values[10],values[11])
 return result,row
reference,_=call("Base",cold);before=dict(decode.COUNTERS)
checks=[]
for name in ("Base","FuseRow1"):
 result,row=call(name,wrapped)
 assert before==decode.COUNTERS
 equal=[torch.equal(a,b) for a,b in zip(reference,result)]
 assert all(equal) and all(bool(torch.isfinite(x).all()) for x in result)
 assert row["cache_excluded_calls"]==1 and row["cache_excluded_ns"]>=cold.last["preparation_ns"]>0
 checks.append({"variant":name,"output_conv_state_recurrent_state_bitwise":equal,
  "complete_hook_contains_native_flush":True,"one_excluded_hook":True,"workspace_growth_zero":True})
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps({"complete":True,"model_loads":0,"performance_samples":0,
 "timer_return_mutation_and_exception_semantics":True,"unmeasured_layer_has_no_clock_calls":True,
 "functional_cores":4,"checks":checks,"fixture_sha256":sha(fixture),
 "source_sha256":{rel:sha(pkg/rel) for rel in ("bench/layer_clock.py","bench/run_once.py","runtime/serving.py","native/decode.cpp")},
 "verifier_sha256":sha(Path(__file__))},indent=2)+"\n")
print("LAYER_CLOCK_FUNCTIONAL_PASS",flush=True)
