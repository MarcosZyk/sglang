"""Measure candidate worker Scratch construction with output pages already pooled."""
from pathlib import Path
import argparse, hashlib, json, random, resource, statistics, sys, time
assert Path("/.dockerenv").exists()
ap=argparse.ArgumentParser();ap.add_argument("--rep",type=int,required=True);ap.add_argument("--chunk",type=int,default=64,choices=(32,64))
args=ap.parse_args()
root=Path("/workspace")
sys.path.insert(0,str(root/"research/kda_system"))
from balanced_affinity import configure, verify
cpus=configure(64)
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
import importlib.util
pool_so=root/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",pool_so)
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,2<<30)
original_so=root/".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
cached_so=root/".cache/torch_extensions/kda_cache_worker_reuse_20261130/kda_cache_worker_reuse.so"
torch.ops.load_library(str(original_so));torch.ops.load_library(str(cached_so))
affinity=verify(64,cpus)
trace_path=root/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
trace=torch.load(trace_path,weights_only=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rng=random.Random(20261201+args.rep)
cases=[]
for length in (326,1286,6843):
    ix=torch.arange(length)%trace["q"].shape[0]
    q,k,v,g,beta=[trace[name][ix].contiguous() for name in ("q","k","v","g","beta")]
    idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,length],dtype=torch.int32)
    initial=torch.zeros(3,32,128,128);state=initial.clone()
    def reset():state.copy_(initial)
    def original():return torch.ops.kda_cache.reference(q,k,v,g,beta,state,idx,cu,args.chunk,7,447)
    def cached():return torch.ops.kda_cache_worker_reuse.reference(q,k,v,g,beta,state,idx,cu,args.chunk,7,447)
    reset();ref_out=original()[0].clone();ref_state=state.clone()
    output_bytes=q.numel()*q.element_size()
    pool.reserve(output_bytes,1)
    pool.activate()
    arms={"original_A":original,"original_B":original,"worker_reuse":cached}
    try:
        checks={}
        for name,fn in arms.items():
            reset();out,alias=fn()
            assert alias.data_ptr()==state.data_ptr()
            checks[name]={"bitwise_output":bool(torch.equal(out,ref_out)),
                          "bitwise_state":bool(torch.equal(state,ref_state))}
            assert all(checks[name].values()),(length,name,checks[name])
            del out,alias
        for fn in arms.values():
            for _ in range(3):reset();fn()
        trials=[]
        for trial in range(20):
            order=list(arms);rng.shuffle(order)
            sample={"order":order,"ms":{},"minor_faults":{},"pool_hits":{},"pool_misses":{}}
            for name in order:
                reset()
                old=pool.stats();before=resource.getrusage(resource.RUSAGE_SELF)
                start=time.perf_counter_ns();arms[name]();end=time.perf_counter_ns()
                after=resource.getrusage(resource.RUSAGE_SELF);new=pool.stats()
                sample["ms"][name]=(end-start)/1e6
                sample["minor_faults"][name]=after.ru_minflt-before.ru_minflt
                sample["pool_hits"][name]=new["hits"]-old["hits"]
                sample["pool_misses"][name]=new["misses"]-old["misses"]
            trials.append(sample)
        med={name:statistics.median(t["ms"][name] for t in trials) for name in arms}
        aa=max(med["original_A"],med["original_B"])/min(med["original_A"],med["original_B"])-1
        cases.append({"length":length,"output_bytes":output_bytes,"checks":checks,"trials":trials,
                      "median_ms":med,"AA_deviation":aa,"AA_pass_5pct":aa<=0.05})
        print("WORKER_CASE",args.rep,length,{k:round(x,4) for k,x in med.items()},
              "AA",round(aa,4),flush=True)
    finally:
        pool.deactivate()
receipt={"complete":True,"rep":args.rep,"chunk":args.chunk,"cases":cases,"affinity":affinity,
         "pool_stats":pool.stats(),"trace_sha256":sha(trace_path),
         "source_sha256":{"original":sha(root/"research/kda_system/cache_tuning_20261111/kda_cache.cpp"),
                          "worker_reuse":sha(root/"research/kda_system/core_alloc_audit_20261130/kda_cache_worker_reuse.cpp")},
         "binary_sha256":{"original":sha(original_so),"worker_reuse":sha(cached_so),"pool":sha(pool_so)}}
out=root/"reports/kda_system/core_alloc_audit_20261130"
out.mkdir(parents=True,exist_ok=True)
(out/f"worker_c{args.chunk}_rep{args.rep}.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("COMPLETE",args.rep,flush=True)
