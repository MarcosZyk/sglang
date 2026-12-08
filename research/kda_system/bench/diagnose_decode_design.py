"""Docker-only B8/P64 decode design diagnosis; production native stays unchanged."""
from pathlib import Path
import argparse, csv, hashlib, json, os, statistics, sys, tarfile
PACKAGE=Path(__file__).resolve().parent.parent
BUILD=PACKAGE/"build/native/decode_design"
NAMES={"Base":(0,0,1),"HeadStaged":(1,0,1),"FuseRow1":(2,0,1),
       "FuseTile":(3,0,1),"BaseTimed":(4,0,1),"FuseTimed":(5,0,1)}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2)+"\n")
def replace(source,old,new):
    assert source.count(old)==1,(old,source.count(old))
    return source.replace(old,new)
def build():
    import torch
    from torch.utils.cpp_extension import load
    BUILD.mkdir(parents=True,exist_ok=True)
    source=(PACKAGE/"native/decode.cpp").read_text().replace("kda_decode_custom","kda_decode_design")
    extra=r"""
constexpr int DIAG_MAX=128;
struct alignas(64) Worker {
 int64_t entry=0,done=0,tid=0,cpu=0,jobs=0,phase[4]{},calls[4]{};
};
struct Stage {int64_t start=0,finish=0;Worker workers[DIAG_MAX];};
Stage stages[3]{};
int64_t cpp_start=0,cpp_finish=0;
bool recording=false;int original_mode=0;
thread_local Worker* current_worker=nullptr;
int64_t ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
 std::chrono::steady_clock::now().time_since_epoch()).count();}
struct JobScope {
 Worker* w=nullptr;
 JobScope(int stage){
  if(recording){
   w=&stages[stage].workers[omp_get_thread_num()];current_worker=w;
   if(!w->entry){w->entry=ns();w->tid=syscall(SYS_gettid);w->cpu=sched_getcpu();}
   ++w->jobs;
  }
 }
 ~JobScope(){if(w)w->done=ns();}
};
struct PhaseScope {
 Worker* w=nullptr;int p;int64_t start=0;
 PhaseScope(int phase):p(phase){if(recording){w=current_worker;start=ns();}}
 ~PhaseScope(){if(w){w->phase[p]+=ns()-start;++w->calls[p];}}
};
void begin_stage(int i){if(recording)stages[i].start=ns();}
void end_stage(int i){if(recording)stages[i].finish=ns();}
at::Tensor report(){
 auto result=at::zeros({4,129,16},at::TensorOptions().dtype(at::kLong));
 auto* p=result.data_ptr<int64_t>();
 p[(3*129)*16]=cpp_start;p[(3*129)*16+1]=cpp_finish;
 p[(3*129)*16+2]=omp_get_max_threads();p[(3*129)*16+3]=original_mode;
 for(int s=0;s<3;++s){
  p[(s*129)*16]=stages[s].start;p[(s*129)*16+1]=stages[s].finish;
  for(int i=0;i<omp_get_max_threads();++i){
   const auto& w=stages[s].workers[i];auto* q=p+(s*129+i+1)*16;
   q[0]=w.entry;q[1]=w.done;q[2]=w.tid;q[3]=w.cpu;q[4]=w.jobs;
   for(int j=0;j<4;++j){q[5+j]=w.phase[j];q[9+j]=w.calls[j];}
  }
 }
 return result;
}
"""
    source=replace(source,"#include <omp.h>","#include <omp.h>\n#include <sched.h>\n#include <unistd.h>\n#include <sys/syscall.h>")
    source=replace(source,"constexpr int D=128;","constexpr int D=128;\n"+extra)
    source=replace(source,"float* local) {","float* local) {\n PhaseScope phase(0);")
    source=replace(source,"Operands& z){","Operands& z){\n PhaseScope phase(1);")
    source=replace(source,"int start,float* out){","int start,float* out){\n PhaseScope phase(2);")
    source=replace(source,"int count,float* out){","int count,float* out){\n PhaseScope phase(2);")
    source=replace(source,"int h,float* x){","int h,float* x){\n PhaseScope phase(3);")
    source=replace(source," bool preserve,bool profile){", """ bool preserve,bool profile){
 original_mode=mode;recording=mode>=4;
 if(recording){cpp_start=ns();for(auto& s:stages)s=Stage{};}
 """)
    source=replace(source,'TORCH_CHECK((mode==0 || mode==2) && style==0 && unroll==1,"configuration");',
       'TORCH_CHECK(mode>=0 && mode<=5 && style==0 && unroll==1,"diagnostic configuration");\n if(mode==4)mode=0;else if(mode==5)mode=2;')
    source=replace(source," if(mode==0){"," if(mode==0 || mode==1){")
    source=replace(source,"for(int job=0;job<B*H*4;++job){FTZ ftz;int nh=job/4,iv=job%4,n=nh/H,h=nh%H;",
       "for(int job=0;job<B*H*(mode==1?1:4);++job){JobScope work(1);FTZ ftz;int nh=mode==1?job:job/4,iv=mode==1?0:job%4,n=nh/H,h=nh%H;")
    source=replace(source,"    tile32(s,z,iv*32,out);\n    for(int d=iv*32;d<(iv+1)*32;d+=16)",
       "    if(mode==1){for(int t=0;t<4;++t)tile32(s,z,t*32,out);}else tile32(s,z,iv*32,out);\n    for(int d=iv*32;d<(mode==1?D:(iv+1)*32);d+=16)")
    source=replace(source,"a.co+nh*D+(iv+1)*32,BF(0)","a.co+nh*D+(mode==1?D:(iv+1)*32),BF(0)")
    source=replace(source," }else if(mode==2){"," }else if(mode==2 || mode==3){")
    source=replace(source,"   recur(a.state+(ip[n]*H+h)*D*D,z,0,D,out,style,unroll);norm(a,n,h,out);",
       "   float* state_head=a.state+(ip[n]*H+h)*D*D;\n   if(mode==3){for(int t=0;t<4;++t)tile32(state_head,z,t*32,out);}\n   else recur(state_head,z,0,D,out,style,unroll);\n   norm(a,n,h,out);")
    # Keep the original parallel-for forms: no new team or work-sharing scheme.
    needle="  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H;++job){FTZ ftz;"
    assert source.count(needle)==3
    for stage in (0,2,0):
        source=source.replace(needle,f"  begin_stage({stage});\n  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H;++job){{JobScope work({stage});FTZ ftz;",1)
    source=replace(source,"  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H*(mode==1?1:4);",
       "  begin_stage(1);\n  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H*(mode==1?1:4);")
    source=replace(source,"  if(profile){times[0]","  end_stage(0);\n  if(profile){times[0]")
    source=replace(source,"  if(profile){times[1]","  end_stage(1);\n  if(profile){times[1]")
    source=replace(source,"  if(profile)times[2]","  end_stage(2);\n  if(profile)times[2]")
    source=replace(source," }\n if(profile)times[3]","  end_stage(0);\n }\n if(recording)cpp_finish=ns();\n if(profile)times[3]")
    source=replace(source,"TORCH_LIBRARY(kda_decode_design,m){",
       'TORCH_LIBRARY(kda_decode_design,m){\n m.def("report() -> Tensor");m.impl("report",kda_decode_design::report);')
    generated=BUILD/"design.cpp";generated.write_text(source)
    os.environ["MAX_JOBS"]="2"
    binary=load(name="decode_design",sources=[str(generated)],build_directory=str(BUILD),
       extra_cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp","-ffp-contract=off"],
       extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
    write(BUILD/"manifest.json",{"production_source_sha256":sha(PACKAGE/"native/decode.cpp"),
       "diagnostic_source_sha256":sha(generated),"binary_sha256":sha(Path(binary)),
       "scope":"HeadStaged/FuseTile counterfactuals; clocks only in modes 4/5; production native unchanged"})
def load_op():
    import torch
    torch.ops.load_library(str(BUILD/"decode_design.so"))
    return torch.ops.kda_decode_design
def validate(capture,dest):
    import torch
    sys.path.insert(0,str(PACKAGE))
    from runtime import decode
    torch.set_num_threads(64);torch.set_num_interop_threads(1)
    original=torch.load(capture,weights_only=False)["args"]
    assert original[0].shape==(8,12288) and original[11].shape[1:]==(32,128,128)
    production=decode.OP;diagnostic=load_op()
    def call(name,op):
        values=list(original)
        for i in (10,11):values[i]=values[i].clone()
        decode.OP=op
        output,_=decode.forward(values,name,False)
        return output.clone(),values[10],values[11]
    reference=call("Base",production)
    decode.CONFIGS.update(NAMES)
    checks=[]
    for name in NAMES:
        call(name,diagnostic)
        before=dict(decode.COUNTERS)
        result=call(name,diagnostic)
        equal=[torch.equal(a,b) for a,b in zip(reference,result)]
        finite=[bool(torch.isfinite(a).all()) for a in result]
        assert all(equal) and all(finite) and before==decode.COUNTERS,(name,equal,finite)
        checks.append({"variant":name,"output_conv_recurrent_bitwise":equal,"finite":finite,"workspace_growth_zero":True})
    decode.OP=production
    write(dest,{"complete":True,"model_loads":0,"performance_samples":0,"capture":str(capture),
        "capture_sha256":sha(capture),"reference":"Production Base, fresh identical captured B8 state",
        "checks":checks,"manifest":json.loads((BUILD/"manifest.json").read_text())})
    print("DESIGN_FUNCTIONAL_COMPLETE",len(checks),flush=True)
def install():
    import torch,time
    from runtime import decode,serving
    diagnostic=load_op();production=decode.OP
    decode.CONFIGS.update(NAMES)
    class Probe:
        def pack(self,*args):return production.pack(*args)
        def forward(self,*args):
            row=serving._LAYER.get()
            # Unobserved layers retain production Base/Fuse execution.
            if row is None:
                values=list(args);values[-5]=0 if values[-5]==4 else 2 if values[-5]>=2 else 0
                return production.forward(*values)
            active=row["mode"]=="DECODE"
            if not active:return production.forward(*args)
            is_reference=row["control"]["case"].startswith("reference")
            op=production if is_reference else diagnostic
            start=time.perf_counter_ns();output=op.forward(*args)
            row["design_native_call_us"]=(time.perf_counter_ns()-start)/1000
            row["design_pending"]=not is_reference and args[-5]>=4
            row["design_implementation"]="production" if is_reference else "counterfactual"
            return output
    decode.OP=Probe()
    old_append=serving.append
    def append(path,row):
        if path==serving.TRACE and row.pop("design_pending",False):
            row["design_report"]=diagnostic.report().tolist()
        old_append(path,row)
    serving.append=append
def summarize(run,dest,source_commit):
    read=lambda p:json.loads(p.read_text())
    lines=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
    status=read(run/"load0/status.json");restored=read(run/"isolation/restored.json")
    assert status["complete"] and status["server_exited"] and status["config"]["cores"]==64
    assert restored["complete"] and not restored["errors"] and not restored["affinity_mismatches"]
    assert not (run/"isolation/session_error.json").exists()
    raw=lines(run/"load0/raw_samples.jsonl");traces=lines(run/"load0/layer_trace.jsonl")
    paired=read(run/"load0/paired.json")
    jobs=status["config"]["jobs"];cpus=[range(8,40),range(48,80),range(88,120)]
    expected=[cpus[i%3][i//3] for i in range(64)]
    assert len(raw)==status["sample_count"]==53 and len(status["pairs"])==11
    assert len({r["input_sha256"] for r in raw})==len({r["output_sha256"] for r in raw})==1
    for r in raw:
        assert r["coverage"]=={"extend":1,"decode":63,"batch":8,"input_length":128,"cached_tokens":0}
        assert r["workers"]["worker_cpus"]==expected and all(x==1 for x in r["workers"]["worker_affinity_counts"])
        ts=[t for t in traces if t["control"]["sample"]==r["sample"]]
        assert [t["mode"] for t in ts]==["EXTEND"]+["DECODE"]*63
        assert all(t["batch_size"]==t["tokens"]==8 for t in ts[1:])
        if r["phase"]=="main":
            assert all(v==0 for d in r["workspace_delta"][1:] for v in d.values())
            assert abs(statistics.mean(t["operator_ms"] for t in ts[1:])-r["metrics"]["decode_operator_ms"])<1e-12
    rows=[dict(case=r["case"],baseline=r["baseline"],candidate=r["candidate"],
        baseline_us=r["baseline_ms"]*1000,candidate_us=r["candidate_ms"]*1000,
        speedup=r["paired_ratio"],median_aa_pct=r["median_aa_pct"],max_aa_pct=r["max_aa_pct"],pairs=r["pairs"])
        for r in paired["rows"] if r["metric"]=="decode_operator_ms"]
    direct=[{"case":r["case"],"round":r["round"],"A1_us":r["A1"]*1000,
        "C_us":r["C"]*1000,"A2_us":r["A2"]*1000,"saved_us":((r["A1"]+r["A2"])/2-r["C"])*1000,
        "speedup":r["ratio"],"aa_pct":r["aa_pct"]} for r in paired["pairs"] if r["metric"]=="decode_operator_ms"]
    for row in rows:
        row["paired_saved_us"]=statistics.median(r["saved_us"] for r in direct if r["case"]==row["case"])
    with (dest/"counterfactual_pairs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(direct[0]));w.writeheader();w.writerows(direct)
    write(dest/"counterfactuals.json",{"rows":rows,"no_cross_pair_multiplication":True,
        "scope":"Same model process, B8/P64; diagnostic comparisons, not replacement paper data"})
    with (dest/"counterfactuals.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Expose wrapper cost and diagnostic endpoint differences without resampling.
    boundaries=[]
    for job in jobs:
        for name in job["contrast"]:
            ts=[t for t in traces if t["mode"]=="DECODE" and t["control"]["phase"]=="main"
                and t["control"]["case"]==job["id"] and t["control"]["variant"]==name]
            boundaries.append({"case":job["id"],"variant":name,"steps":len(ts),
                "implementation":ts[0]["design_implementation"],
                "operator_mean_us":statistics.mean(t["operator_ms"]*1000 for t in ts),
                "native_call_mean_us":statistics.mean(t["design_native_call_us"] for t in ts),
                "python_route_outside_call_mean_us":statistics.mean(t["operator_ms"]*1000-t["design_native_call_us"] for t in ts)})
    write(dest/"call_boundaries.json",{"scope":"Existing raw traces, no new sampling; timed variants have inner probes",
        "rows":boundaries})
    profiles={}
    tids=None
    for variant in ("BaseTimed","FuseTimed"):
        selected=[t for t in traces if t["mode"]=="DECODE" and t["control"]["phase"]=="main" and t["control"]["variant"]==variant]
        assert len(selected)==(126 if variant=="BaseTimed" else 63)
        all_costs=[];all_stages=[]
        for t in selected:
            report=t["design_report"];stages=[];c0,c1=report[3][0][:2]
            for i,stage in enumerate(report[:3]):
                start,finish=stage[0][:2]
                if not start:continue
                workers=stage[1:65]
                assert [w[3] for w in workers]==expected and len({w[2] for w in workers})==64
                current={w[2] for w in workers}
                if tids is None:tids=current
                assert current==tids
                assert sum(w[4] for w in workers)==(1024 if variant=="BaseTimed" and i==1 else 256)
                phase_ns=[statistics.mean(w[5+j] for w in workers) for j in range(4)]
                calls=[sum(w[9+j] for w in workers) for j in range(4)]
                stages.append({"stage":i,"region_us":(finish-start)/1000,
                    "first_entry_us":(min(w[0] for w in workers)-start)/1000,
                    "latest_entry_us":(max(w[0] for w in workers)-start)/1000,
                    "after_last_done_us":(finish-max(w[1] for w in workers))/1000,
                    "mean_worker_span_us":statistics.mean((w[1]-w[0])/1000 for w in workers),
                    "max_worker_span_us":max((w[1]-w[0])/1000 for w in workers),
                    **{name+"_worker_mean_us":phase_ns[j]/1000 for j,name in enumerate(("conv","preparation","consume","norm"))},
                    **{name+"_calls":calls[j] for j,name in enumerate(("conv","preparation","consume","norm"))}})
            assert len(stages)==(3 if variant=="BaseTimed" else 1)
            region=sum(s["region_us"] for s in stages);cpp=(c1-c0)/1000
            call=t["design_native_call_us"];operator=t["operator_ms"]*1000
            all_stages.append(stages)
            all_costs.append({"operator_us":operator,"c10_native_call_us":call,"cpp_body_us":cpp,
                "parallel_regions_us":region,"cpp_outside_regions_us":cpp-region,
                "c10_call_outside_cpp_us":call-cpp,"python_route_outside_call_us":operator-call,
                **{name+"_worker_mean_us":sum(s[name+"_worker_mean_us"] for s in stages) for name in ("conv","preparation","consume","norm")}})
        profiles[variant]={"steps":len(selected),"mean":{k:statistics.mean(r[k] for r in all_costs) for k in all_costs[0]},
            "stages_mean":[{k:statistics.mean(s[i][k] for s in all_stages) for k in all_stages[0][i]} for i in range(len(all_stages[0]))]}
    write(dest/"profiles.json",{"scope":"Clocks enabled only in BaseTimed/FuseTimed; per-worker phase means are not additive wall-time partitions",
        "profile_includes_clock_overhead":True,"latest_entry_contains_compute_overlap":True,"variants":profiles})
    audits=lines(run/"isolation/audits.jsonl")
    overlap=max(len(a["outside_userspace_overlap"]) for a in audits);assert overlap==0
    manifest=read(BUILD/"manifest.json")
    assert manifest["production_source_sha256"]==sha(PACKAGE/"native/decode.cpp")
    write(dest/"provenance.json",{"source_commit":source_commit,"status_source_sha256":status["source_sha256"],
        "native_receipt":status["native_receipt"],"diagnostic_build":manifest,"script_sha256":sha(Path(__file__)),
        "production_cpp_sha256":sha(PACKAGE/"native/decode.cpp"),
        "production_binary_sha256":sha(PACKAGE/"build/native/kda_decode_custom_20261202/kda_decode_custom_20261202.so"),
        "openmp_library_sha256":status["openmp_library_sha256"],"input_sha256":status["input_sha256"],
        "output_sha256":status["output_sha256"],"config":status["config"],"model_revision":status["model_revision"],
        "restoration_complete":True,"outside_userspace_overlap_max":overlap})
    archive=dest/"raw_p64.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:tar.add(run,arcname=run.name)
    write(dest/"raw_manifest.json",{"archives":[{"path":archive.name,"bytes":archive.stat().st_size,"sha256":sha(archive)}]})
    print(json.dumps({"complete":True,"rows":rows,"profiles":profiles},indent=2),flush=True)
if __name__=="__main__":
    assert Path("/.dockerenv").exists()
    p=argparse.ArgumentParser();p.add_argument("--build",action="store_true");p.add_argument("--validate",type=Path)
    p.add_argument("--run",type=Path);p.add_argument("--dest",type=Path);p.add_argument("--source-commit")
    a=p.parse_args()
    if a.build:build()
    elif a.validate:validate(a.validate,a.dest)
    else:summarize(a.run,a.dest,a.source_commit)
