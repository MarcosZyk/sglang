"""Count subnormals in the original recurrence on two captured layers; Docker only."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
assert Path("/.dockerenv").exists(),"Use Docker"
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P/"bench"))
ap=argparse.ArgumentParser()
ap.add_argument("--config",required=True);ap.add_argument("--captures")
ap.add_argument("--dest",required=True);ap.add_argument("--isolation-dir",required=True)
ap.add_argument("--kind",choices=("reference","instrumented"))
a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());a.captures=a.captures or cfg["subnormal_captures"];dest=Path(a.dest);dest.mkdir(parents=True,exist_ok=True)
B=P/"build/native";D=B/"ggml_subnormal"
from isolation_watch import require_live
from cpu_plan import plan
from openmp_config import configure,pin
workers=plan(cfg["cores"],cfg["worker_order"])["worker_cpus"]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+"\n")
if not a.kind:
    # Preserve original library and algorithm; patch only integer bit counters
    # in a separate ignored source tree and load it in an independent process.
    require_live(a.isolation_dir)
    src=P/"build/external/llama.cpp/ggml";target=D/"source"
    shutil.copytree(src,target,dirs_exist_ok=True)
    path=target/"src/ggml-cpu/ops.cpp";text=path.read_text()
    assert sha(src/"src/ggml-cpu/ops.cpp")=="32189d9b1242cc2dd504a983cedcf8845ec1567526062ded2ff61e88f439b7a8"
    helper=r"""
#include <immintrin.h>
#include <cstring>
static uint64_t kda_subnormal_rows[512][12];
extern "C" __attribute__((visibility("default"))) void kda_subnormal_reset() {
    std::memset(kda_subnormal_rows,0,sizeof(kda_subnormal_rows));
}
extern "C" __attribute__((visibility("default"))) const uint64_t * kda_subnormal_read() {
    return &kda_subnormal_rows[0][0];
}
static uint64_t kda_subnormal_bits(const float * data,int64_t n) {
    uint64_t total=0;int64_t i=0;
    const auto sign=_mm512_set1_epi32(0x7fffffff),limit=_mm512_set1_epi32(0x00800000),zero=_mm512_setzero_si512();
    for(;i+16<=n;i+=16) {
        auto bits=_mm512_and_si512(_mm512_loadu_si512(data+i),sign);
        total+=__builtin_popcount(unsigned(_mm512_cmpneq_epu32_mask(bits,zero)&_mm512_cmplt_epu32_mask(bits,limit)));
    }
    for(;i<n;++i){uint32_t bits;std::memcpy(&bits,data+i,4);bits&=0x7fffffff;total+=(bits!=0&&bits<0x00800000);}
    return total;
}
static void kda_subnormal_add(uint64_t * row,int field,const float * data,int64_t n,int64_t token) {
    uint64_t c=kda_subnormal_bits(data,n);row[field]+=c;
    if(c&&!row[10])row[10]=token+1;
}
"""
    marker="// ggml_compute_forward_gated_delta_net\n"
    assert text.count(marker)==1;text=text.replace(marker,helper+"\n"+marker)
    start=text.index(marker);end=text.index("template <typename T>\nstatic void ggml_compute_forward_gated_delta_net_t",start)
    body=text[start:end]
    needle="        const int64_t iv1 = ir % H; // head_index"
    assert body.count(needle)==1
    body=body.replace(needle,"        GGML_ASSERT(ir<512);auto * diag=kda_subnormal_rows[ir];diag[0]++;diag[1]=_mm_getcsr();\n"+needle)
    needle="            // state is stored transposed: s_out[j*S_v + i] = S[i][j]"
    body=body.replace(needle,"            kda_subnormal_add(diag,2,q_d,S_v,t);kda_subnormal_add(diag,3,k_d,S_v,t);\n            kda_subnormal_add(diag,4,v_d,S_v,t);kda_subnormal_add(diag,5,g_d,neg0,t);\n"+needle)
    needle="            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)"
    assert body.count(needle)==1
    body=body.replace(needle,"            kda_subnormal_add(diag,6,s_out,S_v*S_v,t);\n"+needle)
    needle="            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]"
    body=body.replace(needle,"            kda_subnormal_add(diag,7,delta,S_v,t);\n"+needle)
    needle="            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)"
    body=body.replace(needle,"            kda_subnormal_add(diag,8,s_out,S_v*S_v,t);\n"+needle)
    needle="            attn_data += S_v * H; // advance to next token"
    body=body.replace(needle,"            kda_subnormal_add(diag,9,attn_data,S_v,t);diag[11]=_mm_getcsr();\n"+needle)
    text=text[:start]+body+text[end:];path.write_text(text)
    driver=D/"driver";driver.mkdir(parents=True,exist_ok=True)
    (driver/"CMakeLists.txt").write_text('cmake_minimum_required(VERSION 3.14)\nproject(kda_diagnostic C CXX ASM)\nadd_subdirectory("'+str(target)+'" upstream)\n')
    cmake=P/"build/external/deps/cmake/data/bin/cmake"
    options=["-DCMAKE_BUILD_TYPE=Release","-DBUILD_SHARED_LIBS=ON","-DGGML_OPENMP=ON","-DGGML_NATIVE=ON",
        "-DGGML_CUDA=OFF","-DGGML_METAL=OFF","-DGGML_BLAS=OFF","-DGGML_BUILD_TESTS=OFF",
        "-DGGML_BUILD_EXAMPLES=OFF","-DGGML_LLAMAFILE=OFF"]
    subprocess.run([str(cmake),"-S",str(driver),"-B",str(D/"cmake"),*options],check=True)
    subprocess.run([str(cmake),"--build",str(D/"cmake"),"-j","4"],check=True)
    env=dict(os.environ);configure(env,workers,cfg["openmp_runtime"])
    env.update(OMP_NUM_THREADS=str(len(workers)),MKL_NUM_THREADS=str(len(workers)),OMP_THREAD_LIMIT=str(len(workers)),
        OMP_MAX_ACTIVE_LEVELS="1",OMP_WAIT_POLICY="ACTIVE",OPENBLAS_NUM_THREADS="1",AMX_KDA_ENABLED="0")
    for kind in ("reference","instrumented"):
        subprocess.run([sys.executable,*sys.argv,"--kind",kind],env=env,check=True)
    write(dest/"source_patch.json",{"upstream_commit":"a1798caa4710c4e0a59bdad63f2e8aae69e1b65f",
        "original_ops_sha256":sha(src/"src/ggml-cpu/ops.cpp"),"instrumented_ops_sha256":sha(path),
        "instrumentation":"Integer bit classification after original normalization, decay, delta, update and output; original floating math unchanged",
        "performance_from_instrumented_library":False,"options":options,"runner_sha256":sha(__file__)})
    print("SUBNORMAL_DIAGNOSTIC_COMPLETE",flush=True);sys.exit(0)
require_live(a.isolation_dir);os.sched_setaffinity(0,set(workers))
import ctypes,math,statistics,torch
torch.set_num_threads(len(workers));torch.set_num_interop_threads(1)
for name,folder in (("kda_float_env",B/cfg["float_env_binary_directory"]),
        ("kda_short_conv_fused_v2_20261128",B/"kda_short_conv_fused_v2_20261128")):
    torch.ops.load_library(str(folder/(name+".so")))
pin(workers,B);F=torch.ops.kda_float_env;F.set(False)
if a.kind=="instrumented":
    os.environ["MAX_JOBS"]="2"
    from torch.utils.cpp_extension import load
    libdir=D/"cmake/upstream/src";outdir=D/"adapter";outdir.mkdir(exist_ok=True)
    load(name="kda_llama_diag",sources=[str(P/"native/llama_cpp.cpp")],build_directory=str(outdir),
        extra_include_paths=[str(D/"source/include")],
        extra_cflags=["-O3","-march=native","-fopenmp","-DKDA_LLAMA_NAMESPACE=kda_llama_diag"],
        extra_ldflags=["-L"+str(libdir),"-Wl,-rpath,"+str(libdir),"-lggml-cpu","-lggml-base","-fopenmp"],
        is_python_module=False,verbose=True)
    L=torch.ops.kda_llama_diag;cpu=ctypes.CDLL(str(libdir/"libggml-cpu.so"))
    cpu.kda_subnormal_read.restype=ctypes.POINTER(ctypes.c_uint64)
else:
    torch.ops.load_library(str(B/"llama_cpp/stack/kda_llama_stack.so"));L=torch.ops.kda_llama_stack
def err(x,r):
    F.set(False);x=x.double();r=r.double()
    return {"bitwise":torch.equal(x,r),"finite":bool(torch.isfinite(x).all()),
        "nrms":float((x-r).square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-300))}
def operands(outer):
    mixed,raw_gate,raw_beta,_,weight,bias,alog,dtbias=outer[:8]
    T=mixed.shape[0];H=outer[11].shape[1];idx=outer[12].int().contiguous();cu=outer[13].int().contiguous()
    assert idx.tolist()==[0] and cu.tolist()==[0,T]
    conv=outer[10].clone();bias=torch.empty(0) if bias is None else bias.float().contiguous()
    qkv=torch.ops.kda_short_conv_fused_v2.prefill(mixed.T,weight.T.contiguous(),bias,conv,outer[14].gt(0),idx,cu,max(1,T//64)).T
    q,k,v=[x.view(T,H,128) for x in qkv.split(H*128,dim=1)]
    g=raw_gate.float().reshape(T,H,128).clone().add_(dtbias.float().reshape(1,H,128))
    factor=alog.float().reshape(1,H,1).exp()
    if math.isnan(outer[15]):torch.ops.aten.softplus.out(g,1,20,out=g);g.mul_(factor.neg())
    else:g.mul_(factor).sigmoid_().mul_(outer[15])
    beta=raw_beta.float().reshape(T,H).sigmoid_().contiguous()
    return q,k,v,g,beta,outer[11].clone()
results=[];samples=[];checks=[]
with torch.inference_mode():
    captures=sorted(Path(a.captures).glob("core_*.pt"));assert len(captures)==2,captures
    for path in captures:
        F.set(False);capture=torch.load(path,weights_only=False);ordinal=capture["ordinal"]
        q,k,v,g,b,initial=operands(capture["args"]);state=initial.clone();out=torch.empty_like(q)
        L.reserve(q,k,v,g,b,state,out,len(workers))
        expected={}
        for mode in (False,True):
            state.copy_(initial);audit=F.set(mode).tolist()
            assert all((r[2]&0x8040)==(0x8040 if mode else 0) for r in audit)
            if a.kind=="instrumented":cpu.kda_subnormal_reset()
            L.run_out(q,k,v,g,b,state,out,len(workers))
            expected[mode]=(out.clone(),state.clone())
            if a.kind=="instrumented":
                pointer=cpu.kda_subnormal_read();rows=[[int(pointer[i*12+j]) for j in range(12)] for i in range(32)]
                reference=torch.load(dest/("reference_"+str(ordinal)+"_"+str(int(mode))+".pt"),weights_only=False)
                errors=[err(x,r) for x,r in zip(expected[mode],reference)]
                assert all(e["finite"] and e["bitwise"] for e in errors),errors
                assert all(r[0]==1 and (r[1]&0x8040)==(0x8040 if mode else 0) for r in rows),rows
                results.append({"ordinal":ordinal,"ftz_daz":mode,"head_rows":rows,
                    "fields":["tasks","csr_in","q_sub","k_sub","v_sub","g_sub","state_decay_sub","delta_sub","state_update_sub","output_sub","first_token_plus1","csr_out"],
                    "totals":{name:sum(r[index] for r in rows) for index,name in enumerate(("tasks","csr_in","q_sub","k_sub","v_sub","g_sub","state_decay_sub","delta_sub","state_update_sub","output_sub","first_token_plus1","csr_out")) if index in range(2,10)},
                    "bitwise_vs_uninstrumented":errors,"capture_sha256":sha(path)})
            else:torch.save(expected[mode],dest/("reference_"+str(ordinal)+"_"+str(int(mode))+".pt"))
        errors=[err(x,r) for x,r in zip(expected[True],expected[False])]
        assert all(e["finite"] and e["nrms"]<=0.02 for e in errors),errors
        checks.append({"ordinal":ordinal,"comparison":"FTZ on/off","errors":errors})
        if a.kind=="reference":
            paired=[];growth=L.growth()
            for rep in range(3):
                ms=[]
                for role,mode in (("A1",False),("C",True),("A2",False)):
                    require_live(a.isolation_dir);state.copy_(initial);F.set(mode)
                    value=L.run_out(q,k,v,g,b,state,out,len(workers))
                    assert L.growth()==growth
                    assert torch.equal(out,expected[mode][0]) and torch.equal(state,expected[mode][1])
                    samples.append({"ordinal":ordinal,"round":rep,"role":role,"ftz_daz":mode,"cpp_ms":value})
                    ms.append(value)
                x,y,z=ms;paired.append({"off_ms":(x+z)/2,"on_ms":y,"speedup":(x+z)/(2*y),
                    "aa_pct":100*abs(x-z)/((x+z)/2)})
            results.append({"ordinal":ordinal,"pairs":paired,"off_ms":statistics.median(x["off_ms"] for x in paired),
                "on_ms":statistics.median(x["on_ms"] for x in paired),
                "speedup":statistics.median(x["speedup"] for x in paired),"capture_sha256":sha(path)})
write(dest/(a.kind+".json"),{"complete":True,"rows":results,"checks":checks,"samples":samples,
    "performance_samples":len(samples),"instrumentation_performance_not_reported":True})
print("SUBNORMAL_CASES_COMPLETE",a.kind,flush=True)
