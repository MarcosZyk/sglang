"""Parameter-only derivative of the frozen GPU-dataflow CPU port."""
from pathlib import Path
import difflib, hashlib, json
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=ROOT/"research/kda_system/gpu_parameter_tuning_20261112"
REPORT=ROOT/"reports/kda_system/gpu_parameter_tuning_20261112"
REPORT.mkdir(parents=True,exist_ok=True)
original=ROOT/"research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp"
source=original.read_text()
original_sha=hashlib.sha256(original.read_bytes()).hexdigest()
receipt=json.loads((ROOT/"reports/kda_system/gpu_naive_port_v5_20261111/build.json").read_text())
assert receipt["hashes"][str(original.relative_to(ROOT))]==original_sha
text=source.replace("kda_gpu_port_v5","kda_gpu_tuned")
def replace(old,new,count=1):
    global text
    assert text.count(old)==count,(old,text.count(old),count)
    text=text.replace(old,new)
replace("constexpr int D=128, BV=32, OBV=64, SUB=16;","constexpr int D=128, SUB=16;")
replace("struct Dense {\n std::vector<BF> a,b,packed;",
        "struct Dense {\n int block_n; explicit Dense(int n=64):block_n(n){}\n std::vector<BF> a,b,packed;")
replace("for(int j0=0;j0<N;j0+=64)","for(int j0=0;j0<N;j0+=block_n)",3)
replace("std::min(64,N-j0)","std::min(block_n,N-j0)",3)
replace('C==16||C==32||C==64,"explicit chunk16/32/64; naive default is64"',
        'C==16||C==32||C==64||C==128,"explicit chunk16/32/64/128; default is64"')
replace("at::Tensor&out,int C,bool profiling){","at::Tensor&out,int C,bool profiling,int BV,int OBV,int dot_n){")
# Only the four prefill lambdas use tuned generic matrix block sizes.
replace("FloatEnv f;Release release;Dense mm;","FloatEnv f;Release release;Dense mm(dot_n);",4)
replace("const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,at::Tensor&out){",
        "const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,at::Tensor&out,int BV){")
replace("const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool profiling,bool force_prefill){",
        "const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool profiling,bool force_prefill,int64_t state_tile,int64_t output_tile,int64_t dot_n){\n TORCH_CHECK((state_tile==16||state_tile==32||state_tile==64||state_tile==128)&&(output_tile==32||output_tile==64||output_tile==128)&&(dot_n==16||dot_n==32||dot_n==64),\"valid parameter-only tile sizes\");")
replace("decode(s,q,k,v,g,beta,states,idx,cu,output);",
        "decode(s,q,k,v,g,beta,states,idx,cu,output,state_tile);")
replace("prefill(s,w,q,k,v,g,beta,states,idx,output,chunk,profiling);",
        "prefill(s,w,q,k,v,g,beta,states,idx,output,chunk,profiling,state_tile,output_tile,dot_n);")
replace("const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool force_prefill){",
        "const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool force_prefill,int64_t state_tile,int64_t output_tile,int64_t dot_n){")
replace("run(q,k,v,g,beta,states,idx,cu,chunk,reuse,false,force_prefill);",
        "run(q,k,v,g,beta,states,idx,cu,chunk,reuse,false,force_prefill,state_tile,output_tile,dot_n);")
replace("bool force_prefill=False) ->","bool force_prefill=False, int state_tile=32, int output_tile=64, int dot_n=64) ->",2)
text=text.replace("// Default C=64 and BV=32 follow SGLang FLA/Triton. Standard CPUBlas pack/GEMM only.",
"""// Defaults retain SGLang's C64/BV32/OBV64. Parameters expose C, BV, OBV,
// and generic CPUBlas N-block only. Inverse/tables/snapshots/barriers remain.
// No head-owner streaming, direct producer packing, or residual solve.""")
target=HERE/"kda_gpu_tuned.cpp"
assert not target.exists(),"Do not overwrite a previously frozen derivative"
target.write_text(text)
(REPORT/"PARAMETER_ONLY_DIFF.patch").write_text("".join(difflib.unified_diff(
    source.splitlines(keepends=True),text.splitlines(keepends=True),
    fromfile=str(original.relative_to(ROOT)),tofile=str(target.relative_to(ROOT)))))
record={"complete":True,"base_source":str(original.relative_to(ROOT)),"base_sha256":original_sha,
        "new_source_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
        "unchanged": ["separate Q/K normalization","global prefix/F/inverse/U/Z/end-key/delta tables",
                      "16-token inverse sub-blocks","GPU small-grid NT*H<=256 policy",
                      "state snapshots","separate state and output grids","standard pack/BRGEMM",
                      "BF16/FP32 boundaries","output zero-initialization","workspace reuse"],
        "parameters":{"chunk":[16,32,64,128],"state_tile":[16,32,64,128],
                      "output_tile":[32,64,128],"dot_n":[16,32,64]},
        "flow_redesign":False}
(REPORT/"SOURCE_DERIVATION.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record,indent=2))
