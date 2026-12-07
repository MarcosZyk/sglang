"""Expose inverse scratch leading dimension; preserve every GPU stage."""
from pathlib import Path
import difflib,hashlib,json,re
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_parameter_tuning_20261112";O=R/"reports/kda_system/gpu_parameter_tuning_20261112"
original=S/"kda_gpu_tuned.cpp";source=original.read_text()
text=source.replace("kda_gpu_tuned","kda_gpu_tuned_pad")
def replace(old,new,count=1):
    global text
    assert text.count(old)==count,(old,text.count(old),count)
    text=text.replace(old,new)
replace("int C,bool profiling,int BV,int OBV,int dot_n){",
        "int C,bool profiling,int BV,int OBV,int dot_n,int inverse_padding){")
replace("const float* inverse,const BF* inverse_bf,Dense&mm",
        "const float* inverse,const BF* inverse_bf,int inverse_ld,Dense&mm")
replace("C,D,C,inverse,C,","C,D,C,inverse,inverse_ld,",2)
start=text.index("// GPU chunk/head inter coefficients")
end=text.index("});mark(4);",start)
region=text[start:end]
assert "std::vector<float> L(C*C),M(C*C);" in region
region=region.replace("std::vector<float> L(C*C),M(C*C);",
                      "const int ld=C+inverse_padding;\n  std::vector<float> L(C*ld),M(C*ld);")
region=re.sub(r"\b([LM])\[([^\]]+)\]",lambda m:m[1]+"["+m[2].replace("*C","*ld")+"]",region)
for old,new in [
 ("L.data()+i0*C+a0,C","L.data()+i0*ld+a0,ld"),
 ("M.data()+a0*C+j0,C","M.data()+a0*ld+j0,ld"),
 ("M.data()+i0*C+i0,C","M.data()+i0*ld+i0,ld"),
 ("recompute(job,M.data(),nullptr,mm,scratch)","recompute(job,M.data(),nullptr,ld,mm,scratch)"),
 ("else for(int i=0;i<C*C;++i)w.inv[job*C*C+i]=BF(M[i]);",
  "else for(int i=0;i<C;++i)for(int j=0;j<C;++j)w.inv[job*C*C+i*C+j]=BF(M[i*ld+j]);")]:
    assert old in region,old
    region=region.replace(old,new)
text=text[:start]+region+text[end:]
replace("recompute(job,nullptr,w.inv.data()+job*C*C,mm,scratch)",
        "recompute(job,nullptr,w.inv.data()+job*C*C,C,mm,scratch)")
replace("int64_t state_tile,int64_t output_tile,int64_t dot_n){",
        "int64_t state_tile,int64_t output_tile,int64_t dot_n,int64_t inverse_padding){",2)
replace('auto s=check(q,k,v,g,beta,states,idx,cu,chunk);',
        'TORCH_CHECK(inverse_padding==0||inverse_padding==16,"inverse padding0/16");\n auto s=check(q,k,v,g,beta,states,idx,cu,chunk);')
replace("chunk,profiling,state_tile,output_tile,dot_n);",
        "chunk,profiling,state_tile,output_tile,dot_n,inverse_padding);")
replace("chunk,reuse,false,force_prefill,state_tile,output_tile,dot_n);",
        "chunk,reuse,false,force_prefill,state_tile,output_tile,dot_n,inverse_padding);")
replace("int dot_n=64) ->","int dot_n=64, int inverse_padding=0) ->",2)
target=S/"kda_gpu_tuned_pad.cpp";assert not target.exists();target.write_text(text)
patch=O/"INVERSE_PADDING_ONLY_DIFF.patch"
patch.write_text("".join(difflib.unified_diff(source.splitlines(keepends=True),text.splitlines(keepends=True),
                 fromfile=str(original.relative_to(R)),tofile=str(target.relative_to(R)))))
record={"complete":True,"source":str(original.relative_to(R)),"source_sha256":hashlib.sha256(original.read_bytes()).hexdigest(),
        "derivative":str(target.relative_to(R)),"derivative_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
        "padding":[0,16],"leading_dimension":"C+inverse_padding",
        "unchanged":"Same inverse recurrence/block merges, independent table producers, global snapshots and readout; ordinary dot sees new lda only",
        "flow_redesign":False}
(O/"PADDING_DERIVATION.json").write_text(json.dumps(record,indent=2)+"\n");print(json.dumps(record,indent=2))
