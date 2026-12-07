"""Lift only the chunk-size guard of the frozen parameter-only GPU-flow port."""
from pathlib import Path
import ast,difflib,hashlib,json,datetime
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/capacity_chunk_tuning_20261112";O=R/"reports/kda_system/capacity_chunk_tuning_20261112"
S.mkdir(parents=True,exist_ok=True);O.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
base=R/"research/kda_system/gpu_parameter_tuning_20261112/kda_gpu_tuned_pad.cpp"
assert sha(base)=="bb59336431d34cde1413f407fa7702d561e191c7d4945d39e2b84388b881f7e2"
old=base.read_text()
guard='TORCH_CHECK(C==16||C==32||C==64||C==128,"explicit chunk16/32/64/128; default is64");'
assert old.count(guard)==1
new=old.replace("kda_gpu_tuned_pad","kda_gpu_capacity")
new=new.replace(guard,'TORCH_CHECK(C>=16&&C<=8192&&C%16==0,"chunk is a positive multiple of16 up to8192");')
p=S/"kda_gpu_capacity.cpp";assert not p.exists();p.write_text(new)
patch=O/"CHUNK_GUARD_ONLY_DIFF.patch";patch.write_text("".join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile=str(base.relative_to(R)),tofile=str(p.relative_to(R)))))
# Observer only: process CPU time per stage; numerical .core remains from the guard-only source.
obs=new.replace("kda_gpu_capacity","kda_gpu_capacity_profile").replace("#include <chrono>","#include <chrono>\n#include <ctime>")
needle="inline double stamp(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}"
assert obs.count(needle)==1
obs=obs.replace(needle,needle+"\ninline double cpu_stamp(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return double(t.tv_sec)+1e-9*t.tv_nsec;}")
needle="std::vector<double> times(profiling?8:0);double begin=profiling?stamp():0;"
assert obs.count(needle)==1
obs=obs.replace(needle,"std::vector<double> times(profiling?16:0);double begin=profiling?stamp():0;double cpu_begin=profiling?cpu_stamp():0;")
needle="auto mark=[&](int phase){if(profiling){times[phase]=stamp()-begin;begin=stamp();}};"
assert obs.count(needle)==1
obs=obs.replace(needle,"auto mark=[&](int phase){if(profiling){double wall_now=stamp(),cpu_now=cpu_stamp();times[phase]=wall_now-begin;times[8+phase]=cpu_now-cpu_begin;begin=stamp();cpu_begin=cpu_stamp();}};")
op=S/"kda_gpu_capacity_profile.cpp";assert not op.exists();op.write_text(obs)
opatch=O/"PROFILE_ONLY_DIFF.patch";opatch.write_text("".join(difflib.unified_diff(new.splitlines(keepends=True),obs.splitlines(keepends=True),fromfile=str(p.relative_to(R)),tofile=str(op.relative_to(R)))))
rec={"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"base_source":str(base.relative_to(R)),"base_sha256":sha(base),
     "primary_source":str(p.relative_to(R)),"primary_sha256":sha(p),"profile_source":str(op.relative_to(R)),"profile_sha256":sha(op),
     "primary_changes":"Registration namespace and permitted16-token chunk multiples only; no algorithm, scheduling, packing, dtype, or small-grid-rule change.",
     "observer_changes":"Additional process CPU time for each of eight existing stage boundaries. Observer clocks are outside numerical-core comparisons.",
     "patches":{str(f.relative_to(R)):sha(f) for f in [patch,opatch]}}
(O/"SOURCE_DERIVATION.json").write_text(json.dumps(rec,indent=2)+"\n")
print(json.dumps(rec,indent=2),flush=True)
