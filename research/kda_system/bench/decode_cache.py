"""Benchmark-only coherent data-cache eviction; production kernels are unchanged."""
from pathlib import Path
import ctypes,hashlib,json,subprocess,time
PACKAGE=Path(__file__).resolve().parent.parent
FOLDER=PACKAGE/"build/native/decode_workload_controls"
SOURCE=r"""#include <immintrin.h>
#include <cstdint>
extern "C" int64_t flush_ranges(const uintptr_t* starts,const int64_t* lengths,int64_t count){
 _mm_mfence();
 int64_t total=0;
 for(int64_t n=0;n<count;++n){
  if(lengths[n]<=0)continue;
  uintptr_t begin=starts[n]&~uintptr_t(63);
  uintptr_t end=(starts[n]+lengths[n]+63)&~uintptr_t(63);
  for(uintptr_t p=begin;p<end;p+=64)_mm_clflushopt(reinterpret_cast<void*>(p));
  total+=end-begin;
 }
 _mm_sfence();
 return total;
}
extern "C" void flush_state(void* pointer,int64_t bytes){
 uintptr_t p=reinterpret_cast<uintptr_t>(pointer);flush_ranges(&p,&bytes,1);
}
"""
def build():
    assert Path("/.dockerenv").exists(),"Build in Docker"
    FOLDER.mkdir(parents=True,exist_ok=True)
    path=FOLDER/"controls.cpp";binary=FOLDER/"controls.so";path.write_text(SOURCE)
    subprocess.run(["c++","-shared","-fPIC","-O3","-march=native",str(path),"-o",str(binary)],check=True)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (FOLDER/"manifest.json").write_text(json.dumps({"source_sha256":sha(path),"binary_sha256":sha(binary),
        "scope":"Aligned CLFLUSHOPT data ranges, MFENCE before/SFENCE after; benchmark preparation outside kernel clock"},indent=2)+"\n")

def span(tensor):
    assert tensor.device.type=="cpu" and all(s>=0 for s in tensor.stride())
    if not tensor.numel():return None
    size=(1+sum((n-1)*s for n,s in zip(tensor.shape,tensor.stride())))*tensor.element_size()
    begin=tensor.data_ptr()&~63
    end=(tensor.data_ptr()+size+63)&~63
    return begin,end

def merged_ranges(tensors):
    ranges=sorted(r for t in tensors if (r:=span(t)) is not None)
    merged=[]
    for start,end in ranges:
        if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],end))
        else:merged.append((start,end))
    return merged

class ColdDecodeCache:
    policy="cold_all"
    def __init__(self):
        assert Path("/.dockerenv").exists(),"Cache preparation in Docker"
        self.lib=ctypes.CDLL(str(FOLDER/"controls.so"))
        self.lib.flush_ranges.argtypes=[ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_int64),ctypes.c_int64]
        self.lib.flush_ranges.restype=ctypes.c_int64
        self.manifest=json.loads((FOLDER/"manifest.json").read_text())
        self.calls=0;self.last=None
    def __call__(self,x,g,b,ng,packed,cs,state,idx,qkv,core,out):
        # Read slot metadata first, then flush it along with all tensor ranges.
        slots=idx.tolist()
        assert len(slots)==x.size(0) and len(set(slots))==len(slots) and min(slots)>=0
        tensors=[x,g,b,ng,*packed,idx,qkv,core,out]
        for slot in slots:tensors.extend((cs[slot],state[slot]))
        ranges=merged_ranges(tensors)
        starts=(ctypes.c_size_t*len(ranges))(*(r[0] for r in ranges))
        lengths=(ctypes.c_int64*len(ranges))(*(r[1]-r[0] for r in ranges))
        expected=sum(lengths)
        start=time.perf_counter_ns()
        flushed=self.lib.flush_ranges(starts,lengths,len(ranges))
        elapsed=time.perf_counter_ns()-start
        assert flushed==expected and flushed>0
        self.calls+=1
        # No tensor data read after the final fence and before OP.forward.
        self.last={"policy":self.policy,"calls":self.calls,"ranges":len(ranges),
            "flushed_bytes":flushed,"active_slots":len(slots),"preparation_ns":elapsed,
            "outside_cpp_clock":True,"no_team_prime":True}

if __name__=="__main__":build()
