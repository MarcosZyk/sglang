"""OMPT team tracing for an observed dispatch problem; never enabled for paper clocks."""
from pathlib import Path
import argparse,ctypes,hashlib,json,subprocess
PACKAGE=Path(__file__).resolve().parent.parent
BUILD=PACKAGE/"build/native/openmp_trace"
SOURCE=r"""
#include <omp-tools.h>
#include <atomic>
#include <chrono>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
struct Record { long long start,end,requested,actual,flags,tids[128],cpus[128]; };
static Record records[4096];
static std::atomic<int> count{0};
static std::atomic<bool> enabled{false};
static std::atomic<int> thread_count{0};static long long thread_ids[512];
static void thread_begin(ompt_thread_t,ompt_data_t*){int i=thread_count.fetch_add(1);if(i<512)thread_ids[i]=syscall(SYS_gettid);}
static long long ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
 std::chrono::steady_clock::now().time_since_epoch()).count();}
static void begin(ompt_data_t*,const ompt_frame_t*,ompt_data_t* p,unsigned requested,int flags,const void*){
 p->value=0;
 if(!enabled.load())return;
 int i=count.fetch_add(1); if(i>=4096)return;
 records[i]={};records[i].start=ns();records[i].requested=requested;records[i].flags=flags;p->value=i+1;
}
static void end(ompt_data_t* p,ompt_data_t*,int,const void*){
 if(p->value)records[p->value-1].end=ns();
}
static void task(ompt_scope_endpoint_t endpoint,ompt_data_t* p,ompt_data_t*,unsigned actual,unsigned tid,int){
 if(endpoint!=ompt_scope_begin||!p||!p->value||tid>=128)return;
 auto& r=records[p->value-1];if(tid==0)r.actual=actual;r.tids[tid]=syscall(SYS_gettid);r.cpus[tid]=sched_getcpu();
}
static int init(ompt_function_lookup_t lookup,int,ompt_data_t*){
 auto set=(ompt_set_callback_t)lookup("ompt_set_callback");
 set(ompt_callback_thread_begin,(ompt_callback_t)thread_begin);
 return set(ompt_callback_parallel_begin,(ompt_callback_t)begin)>=ompt_set_sometimes
 && set(ompt_callback_parallel_end,(ompt_callback_t)end)>=ompt_set_sometimes
 && set(ompt_callback_implicit_task,(ompt_callback_t)task)>=ompt_set_sometimes;
}
extern "C" ompt_start_tool_result_t* ompt_start_tool(unsigned,const char*){
 static ompt_start_tool_result_t result={init,nullptr,{0}};return &result;
}
extern "C" void amx_trace_start(){count=0;enabled=true;}
extern "C" int amx_trace_stop(){enabled=false;return count.load();}
extern "C" Record* amx_trace_records(){return records;}
extern "C" int amx_trace_thread_count(){return thread_count.load();}
extern "C" long long* amx_trace_thread_ids(){return thread_ids;}
"""
def build():
 assert Path("/.dockerenv").exists()
 BUILD.mkdir(parents=True,exist_ok=True)
 path=BUILD/"trace.cpp";path.write_text(SOURCE)
 subprocess.run(["g++","-O2","-shared","-fPIC","-std=c++17",
  "-I/opt/.venv/opt/compiler/include",str(path),"-o",str(BUILD/"trace.so")],check=True)
 (BUILD/"manifest.json").write_text(json.dumps({"source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
 "binary_sha256":hashlib.sha256((BUILD/"trace.so").read_bytes()).hexdigest(),
 "scope":"Diagnostic OMPT callbacks only; excluded from paper"},indent=2)+"\n")
class Trace:
 def __init__(self):
  class Record(ctypes.Structure):
   _fields_=[(k,ctypes.c_longlong) for k in ("start","end","requested","actual","flags")]+[
    (k,ctypes.c_longlong*128) for k in ("tids","cpus")]
  self.lib=ctypes.CDLL(str(BUILD/"trace.so"));self.lib.amx_trace_records.restype=ctypes.POINTER(Record)
 def threads(self):
  self.lib.amx_trace_thread_ids.restype=ctypes.POINTER(ctypes.c_longlong)
  return list(self.lib.amx_trace_thread_ids()[:self.lib.amx_trace_thread_count()])
 def start(self):self.lib.amx_trace_start()
 def stop(self):
  n=self.lib.amx_trace_stop();assert n<4096
  data=self.lib.amx_trace_records()
  return [{"region_us":(r.end-r.start)/1000,"requested":r.requested,"actual":r.actual,
   "flags":r.flags,"tids":list(r.tids)[:r.actual],"cpus":list(r.cpus)[:r.actual]} for r in data[:n]]
if __name__=="__main__":
 argparse.ArgumentParser().parse_args();build()
