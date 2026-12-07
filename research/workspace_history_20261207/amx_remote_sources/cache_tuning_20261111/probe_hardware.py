"""Read-only PMU permission/metadata probe; do not alter host settings."""
from pathlib import Path
import ctypes,datetime,json,os
assert Path("/.dockerenv").exists()
libc=ctypes.CDLL(None,use_errno=True)
class Attr(ctypes.Structure):
 _fields_=[("type",ctypes.c_uint32),("size",ctypes.c_uint32),("config",ctypes.c_uint64),("sample_period",ctypes.c_uint64),("sample_type",ctypes.c_uint64),("read_format",ctypes.c_uint64),("flags",ctypes.c_uint64),("rest",ctypes.c_uint64*10)]
events={"cycles":(0,0),"instructions":(0,1),"L1D_read_access":(3,0),"L1D_read_miss":(3,1<<16),"LLC_read_miss":(3,2|(1<<16))}
results={}
for name,(typ,config) in events.items():
 attr=Attr();attr.type=typ;attr.size=128;attr.config=config;attr.flags=1|(1<<5)|(1<<6)
 fd=libc.syscall(298,ctypes.byref(attr),0,-1,-1,8)
 errno=ctypes.get_errno()
 results[name]=dict(opened=fd>=0,errno=errno if fd<0 else 0,error=os.strerror(errno) if fd<0 else None)
 if fd>=0:os.close(fd)
cache={}
for p in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
 cache[p.name]={n:(p/n).read_text().strip() for n in ["level","type","size","shared_cpu_list","coherency_line_size","ways_of_associativity","number_of_sets"]}
report=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pmu_events=results,perf_event_paranoid=Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip(),cache=cache,cpuinfo=Path("/proc/cpuinfo").read_text().split("\n\n")[0],status=Path("/proc/self/status").read_text(),settings_changed=False)
o=Path("/workspace/reports/kda_system/cache_tuning_20261111");o.mkdir(parents=True,exist_ok=True);(o/"HARDWARE_AND_PMU.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report),flush=True)
