"""Small read-only per-CPU perf_event groups, optional in privileged helper."""
import ctypes,os,platform,struct
EVENTS=(("cycles",0),("instructions",1),("cache_references",2),("cache_misses",3))
class PerfGroup:
 def __init__(self,cpu):
  assert platform.machine()=="x86_64"
  self.fds=[];libc=ctypes.CDLL(None,use_errno=True)
  try:
   for name,event in EVENTS:
    attr=bytearray(128)
    struct.pack_into("<IIQQQQQ",attr,0,0,128,event,0,0,11,(1 if not self.fds else 0)|(1<<5)|(1<<6))
    buf=(ctypes.c_char*len(attr)).from_buffer(attr)
    fd=libc.syscall(298,ctypes.byref(buf),-1,cpu,self.fds[0] if self.fds else -1,8)
    if fd<0:
     err=ctypes.get_errno();raise OSError(err,os.strerror(err),f"cpu{cpu}:{name}")
    self.fds.append(fd)
   import fcntl
   fcntl.ioctl(self.fds[0],0x2403,1);fcntl.ioctl(self.fds[0],0x2400,1)
  except BaseException:
   self.close();raise
 def read(self):
  values=struct.unpack("<"+"Q"*(3+len(EVENTS)),os.read(self.fds[0],8*(3+len(EVENTS))))
  assert values[0]==len(EVENTS)
  return {"time_enabled_ns":values[1],"time_running_ns":values[2],**{n:v for (n,e),v in zip(EVENTS,values[3:])}}
 def close(self):
  for fd in self.fds:os.close(fd)
  self.fds=[]
