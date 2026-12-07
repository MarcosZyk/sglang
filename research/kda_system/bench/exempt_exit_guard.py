"""Verify exit races only for previously observed exempt thread identities."""
import time

class ExemptExitGuard:
 def __init__(self, read_info, read_group, exempt, provenance, emit, sleep=time.sleep):
  self.read_info=read_info;self.read_group=read_group;self.exempt=exempt
  self.provenance=provenance;self.emit=emit;self.sleep=sleep;self.logged=set()
 @staticmethod
 def nonrunnable(r):return r["state"] in ("Z","X","x")
 @staticmethod
 def key(r):return f"{r['tid']}:{r['start']}"
 def observe(self,r,path):
  key=self.key(r)
  if key in self.provenance:return False
  self.provenance[key]={"tid":r["tid"],"start":r["start"],"comm":r["comm"],"observed_group":path,"observed_unix":time.time()}
  return True
 def verify(self,r,path):
  key=self.key(r)
  if path or key not in self.provenance:return None
  # cgroup_exit can expose "/" while an experiment thread is being reaped.
  # A live thread staying outside its cgroup still rejects the audit.
  reason=None
  for attempt in range(11):
   try:
    now=self.read_info(r["tid"])
    if now["start"]!=r["start"]:return None  # Never exempt a reused TID.
    current=self.read_group(r["tid"])
    if self.exempt(current):reason="membership_revalidated";break
    if self.nonrunnable(now):reason="nonrunnable_exit";break
    # Linux PF_EXITING: do_exit has begun and this task cannot return to
    # userspace. Only an already observed exempt identity may use this proof.
    if now.get("flags",0)&0x00000004:reason="pf_exiting_kernel_cleanup";break
   except (FileNotFoundError,ProcessLookupError):reason="exited";break
   if attempt<10:self.sleep(.01)
  if reason is None:return None
  record={**self.provenance[key],"observed_root_state":r["state"],"observed_root_flags":r.get("flags",0),
   "verified_reason":reason,"verified_state":now["state"] if reason!="exited" else None,
   "verified_flags":now.get("flags",0) if reason!="exited" else None,"verified_unix":time.time()}
  if key not in self.logged:self.emit("verified_exempt_exit",**record);self.logged.add(key)
  return record
