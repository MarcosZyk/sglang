"""Same-UID FIFO guard retaining the shared experiment flock through closeout."""
from pathlib import Path
import argparse,contextlib,datetime,fcntl,hashlib,json,os,select,signal,stat,subprocess,sys,time,uuid
R=Path('/workspace');LOCK=R/'reports/servegen_evaluation/.pipeline.lock'
SELF=Path(__file__).resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def attempt_path(value):
 p=Path(value);p=p if p.is_absolute() else R/p;p=p.resolve()
 if not p.is_relative_to(R):raise ValueError('Attempt outside workspace')
 return p
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');os.chmod(t,0o600);t.replace(p)
def identity(pid):
 p=Path('/proc')/str(pid);status={}
 for line in (p/'status').read_text().splitlines():
  if ':' in line:k,v=line.split(':',1);status[k]=v.strip()
 if status['State'].startswith(('Z','X')):raise ProcessLookupError('Guard is not live')
 uids=[int(x) for x in status['Uid'].split()]
 if any(x!=os.getuid() for x in uids):raise PermissionError('Guard UID differs')
 raw=(p/'stat').read_text();start=int(raw[raw.rfind(')')+2:].split()[19])
 cmd=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
 return dict(pid=pid,uid=os.getuid(),start_ticks=start,cmdline=cmd)
def validate_external_guard(attempt,expected_helper_sha256=None):
 d=attempt_path(attempt);g=d/'lock_guard';ready=g/'ready.json'
 if ready.lstat().st_uid!=os.getuid() or stat.S_ISLNK(ready.lstat().st_mode):raise PermissionError('Ready receipt ownership/type rejected')
 r=json.loads(ready.read_text())
 assert r['complete'] and r['locked'] and r['attempt']==str(d) and r['uid']==os.getuid()
 assert r['helper_path']==str(SELF) and r['helper_sha256']==sha(SELF)
 if expected_helper_sha256 is not None:assert r['helper_sha256']==expected_helper_sha256
 actual=identity(r['pid']);assert actual['start_ticks']==r['start_ticks'] and actual['cmdline']==r['cmdline']
 cmd=actual['cmdline'];assert str(SELF) in cmd and '_serve' in cmd
 assert cmd[cmd.index('--attempt')+1]==str(d) and cmd[cmd.index('--nonce')+1]==r['nonce']
 lock_stat=LOCK.stat();assert lock_stat.st_dev==r['lock_dev'] and lock_stat.st_ino==r['lock_inode']
 fd_path=Path('/proc')/str(r['pid'])/'fd'/str(r['lock_fd'])
 assert fd_path.resolve()==LOCK.resolve()
 assert fd_path.stat().st_dev==lock_stat.st_dev and fd_path.stat().st_ino==lock_stat.st_ino
 fd=os.open(LOCK,os.O_RDWR|os.O_CLOEXEC)
 try:
  try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:pass
  else:
   fcntl.flock(fd,fcntl.LOCK_UN)
   raise RuntimeError('Shared pipeline lock is unexpectedly available')
 finally:os.close(fd)
 fifo=g/'command.fifo';mode=fifo.lstat()
 assert stat.S_ISFIFO(mode.st_mode) and mode.st_uid==os.getuid()
 return r
@contextlib.contextmanager
def externally_guarded(attempt,expected_helper_sha256):
 r=validate_external_guard(attempt,expected_helper_sha256)
 try:yield r
 finally:validate_external_guard(attempt,expected_helper_sha256)
def serve(attempt,nonce):
 d=attempt_path(attempt);g=d/'lock_guard';fd=None;fifo_fd=None;normal=False;error=None
 def interrupted(sig,frame):raise KeyboardInterrupt('Guard interrupted:'+str(sig))
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 try:
  LOCK.parent.mkdir(exist_ok=True,parents=True)
  fd=os.open(LOCK,os.O_CREAT|os.O_RDWR|os.O_CLOEXEC,0o600)
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  fifo=g/'command.fifo';os.mkfifo(fifo,0o600)
  fifo_fd=os.open(fifo,os.O_RDWR|os.O_NONBLOCK|os.O_CLOEXEC)
  ident=identity(os.getpid());s=os.fstat(fd)
  ready=dict(complete=True,locked=True,attempt=str(d),uid=os.getuid(),pid=os.getpid(),
             start_ticks=ident['start_ticks'],cmdline=ident['cmdline'],helper_path=str(SELF),helper_sha256=sha(SELF),
             nonce=nonce,lock_fd=fd,lock_dev=s.st_dev,lock_inode=s.st_ino,
             acquired_utc=utc(),acquired_monotonic_ns=time.perf_counter_ns(),
             scope='Shared flock remains owned by this live same-UID process until explicit FIFO release after IPC cleanup and service restoration.')
  write(g/'ready.json',ready)
  data=b''
  while True:
   readable,_,_=select.select([fifo_fd],[],[],1)
   if not readable:continue
   data+=os.read(fifo_fd,4096)
   while b'\n' in data:
    raw,data=data.split(b'\n',1);message=json.loads(raw)
    if message.get('nonce')!=nonce or message.get('command')!='release':raise PermissionError('Unexpected guard command')
    normal=True;return
 except BaseException as exc:
  error=type(exc).__name__+': '+str(exc)
  raise
 finally:
  if fifo_fd is not None:os.close(fifo_fd)
  if fd is not None:
   try:fcntl.flock(fd,fcntl.LOCK_UN)
   finally:os.close(fd)
  write(g/'released.json',dict(complete=normal,pid=os.getpid(),uid=os.getuid(),helper_sha256=sha(SELF),released_utc=utc(),released_monotonic_ns=time.perf_counter_ns(),explicit_FIFO_release=normal,error=error))
def start(attempt):
 d=attempt_path(attempt);d.mkdir(exist_ok=True,parents=True);g=d/'lock_guard'
 g.mkdir(mode=0o700,exist_ok=False);nonce=uuid.uuid4().hex+uuid.uuid4().hex
 cmd=[sys.executable,str(SELF),'_serve','--attempt',str(d),'--nonce',nonce]
 with (g/'guard.log').open('w') as log:
  child=subprocess.Popen(cmd,cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 deadline=time.monotonic()+15
 try:
  while not (g/'ready.json').exists():
   if child.poll() is not None:raise RuntimeError('Guard exited before readiness:'+str(child.returncode))
   if time.monotonic()>=deadline:raise TimeoutError('Guard readiness timeout')
   time.sleep(.05)
  r=validate_external_guard(d);assert r['pid']==child.pid
  print(json.dumps(dict(complete=True,pid=r['pid'],locked=True,ready=str(g/'ready.json'))),flush=True)
 except BaseException as exc:
  if child.poll() is None:
   child.terminate()
   try:child.wait(timeout=5)
   except subprocess.TimeoutExpired:child.kill();child.wait()
  write(g/'start_failure.json',dict(complete=False,error=type(exc).__name__+': '+str(exc),own_child_pid=child.pid,exitcode=child.returncode,utc=utc()))
  raise
def release(attempt):
 d=attempt_path(attempt);g=d/'lock_guard';r=validate_external_guard(d)
 fd=os.open(g/'command.fifo',os.O_WRONLY|os.O_NONBLOCK|os.O_CLOEXEC)
 try:os.write(fd,(json.dumps(dict(command='release',nonce=r['nonce']))+'\n').encode())
 finally:os.close(fd)
 deadline=time.monotonic()+15
 while not (g/'released.json').exists():
  if time.monotonic()>=deadline:raise TimeoutError('Guard release acknowledgement missing')
  time.sleep(.05)
 ended=json.loads((g/'released.json').read_text())
 assert ended['complete'] and ended['pid']==r['pid'] and ended['explicit_FIFO_release']
 print(json.dumps(dict(complete=True,released=True,pid=r['pid'])),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['start','validate','release','_serve']);ap.add_argument('--attempt',required=True);ap.add_argument('--nonce');ap.add_argument('--phase')
 a=ap.parse_args()
 if a.action=='start':start(a.attempt)
 elif a.action=='release':release(a.attempt)
 elif a.action=='_serve':serve(a.attempt,a.nonce)
 else:
  r=validate_external_guard(a.attempt)
  if a.phase:
   with (attempt_path(a.attempt)/'lock_guard/checks.jsonl').open('a') as f:f.write(json.dumps(dict(phase=a.phase,guard_pid=r['pid'],helper_sha256=r['helper_sha256'],locked_verified=True,monotonic_ns=time.perf_counter_ns(),utc=utc()))+'\n')
  print(json.dumps(dict(complete=True,pid=r['pid'],locked=True,phase=a.phase)),flush=True)
if __name__=='__main__':main()
