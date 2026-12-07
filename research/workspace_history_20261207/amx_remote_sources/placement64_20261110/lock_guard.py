"""Hold shared pipeline lock across host pause, worker and restoration.
No polling: block on an owned FIFO. CPU30, no Torch or kernel calls.
"""
from pathlib import Path
import argparse,datetime,fcntl,json,os
ROOT=Path("/workspace")
def main():
 p=argparse.ArgumentParser();p.add_argument("--ready",type=Path,required=True)
 p.add_argument("--pipe",type=Path,required=True);p.add_argument("--done",type=Path,required=True);a=p.parse_args()
 assert os.sched_getaffinity(0)=={30}
 assert not a.ready.exists() and not a.done.exists()
 with (ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  a.ready.write_text(json.dumps(dict(locked=True,pid=os.getpid(),cpu=30,
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+"\n")
  with a.pipe.open("r") as release:assert release.read().strip()=="release"
  a.done.write_text(json.dumps(dict(restoration_before_unlock=True,
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+"\n")
if __name__=="__main__":main()
