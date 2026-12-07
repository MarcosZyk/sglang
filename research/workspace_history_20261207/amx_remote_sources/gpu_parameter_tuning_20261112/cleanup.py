from common import *
import signal
a=argparse.ArgumentParser();a.add_argument("stage");args=a.parse_args();P=O/args.stage
p=P/"active_worker.json";receipt={"complete":True,"stopped_owned_worker":False,"utc":utc()}
if p.exists():
    active=json.loads(p.read_text());pid=active["pid"]
    if not active["complete"] and Path(f"/proc/{pid}").exists():
        tick=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
        command=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        assert tick==active["start_tick"] and active["worker_rel"].encode() in command
        assert active["plan_sha256"]==sha(P/"plan.json") and Path(f"/proc/{pid}").stat().st_uid==os.getuid()
        os.kill(pid,signal.SIGTERM);receipt["stopped_owned_worker"]=True
        for _ in range(40):
            if not Path(f"/proc/{pid}").exists():break
            time.sleep(.05)
        if Path(f"/proc/{pid}").exists():
            assert Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]==tick
            os.kill(pid,signal.SIGKILL)
write(P/"WORKER_CLEANUP.json",receipt)
