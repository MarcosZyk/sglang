"""Regression for the observed cgroup-exit race; Docker only."""
from pathlib import Path
assert Path("/.dockerenv").exists()
import unittest
from exempt_exit_guard import ExemptExitGuard

class ExitRaceTest(unittest.TestCase):
 def make(self,states,groups):
  events=[];calls=[];provenance={}
  def info(tid):
   calls.append(tid);state=states.pop(0) if len(states)>1 else states[0]
   if state=="gone":raise ProcessLookupError(tid)
   return {"tid":tid,"start":100 if state!="reused" else 101,"state":state}
  def group(tid):return groups.pop(0) if len(groups)>1 else groups[0]
  guard=ExemptExitGuard(info,group,lambda p:p=="experiment",provenance,lambda *a,**kw:events.append((a,kw)),sleep=lambda _:None)
  r={"tid":42,"start":100,"comm":"worker","state":"R"}
  return guard,r,events,calls
 def test_observed_experiment_thread_exits_after_root_read(self):
  g,r,e,c=self.make(["R","gone"],[""])
  g.observe(r,"experiment");v=g.verify(r,"")
  self.assertEqual(v["verified_reason"],"exited");self.assertEqual(len(e),1)
 def test_observed_zombie_is_nonrunnable(self):
  g,r,e,c=self.make(["Z"],[""]);g.observe(r,"experiment")
  self.assertEqual(g.verify(r,"")["verified_reason"],"nonrunnable_exit")
 def test_unknown_external_thread_is_never_exempted(self):
  g,r,e,c=self.make(["Z"],[""])
  self.assertIsNone(g.verify(r,""));self.assertEqual(c,[])
 def test_live_experiment_thread_escaping_to_root_rejects(self):
  g,r,e,c=self.make(["R"],[""]);g.observe(r,"experiment")
  self.assertIsNone(g.verify(r,""));self.assertEqual(len(c),11);self.assertEqual(e,[])
 def test_tid_reuse_is_never_exempted(self):
  g,r,e,c=self.make(["reused"],[""]);g.observe(r,"experiment")
  self.assertIsNone(g.verify(r,""));self.assertEqual(e,[])
 def test_only_terminal_states_are_nonrunnable(self):
  for state in ("Z","X","x"):self.assertTrue(ExemptExitGuard.nonrunnable({"state":state}))
  for state in ("R","S","D","T","I"):self.assertFalse(ExemptExitGuard.nonrunnable({"state":state}))
 def test_known_exempt_pf_exiting_is_kernel_cleanup(self):
  g,r,e,c=self.make(["R"],[""]);g.observe(r,"experiment")
  original=g.read_info
  g.read_info=lambda tid:{**original(tid),"flags":4}
  v=g.verify(r,"");self.assertEqual(v["verified_reason"],"pf_exiting_kernel_cleanup");self.assertEqual(v["verified_flags"],4)
 def test_unknown_pf_exiting_is_not_exempted(self):
  g,r,e,c=self.make(["R"],[""])
  g.read_info=lambda tid:{"tid":tid,"start":100,"state":"R","flags":4}
  self.assertIsNone(g.verify(r,""));self.assertEqual(e,[])
 def test_reused_tid_with_pf_exiting_is_not_exempted(self):
  g,r,e,c=self.make(["reused"],[""]);g.observe(r,"experiment")
  original=g.read_info;g.read_info=lambda tid:{**original(tid),"flags":4}
  self.assertIsNone(g.verify(r,""));self.assertEqual(e,[])
 def test_membership_is_revalidated(self):
  g,r,e,c=self.make(["R"],["experiment"]);g.observe(r,"experiment")
  self.assertEqual(g.verify(r,"")["verified_reason"],"membership_revalidated")
if __name__=="__main__":unittest.main()
