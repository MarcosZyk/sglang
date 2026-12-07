"""Freeze the small phase-only stride/panel grid before any timing."""
from common import *
import ast
assert Path("/.dockerenv").exists()
P=O/"layout_phase";P.mkdir(exist_ok=True);assert not (P/"plan.json").exists()
validation=json.loads((O/"VALIDATION_LAYOUT_PROBE.json").read_text());assert validation["complete"]
build=json.loads((O/"BUILD_LAYOUT_PROBE.json").read_text());assert build["complete"]
old=json.loads((O/"BUILD_V3.json").read_text());assert old["complete"]
paths=[S/x for x in ["common_layout.py","validate_layout.py","prepare_layout_plan.py","layout_worker.py","run_layout_phase.sh","common.py","common_v2.py","common_v3.py","cleanup.py","restore_check.py"]]
paths += [O/"BUILD_LAYOUT_PROBE.json",O/"VALIDATION_LAYOUT_PROBE.json",O/"BUILD_V3.json",R/TRACE,R/"research/kda_system/balanced_affinity.py",R/".cache/affinity_probe/probe.so"]
paths += [R/name for name in build["hashes"]]+[R/name for name in old["hashes"]]
for f in paths:
 if f.suffix==".py":ast.parse(f.read_text())
plan=dict(frozen_before_timing=True,stage="layout_phase",seed=2026111137,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 configs=[dict(cores=64,rep=r) for r in range(3)],chunks=[32,64,128],panels=[32,64,128],row_strides=[128,144],
 heads=32,Dv=128,iterations_per_phase_call=64,windows=7,trials_per_window=8,warmups_per_timed_call=2,
 AA_limit=.05,allocation_policy="One same64-byte-aligned scratch backing and same inputs for both row strides at each C. No allocation, normalization or coefficient preparation inside phase timing.",
 controls="Adjacent same-path A/A pairs for EACH stride and value panel; balanced4/4 A-first order in each8-trial window and randomized group order; three fresh processes; balanced64 workers; pipeline lock and project standby pause/restore.",
 scope="Triangular solve phase ONLY, amortized over64 repetitions/call on trained A3B H32 operands. Not complete KDA, cold-cache, serving or PMU evidence. Stride interventions also change which lines are accessed, as intended; backing allocation address is fixed.",
 hashes={str(f.relative_to(R)):sha(f) for f in paths})
write(P/"plan.json",plan);print("LAYOUT PHASE PLAN",len(plan["chunks"])*len(plan["panels"]),"configurations x3 processes",flush=True)
