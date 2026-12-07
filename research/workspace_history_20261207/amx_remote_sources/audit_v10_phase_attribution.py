"""Independent integer-clock decomposition of the completed v10 experiment.
No model/kernel execution. Frozen sources, timings and plans stay unchanged.
"""
from pathlib import Path
import json,hashlib,math,statistics
assert Path("/.dockerenv").exists()
R=Path("/workspace");D=R/"reports/kda_system/flow_model_v10_20261110"
plan=json.loads((D/"plan.json").read_text());state=json.loads((D/"status.json").read_text())
audit=json.loads((D/"AUDIT.json").read_text());release=json.loads((D/"lock_guard/released.json").read_text())
assert state["complete"] and audit["complete"] and release["complete"] and release["error"] is None
for rel,h in plan["hashes"].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
rows=state["rows"];assert len(rows)==24 and sum(len(r["requests"]) for r in rows)==60
lookup={r["measurement"]:r for r in rows};assert len(lookup)==24
phases={m:{1:dict(core_ns=0,prep_ns=0,tail_ns=0,wrapper_ns=0,model_ns=0,forwards=0),
           2:dict(core_ns=0,prep_ns=0,tail_ns=0,wrapper_ns=0,model_ns=0,forwards=0)} for m in lookup}
calls=forwards=0
for line in (D/"geometry_r0.jsonl").read_text().splitlines():
 g=json.loads(line);m=g["measurement"]
 if m not in lookup:continue
 assert g["mode"] in (1,2) and len(g["kda_call_records"])==20 and g["kda_calls"]==20
 p=phases[m][g["mode"]];wrapper=core=prep=tail=0
 for i,c in enumerate(g["kda_call_records"]):
  a,b,e,z=[c[k] for k in ("preparation_begin_ns","core_begin_ns","core_end_ns","wrapper_return_ns")]
  assert a<=b<=e<=z and c["core_ordinal"]==i
  assert c["preparation_ns"]==b-a and c["core_ns"]==e-b
  core+=e-b;prep+=b-a;tail+=z-e;wrapper+=z-a;calls+=1
 assert core==g["kda_core_ns"] and prep==g["kda_prepare_ns"] and wrapper==core+prep+tail
 assert wrapper<=g["model_forward_ns"]
 p["core_ns"]+=core;p["prep_ns"]+=prep;p["tail_ns"]+=tail
 p["wrapper_ns"]+=wrapper;p["model_ns"]+=g["model_forward_ns"];p["forwards"]+=1;forwards+=1
assert calls==15600 and forwards==780
for ps in phases.values():
 for p in ps.values():p["outside_wrapper_ns"]=p["model_ns"]-p["wrapper_ns"]
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
contrasts=[]
for case in ("M_B1","M_B4_ragged"):
 for rep in range(3):
  group={r["label"]:r for r in rows if r["case"]==case and r["rep"]==rep}
  assert set(group)=={"fixed_A","fixed_B","materialization","flow"}
  for mode in (1,2):
   a=phases[group["fixed_A"]["measurement"]][mode];b=phases[group["fixed_B"]["measurement"]][mode]
   ref={k:(a[k]+b[k])/2 for k in a}
   for label in ("materialization","flow"):
    c=phases[group[label]["measurement"]][mode]
    x=dict(case=case,rep=rep,phase="prefill" if mode==1 else "decode",candidate=label,
      reference_model_ms=ref["model_ns"]/1e6,candidate_model_ms=c["model_ns"]/1e6,
      reference_wrapper_ms=ref["wrapper_ns"]/1e6,candidate_wrapper_ms=c["wrapper_ns"]/1e6,
      reference_outside_ms=ref["outside_wrapper_ns"]/1e6,candidate_outside_ms=c["outside_wrapper_ns"]/1e6,
      saved_model_ms=(ref["model_ns"]-c["model_ns"])/1e6,
      saved_wrapper_ms=(ref["wrapper_ns"]-c["wrapper_ns"])/1e6,
      saved_outside_ms=(ref["outside_wrapper_ns"]-c["outside_wrapper_ns"])/1e6,
      AA_model_difference_ms=abs(a["model_ns"]-b["model_ns"])/1e6)
    assert abs(x["saved_model_ms"]-x["saved_wrapper_ms"]-x["saved_outside_ms"])<1e-8
    contrasts.append(x)
summary=[]
for case in ("M_B1","M_B4_ragged"):
 for phase in ("prefill","decode"):
  for label in ("materialization","flow"):
   xs=[x for x in contrasts if x["case"]==case and x["phase"]==phase and x["candidate"]==label]
   summary.append(dict(case=case,phase=phase,candidate=label,
      model_GM=gm([x["reference_model_ms"]/x["candidate_model_ms"] for x in xs]),
      wrapper_GM=gm([x["reference_wrapper_ms"]/x["candidate_wrapper_ms"] for x in xs]),
      outside_GM=gm([x["reference_outside_ms"]/x["candidate_outside_ms"] for x in xs]),
      saved_model_ms=[x["saved_model_ms"] for x in xs],
      saved_wrapper_ms=[x["saved_wrapper_ms"] for x in xs],
      saved_outside_ms=[x["saved_outside_ms"] for x in xs]))
out=dict(complete=True,main_calls=calls,main_forwards=forwards,main_cohorts=24,main_requests=60,
  sources_verified=True,guard_released=True,scope="Independent integer-clock decomposition, no causal attribution to a particular allocation/cache/runtime mechanism.",
  contrasts=contrasts,summary=summary,source_raw_sha256={n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ("plan.json","status.json","geometry_r0.jsonl","AUDIT.json")})
(D/"PHASE_ATTRIBUTION_20261111.json").write_text(json.dumps(out,indent=2)+"\n")
lines=["# Completed v10: actual softplus KDA status","",
"Completed24 cohorts/60 requests, four arms and three temporal rounds in one loaded A3B model. All100 separate numerical calls match output, FP32 state and input bytes; generated IDs and actual execution geometry match. The actual softplus branch was verified before main timing. Frozen hashes, all15,600 main call clocks/780 forwards, strict IPC restoration and final guard release pass.","",
"|Case|Combined prefill wrapper|Combined decode core|Combined decode wrapper|Recorded E2E|",
"|---|---:|---:|---:|---:|"]
analysis=json.loads((D/"analysis.json").read_text())
for case in ("M_B1","M_B4_ragged"):
 x=next(x for x in analysis["results"] if x["case"]==case and x["comparison"]=="flow_vs_baseline")["metrics"]
 lines.append(f'|{case}|{x["prefill_wrapper_ms"]["paired_GM"]:.3f}x|{x["decode_core_ms"]["paired_GM"]:.3f}x|{x["decode_wrapper_ms"]["paired_GM"]:.3f}x|{x["e2e_ms"]["paired_GM"]:.3f}x|')
lines+=["","The wrapper directly includes gate/metadata preparation, KDA numerical core and return/lifetime. It is distinct from the full attention layer. Ratios use matched A/A midpoints, then geometric means over three temporal rounds. Raw milliseconds and all per-round directions remain in latency_contrasts.csv.",
"","The isolated caller/core contribution compares flow with materialization, holding preparation fixed: B1 decode core1.666x and wrapper1.264x. Raw-storage reuse is strongly effective for long prefill, while materialization alone gives B1 decode wrapper0.968x. The evidence supports phase-specific preparation rather than applying it indiscriminately.",
"","Whole-model speedup requires additional attribution. In B1 decode, materialization alone slows the timed KDA wrapper in all rounds yet the complete-model phase becomes much faster in rounds1/2. The direct decomposition records that those model gains are outside the wrapper. It neither credits them to the KDA core nor identifies their allocator/cache/frequency cause. Cross-process confirmation and a focused profile of intervening model stages are the next checks.",
"","The source drafts for introduction/background/design are in paper/revision_20261110_flow. The existing paper/main.pdf has not yet incorporated these new model results. The old analyzer's safe-gate wording is superseded here: this model experiment uses the actual unbounded softplus gate.","",
"|B1 materialization-only decode round|Model time saved ms|Wrapper time saved ms|Outside-wrapper time saved ms|A/A model difference ms|",
"|---:|---:|---:|---:|---:|"]
for x in contrasts:
 if x["case"]=="M_B1" and x["phase"]=="decode" and x["candidate"]=="materialization":
  lines.append(f'|{x["rep"]}|{x["saved_model_ms"]:.3f}|{x["saved_wrapper_ms"]:.3f}|{x["saved_outside_ms"]:.3f}|{x["AA_model_difference_ms"]:.3f}|')
(D/"STATUS_REVIEW_20261111.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[-5:]))
print("PHASE ATTRIBUTION VERIFIED",calls,forwards)
