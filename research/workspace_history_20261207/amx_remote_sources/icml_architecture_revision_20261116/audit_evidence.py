"""Verify frozen research evidence and editorial claims without rerunning benchmarks."""
from common import *
archive=json.loads((O/"ARCHIVE.json").read_text());assert archive["complete"]
assert sha(P/"main.pdf")==archive["old_pdf_sha256"]==sha(O/"previous_paper/main.pdf")
for relative,digest in archive["files"].items():assert sha(O/"previous_paper"/relative)==digest,relative
generated=[n for n in archive["files"] if n.startswith("generated/")]
for relative in generated:assert sha(P/relative)==archive["files"][relative],relative
studies=[R/"reports/kda_system/tuned_amx_breakdown_20261116",R/"reports/kda_system/final_mechanism_micro_20261116"]
counts=[];summary_hashes={}
for study,filename in zip(studies,["BREAKDOWN_SUMMARY.json","MICRO_SUMMARY.json"]):
    summary=json.loads((study/filename).read_text());assert summary["complete"]
    d=study/summary["selected_cohort"];plan=json.loads((d/"plan.json").read_text())
    assert sha(d/"plan.json")==summary["plan_sha256"]
    for relative,digest in plan["hashes"].items():assert sha(R/relative)==digest,relative
    for relative,digest in summary["raw_hashes"].items():assert sha(R/relative)==digest,relative
    restored=json.loads((d/"ENVIRONMENT_RESTORED.json").read_text())
    assert restored["complete"] and all(all(row.values()) for row in restored["checks"].values())
    counts.append({"study":study.name,"frozen_files":len(plan["hashes"]),"raw_records":len(summary["raw_hashes"])})
    summary_hashes[str((study/filename).relative_to(R))]=sha(study/filename)
b=json.loads((studies[0]/"BREAKDOWN_SUMMARY.json").read_text())
c=next(c for c in b["cases"] if c["case"]["name"]=="M_B1")
fraction=c["gpu_groups_ms"]["correction"]/c["gpu_profile_total_ms"]
assert round(100*fraction,1)==49.2
assert round(100*c["correction_share_of_observed_gap"],1)==71.1
assert 128*128*4==64*1024 and 32*128*4==16*1024 and 2*32*128*4==32*1024
nc=(6843+63)//64
assert nc*32*128*128*2==107*1024**2
assert nc*32*64*256*2==107*1024**2
micro=json.loads((studies[1]/"MICRO_SUMMARY.json").read_text())
long=next(c for c in micro["cases"] if c["case"]["name"]=="L_B1")
ratio=next(e for e in long["effects"] if e["arm"]["name"]=="without_direct_BF16")["operator_speedup_geomean"]
assert ratio<1
source=json.loads((O/"SOURCE_UPDATED.json").read_text())
for relative,digest in source["sources"].items():assert sha(R/relative)==digest,relative
eval_text=(P/"evaluation_results.source.tex").read_text()
assert "Remaining runtime is 4.612 ms versus 4.106 ms" in eval_text
assert "0.99" in eval_text
assert "output preparation contribute 4.106" not in eval_text
audit={"complete":True,"utc":utc(),"studies":counts,"summary_hashes":summary_hashes,
       "archived_paper_files_verified":len(archive["files"]),"older_generated_files_preserved":len(generated),
       "source_receipt_sha256":sha(O/"SOURCE_UPDATED.json"),"baseline_correction_fraction":fraction,
       "hardware_storage_extents_verified":True,"long_BF16_complete_ratio_retained":ratio,
       "residual_time_attribution_corrected":True,"services_restoration_verified":True,
       "audit_source_sha256":sha(Path(__file__))}
write(O/"FINAL_DATA_AUDIT.json",audit)
print(json.dumps(audit,indent=2),flush=True)
