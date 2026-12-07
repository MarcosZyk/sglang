"""Final source/build/cohort/restoration/publication consistency audit."""
from capacity_common import *
stage_names=["validate","validate_v2","pilot","confirm","confirm_repeat01","confirm_repeat02","scratch"]
hashes={}
def merge(table):
    for f,h in table.items():
        if f in hashes:assert hashes[f]==h,(f,hashes[f],h)
        hashes[f]=h
for stage in stage_names:
    P=O/stage;plan=json.loads((P/"plan.json").read_text());merge(plan["hashes"])
    restored=json.loads((P/"ENVIRONMENT_RESTORED.json").read_text());assert restored["complete"]
    if stage!="validate":assert int((P/"host_exit_code").read_text())==0
    else:assert int((P/"host_exit_code").read_text())==1
for f,h in hashes.items():assert sha(R/f)==h,f
a=json.loads((O/"AGGREGATE_round03.json").read_text());assert a["complete"] and a["accepted_observations"]==51
assert len(a["results"])==17 and all(r["maximum_AA_deviation"]<=.05 for r in a["results"])
v=json.loads((O/"validate_v2/VALIDATION.json").read_text());assert v["complete"] and v["count"]==93
scratch=json.loads((O/"SCRATCH_SUMMARY.json").read_text());assert scratch["complete"] and scratch["bitwise_source_copy_checks"]==33
pub=json.loads((O/"paper_revision/PUBLISHED.json").read_text());assert pub["published"] and sha(R/pub["pdf"])==pub["pdf_sha256"]
old=json.loads((R/"reports/kda_system/gpu_parameter_tuning_20261112/paper_revision/PUBLISHED.json").read_text())
for f,h in old["evidence_audit"]["checked_hashes"].items():assert sha(R/f)==h,f
attempted=0
for stage in ["confirm","confirm_repeat01","confirm_repeat02"]:
    for f in (O/stage).glob("worker_*.json"):attempted+=len(json.loads(f.read_text())["rows"])
assert attempted==81
before={x["Name"]:x for x in json.loads((O/"validate_v2/containers_before.json").read_text())}
after={x["Name"]:x for x in json.loads((O/"FINAL_CONTAINERS.json").read_text())}
environment={}
for name,x in before.items():
    y=after[name];checks={"same_container":x["Id"]==y["Id"],"same_image":x["Image"]==y["Image"],
                         "same_cpuset":x["HostConfig"]["CpusetCpus"]==y["HostConfig"]["CpusetCpus"],
                         "same_running":x["State"]["Running"]==y["State"]["Running"],"same_paused":x["State"]["Paused"]==y["State"]["Paused"]}
    assert all(checks.values()),(name,checks);environment[name]=checks
record={"complete":True,"utc":utc(),"unique_frozen_plan_hashes_verified":len(hashes),"old_publication_evidence_hashes_verified":len(old["evidence_audit"]["checked_hashes"]),
        "geometry_core_cells":9,"diagnostic_candidates":65,"confirmed_parameter_geometry_contrasts":17,"accepted_process_observations":51,
        "attempted_process_observations":attempted,"numerical_checks":93,"scratch_bitwise_checks":33,"all_accepted_AA_pass":True,
        "environment":environment,"pdf_sha256":pub["pdf_sha256"],"pdf_pages":pub["pages"],
        "report_sha256":sha(O/"REPORT.md"),"aggregate_sha256":sha(O/"AGGREGATE_round03.json"),
        "raw_latencies_sha256":sha(O/"CONFIRMED_LATENCIES.csv"),"scratch_summary_sha256":sha(O/"SCRATCH_SUMMARY.json"),
        "issue_ledger_sha256":sha(S/"CAPACITY_ISSUE_LEDGER.md"),"scope":"Complete KDA operator parameter study, separate support-lifetime diagnostic, capacity model and local paper revision."}
target=O/"FINAL_AUDIT.json";assert not target.exists();write(target,record)
print("FINAL AUDIT PASSED",len(hashes),"frozen hashes,",51,"accepted observations,",pub["pdf_sha256"],flush=True)
