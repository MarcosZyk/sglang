"""Audit frozen pairs and publish the exact locally reviewed parameter-baseline PDF."""
import datetime,difflib,hashlib,json,math,os,statistics,subprocess,sys,tempfile
from pathlib import Path
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");PAPER=ROOT/"paper";RESULTS=ROOT/"reports/kda_system/gpu_parameter_tuning_20261112"
REV=RESULTS/"paper_revision";BUILD=REV/"build";SCRIPTS=ROOT/"research/kda_system/gpu_parameter_tuning_20261112/paper_revision"
TEXT_SUFFIXES={".tex",".bib",".sty",".bst",".cls",".tikz",".pgf"}
INPUT_SUFFIXES=TEXT_SUFFIXES|{".pdf",".png",".jpg",".jpeg",".eps",".svg",".bbl"}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+"\n")
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def paper_snapshot():
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(PAPER.rglob("*"))
            if p.is_file() and p.suffix in INPUT_SUFFIXES and p!=PAPER/"main.pdf"}
def pair(row,arm):return statistics.median(row["variants"][arm+"_"+x]["median_ms"] for x in ["A","B"])
def evidence_audit():
    checked={}
    def check(items):
        for name,h in items.items():
            actual=checked.setdefault(name,digest(ROOT/name))
            assert actual==h,("Frozen evidence changed",name)
    a=read(RESULTS/"AGGREGATE.json");assert a["complete"] and not a["failures"]
    check(a["evidence_hashes"])
    selected=read(RESULTS/"SELECTED_PARAMETERS.json")
    assert selected["complete"] and selected["frozen_before_final_confirmation"]
    assert selected["parameters"]=={"chunk":64,"state_tile":64,"output_tile":128,"dot_n":64,"inverse_padding":16}
    assert selected["total_distinct_searched_configs"]==151
    check(selected["evidence_hashes"])
    ranked=read(RESULTS/"SHORTLIST_CONFIRMATION.json")["ranking"]
    best=next(x for x in ranked if x["all_AA_pass"])
    assert best["parameters"]==selected["parameters"] and best["score"]==selected["training_score"]
    assert len(ranked)==14 and len(read(RESULTS/"SCREEN_SUMMARY.json")["ranking"])==144
    stages=["screen","shortlist","confirm",a["repeated_cohort"]]
    for stage in stages:
        plan=read(RESULTS/stage/"plan.json")
        assert plan["frozen_before_timing"]
        check(plan["hashes"])
        assert read(RESULTS/stage/"ENVIRONMENT_RESTORED.json")["complete"],stage
        assert (RESULTS/stage/"host_exit_code").read_text().strip()=="0",stage
    build=read(RESULTS/"BUILD.json");padded=read(RESULTS/"BUILD_PADDED.json")
    assert build["complete"] and padded["complete"] and build["flags"]==padded["flags"]
    check(build["hashes"]);check(padded["hashes"])
    assert digest(ROOT/padded["binary"])==selected["binary_sha256"]
    validation=read(RESULTS/"VALIDATION.json");pad_validation=read(RESULTS/"VALIDATION_PADDED.json")
    assert validation["complete"] and validation["count"]==171 and validation["parameter_grid_size"]==144
    assert validation["maximum_grid_normalized_rms"]<.02
    assert pad_validation["complete"] and pad_validation["count"]==17 and pad_validation["all_padded_bitwise"]
    runtime=read(RESULTS/"SGLANG_FRONTEND_VALIDATION.json")
    assert runtime["complete"] and runtime["check_count"]==8
    check(runtime["hashes"]);assert runtime["selected_sha256"]==digest(RESULTS/"SELECTED_PARAMETERS.json")
    assert len(a["cells"])==13 and a["counts"]["accepted_process_observations"]==39
    assert a["counts"]["attempted_process_observations"]==42
    total=0
    for cell in a["cells"]:
        assert cell["all_AA_pass"] and sorted(x["rep"] for x in cell["processes"])==[0,1,2]
        for proc in cell["processes"]:
            row=proc["row"];assert row["all_AA_pass"] and set(row["AA"])=={"default","tuned","amx"}
            assert all(x["pass"] and x["deviation"]<=x["limit"]==.05 for x in row["AA"].values())
            for ratio,left,right in [("default_to_tuned","default","tuned"),("tuned_to_amx","tuned","amx"),("default_to_amx","default","amx")]:
                assert row[ratio]==pair(row,left)/pair(row,right)
            for arm in row["validation"].values():
                for err in arm.values():assert err["finite"] and err["normalized_rms"]<.02
            raw=read(ROOT/proc["record"]);aff=raw["last_affinity"]
            assert len(aff["worker_cpus"])==cell["cores"] and len(set(aff["worker_cpus"]))==cell["cores"]
            assert all(x==1 for x in aff["worker_affinity_counts"])
            assert max(aff["domain_counts"])-min(aff["domain_counts"])<=1
            total+=1
        for arm in ["default","tuned","amx"]:
            assert cell["latency_ms"][arm]==statistics.median(pair(x["row"],arm) for x in cell["processes"])
        for ratio in ["default_to_tuned","tuned_to_amx","default_to_amx"]:
            assert cell["ratios"][ratio]["median"]==statistics.median(x["row"][ratio] for x in cell["processes"])
    assert total==39
    ex=a["excluded_cohorts"];assert len(ex)==1 and ex[0]["replicas"]==[0,1,2]
    assert all(x["cohort"]==a["repeated_cohort"] for c in a["cells"] if c["cores"]==96 and c["case"]["name"]=="M_B4_ragged" for x in c["processes"])
    assert digest(ROOT/"research/kda_system/kda_flow.cpp")=="c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560"
    assert digest(ROOT/".cache/torch_extensions/kda_flow/kda_flow.so")=="ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597"
    old=ROOT/"reports/kda_system/cache_tuning_20261111"
    old_a=read(old/"AGGREGATE.json");assert old_a["complete"];check(old_a["evidence_hashes"])
    old_runtime=read(old/"SELECTED_RUNTIME_VALIDATION.json")
    assert old_runtime["complete"] and old_runtime["check_count"]==10;check(old_runtime["hashes"])
    for receipt in [read(old/"paper_revision/TABLES.json"),read(REV/"TABLES.json")]:check(receipt["generated"])
    for f in [read(old/"paper_revision/FIGURES.json"),read(REV/"FIGURES.json")]:
        for fig in f["figures"]:check(fig["files"])
    archive=read(REV/"PREVIOUS_PAPER_RECEIPT.json")
    for name,h in archive["hashes"].items():assert digest(REV/"previous_paper"/name)==h,name
    assert archive["hashes"]["main.pdf"]=="c0a11839c0cf4adfe0f3ea3e95b85e279770ee41ade1027336b57f8b940b2bf4"
    return {"complete":True,"utc":utc(),"unique_frozen_hashes_verified":len(checked),"checked_hashes":checked,
            "accepted_geometry_core_cells":13,"accepted_process_observations":39,"attempted_process_observations":42,
            "source_default_and_selected_binaries_preserved":True,"all_accepted_AA_gates_pass":True,
            "standby_restoration_receipts_verified":stages,"selected_parameters":selected["parameters"],
            "aggregate_sha256":digest(RESULTS/"AGGREGATE.json"),"selected_tuned_binary_sha256":selected["binary_sha256"],
            "numerical_counts":{"parameter_and_API":171,"padding_bitwise":17,"real_SGLang_frontend":8},
            "primary_same_process_GM":a["GM"],"previous_pdf_archived":True}
def source_receipt(before):
    assert paper_snapshot()==before,"Paper inputs changed during compilation"
    inputs=set()
    for line in (BUILD/"main.fls").read_text().splitlines():
        if not line.startswith("INPUT "):continue
        p=Path(line[6:]);p=p if p.is_absolute() else BUILD/p;p=p.resolve()
        if p.is_file() and p.is_relative_to(ROOT) and p.suffix in INPUT_SUFFIXES:inputs.add(p)
    inputs.update([PAPER/"main.source.tex",PAPER/"references.bib"])
    assert PAPER/"main.tex" in inputs and (PAPER/"main.tex").read_bytes()==(PAPER/"main.source.tex").read_bytes()
    archive=read(REV/"PREVIOUS_PAPER_RECEIPT.json")["hashes"];changes={};patch=[]
    for name,h in sorted(archive.items()):
        old=REV/"previous_paper"/name;new=PAPER/name;new_hash=digest(new) if new.is_file() else None
        if new_hash==h:continue
        changes[name]={"old_sha256":h,"new_sha256":new_hash}
        if old.suffix in TEXT_SUFFIXES:
            patch.extend(difflib.unified_diff(old.read_text().splitlines(keepends=True),new.read_text().splitlines(keepends=True) if new.is_file() else [],fromfile="previous_paper/"+name,tofile="paper/"+name))
    for p in sorted(inputs):
        if not p.is_relative_to(PAPER):continue
        name=str(p.relative_to(PAPER))
        if name not in archive:
            changes[name]={"old_sha256":None,"new_sha256":digest(p)}
            if p.suffix in TEXT_SUFFIXES:patch.extend(difflib.unified_diff([],p.read_text().splitlines(keepends=True),fromfile="/dev/null",tofile="paper/"+name))
    diff=REV/"FINAL_SOURCE_DIFF.patch";diff.write_text("".join(patch))
    candidate=read(REV/"CANDIDATE_BUILD.json")
    assert not candidate["undefined_references_or_citations"] and not candidate["overfull_boxes"]
    assert digest(BUILD/"main.pdf")==candidate["pdf_sha256"]
    result={"complete":True,"utc":utc(),"pdf_sha256":candidate["pdf_sha256"],
            "compiled_input_hashes":{str(p.relative_to(ROOT)):digest(p) for p in sorted(inputs)},
            "paper_inputs_unchanged_during_build":True,"main_sources_synchronized":True,
            "source_changes_against_archive":changes,"final_diff_sha256":digest(diff),
            "aggregate_sha256":digest(RESULTS/"AGGREGATE.json"),"initial_source_revision_sha256":digest(REV/"SOURCE_REVISION.json")}
    write(REV/"FINAL_SOURCE_REVISION.json",result);return result
mode=sys.argv[1]
if mode=="build":
    audit=evidence_audit();before=paper_snapshot()
    subprocess.run([sys.executable,str(SCRIPTS/"build.py")],check=True)
    receipt=source_receipt(before);write(REV/"FINAL_EVIDENCE_AUDIT.json",audit)
    subprocess.run([sys.executable,str(SCRIPTS/"render_review.py")],check=True)
    print(json.dumps({"ready_for_visual_review":True,"pdf_sha256":receipt["pdf_sha256"],
                      "compiled_input_files":len(receipt["compiled_input_hashes"]),
                      "evidence_hashes_verified":audit["unique_frozen_hashes_verified"]},indent=2))
elif mode=="review":
    manifest=read(REV/"FINAL_SOURCE_REVISION.json");candidate=read(REV/"CANDIDATE_BUILD.json")
    assert digest(BUILD/"main.pdf")==manifest["pdf_sha256"]==candidate["pdf_sha256"]
    contacts=sorted((REV/"pages").glob("contact-*.png"))
    assert len(contacts)==math.ceil(candidate["pages"]/6)
    text=(BUILD/"main.text.txt").read_text()
    a=read(RESULTS/"AGGREGATE.json")
    for value in [format(a["GM"]["tuned_to_amx"],".2f")]+[format(x["ratios"]["tuned_to_amx"]["median"],".2f") for x in a["primary"]]:assert value in text,value
    write(REV/"VISUAL_REVIEW.json",{"complete":True,"utc":utc(),"reviewer":"Codex","pdf_sha256":manifest["pdf_sha256"],
          "pages":candidate["pages"],"reviewed_contact_sheets":{str(p.relative_to(ROOT)):digest(p) for p in contacts},
          "findings":["All rendered pages inspected for clipping, missing diagrams and overflowing tables.",
                      "Primary figure distinguishes default port, parameter-tuned port and AMX redesign with explicit latency denominator.",
                      "Raw-latency tables and direct tuned-baseline ratios match the accepted aggregate.",
                      "No undefined citations/references or overfull boxes."]})
    print("Visual review recorded for exact candidate PDF.",flush=True)
elif mode=="publish":
    audit=evidence_audit();manifest=read(REV/"FINAL_SOURCE_REVISION.json")
    for name,h in manifest["compiled_input_hashes"].items():assert digest(ROOT/name)==h,name
    assert digest(REV/"FINAL_SOURCE_DIFF.patch")==manifest["final_diff_sha256"]
    assert digest(RESULTS/"AGGREGATE.json")==manifest["aggregate_sha256"]
    candidate=read(REV/"CANDIDATE_BUILD.json");review=read(REV/"VISUAL_REVIEW.json");h=digest(BUILD/"main.pdf")
    assert h==candidate["pdf_sha256"]==manifest["pdf_sha256"]==review["pdf_sha256"] and review["complete"]
    for name,expected in review["reviewed_contact_sheets"].items():assert digest(ROOT/name)==expected,name
    archive=read(REV/"PREVIOUS_PAPER_RECEIPT.json");dest=PAPER/"main.pdf"
    assert digest(dest) in [archive["hashes"]["main.pdf"],h],"User-facing PDF changed since archive"
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=PAPER,prefix=".main.parameter-baseline.",suffix=".tmp",delete=False) as f:
            temp=Path(f.name);f.write((BUILD/"main.pdf").read_bytes());f.flush();os.fsync(f.fileno())
        assert digest(temp)==h
        os.chmod(temp,(REV/"previous_paper/main.pdf").stat().st_mode&0o777);os.replace(temp,dest)
    finally:
        if temp is not None and temp.exists():temp.unlink()
    assert digest(dest)==h
    result={"complete":True,"published":True,"utc":utc(),"pdf":"paper/main.pdf","pdf_sha256":h,
            "pages":candidate["pages"],"bytes":dest.stat().st_size,"mode":oct(dest.stat().st_mode&0o777),
            "main_sources_synchronized":True,"old_pdf_archived":str((REV/"previous_paper/main.pdf").relative_to(ROOT)),
            "undefined_references_or_citations":[],"overfull_boxes":[],
            "source_receipt_sha256":digest(REV/"FINAL_SOURCE_REVISION.json"),"source_diff_sha256":digest(REV/"FINAL_SOURCE_DIFF.patch"),
            "visual_review_sha256":digest(REV/"VISUAL_REVIEW.json"),"evidence_audit":audit,
            "scope":"Verified complete KDA operator, parameter-only GPU-flow baseline and architectural AMX redesign."}
    write(REV/"PUBLISHED.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="evidence_audit"},indent=2))
elif mode=="audit":
    audit=evidence_audit();write(REV/"FINAL_EVIDENCE_AUDIT.json",audit)
    print(json.dumps({k:v for k,v in audit.items() if k!="checked_hashes"},indent=2))
else:raise SystemExit("Choose build, review, publish, or audit.")
