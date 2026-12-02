"""Land validated candidate and update its diagnostic generator. Run after campaign."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
INC=ROOT/"research/kda_system/cooperative_head_20261130/cooperative_head.inc"
OLD_BUILDER=ROOT/"research/kda_system/intra_head_diagnosis_20261201/build_diagnostic.py"
OUT=ROOT/"reports/kda_system/intra_head_allocation_fix_20261202"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
validation=json.loads((OUT/"validation.json").read_text())
summary=json.loads((OUT/"summary.json").read_text())
assert validation["complete"] and summary["complete"]
assert sha(INC)=="fb7153e496bbc77aafdbebc897ee7d60792aa42732fb73218c2d75eb576d9b47",sha(INC)
fixed=(HERE/"cooperative_head_reuse.inc").read_text()
assert hashlib.sha256(fixed.encode()).hexdigest()==summary["build_receipt"]["fixed_candidate_sha256"]
# Preserve the exact old compilation inputs and binary for later reproduction.
legacy=HERE/"legacy_core";legacy.mkdir(exist_ok=True)
base=ROOT/".cache/torch_extensions/kda_head_diagnostic_20261201"
for filename in ("kda_head_diagnostic_20261201.cpp","kda_head_diagnostic_20261201.so","cache_helpers.inc","receipt.json"):
    source=base/filename;target=legacy/filename
    assert not target.exists(),target
    target.write_bytes(source.read_bytes())
builder=OLD_BUILDER.read_text()
(HERE/"build_diagnostic_before.py").write_text(builder)
builder=builder.replace('replace("(prep_mode==0||prep_mode==1)", "(prep_mode>=0&&prep_mode<=2)")\n',"")
builder=builder.replace('replace("(prep_mode==0||window==1)", "(prep_mode!=1||window==1)")\n',"")
start=builder.index('replace("""    if(prep_mode==1)private_prep=')
end=builder.index("# Phase CPU clocks",start)
block='''replace("""    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;""",
"""    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    double prep_cpu_ns=0,consume_cpu_ns=0,wait_cpu_ns=0;
    int64_t prep_calls=0,consume_calls=0;
    const double cpu_start=profile?diagnostic_cpu_stamp():0;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;""")

'''
builder=builder[:start]+block+builder[end:]
start=builder.index('replace("""        } else {')
end=builder.index('replace("double* row=metrics.data_ptr<double>()+tid*9;"',start)
builder=builder[:start]+builder[end:]
builder=builder.replace('"private replicated window mode=2"', '"persistent worker/caller scratch and private window mode=2"')
INC.write_text(fixed);OLD_BUILDER.write_text(builder)
# Make patch_and_build reproducible from immutable old inputs after delivery.
patch=(HERE/"patch_and_build.py").read_text()
patch=patch.replace('original=INC.read_text()\nassert sha(INC)=="fb7153e496bbc77aafdbebc897ee7d60792aa42732fb73218c2d75eb576d9b47",sha(INC)',
    'original=(HERE/"cooperative_head_before.inc").read_text() if (HERE/"cooperative_head_before.inc").exists() else INC.read_text()\n'
    'assert hashlib.sha256(original.encode()).hexdigest()=="fb7153e496bbc77aafdbebc897ee7d60792aa42732fb73218c2d75eb576d9b47"')
patch=patch.replace('OLD=ROOT/".cache/torch_extensions/kda_head_diagnostic_20261201"',
    'OLD=HERE/"legacy_core" if (HERE/"legacy_core").exists() else ROOT/".cache/torch_extensions/kda_head_diagnostic_20261201"')
(HERE/"patch_and_build_measured.py").write_text((HERE/"patch_and_build.py").read_text())
patch=patch.replace('"original_candidate_sha256":sha(INC)', '"original_candidate_sha256":hashlib.sha256(original.encode()).hexdigest()')
(HERE/"patch_and_build.py").write_text(patch)
# The actual include is also compiled without observer clocks to validate delivery.
prefix=(legacy/"kda_head_diagnostic_20261201.cpp").read_text().split("// Experimental C32 intra-head cooperative prefill.")[0]
name="kda_head_reuse_plain_20261202"
build=ROOT/".cache/torch_extensions"/name;build.mkdir(parents=True,exist_ok=True)
generated=build/(name+".cpp")
generated.write_text(prefix+fixed.replace("kda_cache_team","kda_head_reuse_plain"))
(build/"cache_helpers.inc").write_bytes((legacy/"cache_helpers.inc").read_bytes())
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=name,sources=[str(generated)],build_directory=str(build),
    extra_include_paths=[str(build)],extra_cflags=flags,extra_ldflags=["-fopenmp"],
    is_python_module=False,verbose=True)
import py_compile
py_compile.compile(str(OLD_BUILDER),doraise=True)
receipt={"complete":True,"candidate_path":str(INC),"candidate_sha256":sha(INC),
 "diagnostic_builder_sha256":sha(OLD_BUILDER),"plain_binary_sha256":sha(binary),
 "legacy_binary_sha256":sha(legacy/"kda_head_diagnostic_20261201.so"),
 "legacy_cpp_sha256":sha(legacy/"kda_head_diagnostic_20261201.cpp"),
 "patch_measured_sha256":sha(HERE/"patch_and_build_measured.py"),
 "patch_reproducible_sha256":sha(HERE/"patch_and_build.py"),
 "changes_applied":True,"plain_flags":flags}
(OUT/"delivery.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("REUSE_DELIVERY_COMPILED",json.dumps(receipt),flush=True)
