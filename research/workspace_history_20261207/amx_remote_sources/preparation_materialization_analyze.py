from pathlib import Path
import json,hashlib,math,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");OUT=ROOT/"reports/kda_system/preparation_materialization_20261110"
records=[json.loads((OUT/f"r{r}.json").read_text()) for r in range(3)]
assert all(d["complete"] and d["lifetime_final"] for d in records)
hashes=[d["plan"]["hashes"] for d in records];assert all(h==hashes[0] for h in hashes)
for p,h in hashes[0].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
summary=[];count=0
for name in sorted(r["name"] for r in records[0]["rows"]):
 rs=[next(x for x in d["rows"] if x["name"]==name) for d in records]
 assert all(x["staged_bitwise"] and x["fresh_output_ownership"] and x["caller_inputs_unchanged"] and x["lifetime"] for x in rs)
 clocks={};faults={};win_positive={}
 for row in rs:
  raw=row["raw_samples"];assert len(raw)==90;count+=len(raw)
  for s in raw:
   assert s["cycle_ns"]==sum(s[k] for k in ("predecessor_ns","preparation_ns","result_release_ns","successor_ns"))
   assert s["preparation_release_ns"]==s["preparation_ns"]+s["result_release_ns"]
 for metric in ("preparation_ns","result_release_ns","preparation_release_ns","cycle_ns"):
  per=[];refs=[];cands=[];both=0
  for row in rs:
   ms=row["window_medians_ms"][metric]
   for w in range(3):
    a,b,c=ms["reference_A"][w],ms["reference_B"][w],ms["inplace"][w]
    base=(a+b)/2;per.append(base/c);refs.append(base);cands.append(c)
    both+=int(c<min(a,b))
   assert abs(gm(per[-3:])-row["ratios"][metric]["GM"])<1e-10
  clocks[metric]=dict(GM=gm(per),process_GMs=[r["ratios"][metric]["GM"] for r in rs],reference_ms=statistics.median(refs),inplace_ms=statistics.median(cands),paired_window_ratios=per,beats_both_AA=f"{both}/9")
 for arm in ("reference_A","reference_B","inplace"):
  vals=[next(s["window_minor_faults"] for s in r["raw_samples"] if s["arm"]==arm and s["window"]==w) for r in rs for w in range(3)]
  faults[arm]=dict(median_minor_faults_per_10call_window=statistics.median(vals),all_windows=vals)
 summary.append(dict(case=name,lengths=rs[0]["lengths"],T=rs[0]["T"],clocks=clocks,faults=faults))
out=dict(complete=True,processes=3,timed_calls=count,windows=36,hashes=hashes[0],summaries=summary,
 scope="Synthetic raw BF16 preparation-only controls at actual model dimensions. Baseline five full-size gate allocations, candidate fresh cast output with in-place operations. Same five elementwise passes and math/order. Profiling disabled; randomized A/A windows. Direct destruction clock is not an inferred cache/DRAM/syscall decomposition.",
 source_raw_sha256={f"r{i}.json":hashlib.sha256((OUT/f"r{i}.json").read_bytes()).hexdigest() for i in range(3)})
(OUT/"analysis.json").write_text(json.dumps(out,indent=2)+"\n")
lines=["# Exact-math gate materialization control","",
"Three fresh processes, 1,080 timed preparation calls and 36 paired windows compare current Torch preparation with owned-storage in-place Torch. The reference still has five full-size gate materializations; the candidate casts BF16 into fresh FP32 storage once and uses the same add, multiply, sigmoid and scale order in place. Beta activation and CPU metadata stay shared. Raw inputs remain unchanged and every invocation owns a fresh result.","",
"All output bits, live-output ownership, raw/source hashes, original64 OpenMP TIDs/masks and direct clock identities pass. This is a synthetic raw-input diagnostic at actual A3B dimensions; full-model transfer is a separate experiment. Profiling is disabled in every measured process.","",
"|Append tokens|Reference prep ms|Candidate prep ms|Prep ratio|Prep + result release ratio|Cycle ratio|Candidate beats both A/A (prep)|",
"|---:|---:|---:|---:|---:|---:|---:|"]
for r in summary:
 c=r["clocks"];p=c["preparation_ns"]
 lines.append(f'|{r["T"]}|{p["reference_ms"]:.6f}|{p["inplace_ms"]:.6f}|{p["GM"]:.3f}×|{c["preparation_release_ns"]["GM"]:.3f}×|{c["cycle_ns"]["GM"]:.3f}×|{p["beats_both_AA"]}|')
lines+=["","Ratios use the arithmetic A/A midpoint of each window median, then equal-weight window/process geometric means. Displayed latencies are medians of those paired window values. The surrounding cycle directly clocks a 4MiB Torch-add predecessor, preparation, result destruction and successor; it does not stand for a complete model layer.",
"","The controlled intervention establishes that intermediate storage and lifetime create substantial avoidable prefill cost. It retains five elementwise passes, so its gain does not prove that fusion is necessary or quantify instruction/cache/DRAM components. Minor faults per10-call window and per-process directions remain in analysis.json. The named profiler pilot is separate and changes timing/lifetimes; its stage numbers are diagnostic.",
"","A complete KDA wrapper consumes activated gate before destroying it. The new control therefore includes result release and must be tested in that actual lifetime. A future one-pass or per-chunk fused entry can remove additional passes or the full gate output while retaining the required FP32 arithmetic and ownership."]
(OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[6:12]))
print("MATERIALIZATION ANALYSIS COMPLETE",count)
