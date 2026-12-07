# Reconsidering KDA execution on AMX CPUs

This design note combines controlled operator evidence in
`reports/kda_system/flow_exploration_20261110/` with completed model integration
in `reports/kda_system/flow_model_v4_20261110/`. It separates mathematical
dependencies, execution costs, and decisions made from actual serving geometry.
The controlled operator tests repeat trained 4096-token activation rows at
ServeGen-selected geometries. The complete-model experiment runs
Kimi-Linear-48B-A3B-Instruct on source-ID-specific proxy text with those token
budgets; ServeGen does not supply the original production payload.

The key design choice is the lifetime and ownership of recurrent state.
AMX accelerates matrix products within a CPU core; normalization, gate scans,
packing, triangular substitution and AMX calls consume the resources of that
same core. Exposing more independent mathematical tasks is useful only if their
execution saves more critical-path time than their buffers, dispatch and
synchronization cost. Our first windowed implementation exposed additional
parallelism but lost to streaming even after removing gratuitous workspace
initialization. Our first short-task OpenMP implementation won consecutive
calls but lost once the next model stage restored the large thread team.
These counterexamples guide the redesign.

## Mathematical execution boundary

Use state orientation `S[V,K]`. For one token, with normalized query/key and
channelwise decay `alpha`,

```
R       = S diag(alpha)
delta   = beta (v - R k)
S_new   = R + delta k^T
output  = S_new q
```

Heads, requests and value rows are independent. Tokens sharing one state must
respect recurrent order. Normalization and gate activation are necessary
operand computations, but materializing all their intermediate tensors is an
implementation choice. A single value row can keep its live state in SIMD
registers across decay, prediction, rank-one update and readout.

For a prefill chunk, state-independent normalization, inclusive/reverse gate
scans and causal coefficients can be prepared early. Incoming-state products
then provide the prediction and old-state readout. A unit-lower triangular
solve produces Delta. Readout and the outgoing-state product become
mathematically independent after Delta exists; only the outgoing state is
required by the next chunk. Splitting those tasks nevertheless introduces a
publication/lifetime boundary for coefficients, Delta and old-state readout.
Their independence does not establish that an extra executor phase is faster.

The current validated prefill keeps a whole head's state and chunk order on
one worker. It packs the canonical FP32 state directly into the BF16 incoming
operand, combines key/query incoming products, and constructs outgoing
weighted keys directly in paired BF16/VNNI format. The redesigned scheduler
changes ownership assignment among independent heads, without changing these
arithmetic or rounding steps.

## Two execution cost models

A GPU-oriented staged implementation can be approximated as

```
T_GPU = sum_s [launch_s + max(F_s / Pi_s, Q_s / BW_s)]
        + state-dependence and synchronization cost.
```

The phase `s` may expose a large grid of chunk/head or value-block tasks.
Effective compute `Pi_s` and traffic `Q_s` depend on occupancy, tile shape and
materialized intermediates. This model describes why broad phase-level
parallelism is attractive on GPUs. It is an architectural comparison, not a
measured GPU latency model or proof that every GPU implementation has the same
pipeline.

For a streaming AMX CPU call, let `j=(request,head)`, let `L_j` be the
tokens appended in this call, let `c_j=ceil(L_j/C)`, and let `A_p` be the
heads owned by CPU worker `p`. The full input length and the cached prefix
length are distinct from this append length:

```
T_CPU ≈ T_entry + T_output + T_plan + T_dispatch(P)
        + max_p sum_{j in A_p} [c_j tau_chunk + tau_tail(j)]
        + T_join + T_model_team_transition.
```

Here `tau_chunk` includes SIMD work, packing, the triangular solve and AMX
products. It is a calibrated execution cost, not peak-FLOPs time.
Memory locality and contention can make it depend on the assignment and
concurrency; the constant-cost form is a scheduling approximation.

A chunked serving prefill executes several such calls. Its model is
`T_prefill_core = sum_f T_CPU(f)`, with lengths, state ownership and head
assignment taken from each actual forward `f`. A cached prefix initializes
the incoming recurrent state; its old tokens are not reprocessed as the
current append. This prevents a whole-request scheduling bound from being
misapplied to a scheduler-truncated call.

This model identifies two different regimes. Prefill has enough arithmetic
to amortize one team dispatch, but mixed request lengths can make the maximum
worker load dominate. Decode has a fixed state per active request and very
little work per head, so dispatch/join and model-team transitions can dominate
even though more worker tasks are mathematically available.

For short calls the executor decision is a discrete comparison:
`(executor, workers)* = argmin [dispatch(executor,workers) +
ceil(BH/workers)*head_cost + memory_cost + successor_cost]`.
Both the existing ATen executor and the independent pool belong in this
comparison. The marker experiment establishes a worker-count effect, but its
cost cannot be substituted for a calibrated KDA dispatch cost: computation,
worker arrival and sleep behavior interact in real calls. The validated policy
therefore uses actual complete-core and successor-cycle comparisons.

## Prefill: balance causal owners before splitting phases

The ServeGen ragged case has lengths `[326,624,1286,2908]`, H32 and C32.
Its head weights are `[11,20,41,91]`, each repeated 32 times. The original
contiguous static range gives the same worker multiple heads of the same
long request. Longest-processing-time assignment places heavy heads first on
the least-loaded worker and keeps each head's complete causal computation
together.

|Physical cores|Static critical chunk count|Balanced critical count|Whole-head model lower bound|
|---:|---:|---:|---:|
|32|364|163|163|
|48|273|113|109|
|64|182|91|91|
|80|182|91|91|
|96|182|91|91|

The lower bound is `max(max_j c_j, ceil(sum_j c_j/P))`. Matching it establishes
optimality only in the constant-cost whole-head assignment model. It does not
establish globally optimal KDA execution, because value-row splitting,
memory effects, packing and synchronization remain outside that model.

Actual instrumented callbacks show the predicted imbalance: the ragged
case's longest/shortest callback is approximately 9.13/1.10 ms, whereas the
equal-length B4 control is approximately 4.39/3.78 ms. Separate uninstrumented
three-process confirmation gives about 1.31–1.35x paired complete-KDA speedup
at 64 cores, with bitwise-identical output and state.

The serving policy therefore preserves reference streaming for B1 and
uniform batches. It enables balanced assignment for sufficiently mixed
lengths with more active heads than model threads. The current conservative
guard is a longest/shortest length ratio of at least two. This is an
implementation policy, not a theorem or a fitted globally optimal threshold.


## Actual chunked prefill: apply the model to each call

The complete-model server uses a 4096-token prefill budget. The offered ragged
request group still has lengths `[326,624,1286,2908]`, but every accepted
comparison executes two forwards:

|Forward|Appended lengths|Existing prefixes|KDA implementation|
|---|---|---|---|
|First, 4096 tokens|[326,624,1286,1860]|[0,0,0,0]|Reference versus balanced|
|Second, 1048 tokens|[1048]|[1860]|Reference in all arms|

Thus the first call has weights `[11,20,41,59]`, each repeated 32 times.
At 64 workers, contiguous assignment has maximum load118, LPT has70, and the
elementary maximum/average lower bound is66. The elementary bound is loose.
For any makespan below70, each59-weight job must occupy a separate worker:
even the smallest additional job has weight11. The32 heavy jobs consume32
workers. The other32 workers must process `32*(11+20+41)=2304` chunks,
requiring average load72, a contradiction. Pairing `59+11` on32 workers
and `41+20` on32 workers gives a feasible makespan70. Therefore70 is the
exact optimum in this constant-cost, unsplit-head assignment model.

The first-forward core clock sums20 KDA layers. Three temporal rounds in one
loaded model process give paired ratios1.436/1.355/1.433 (GM1.407).
Complete-prefill core additionally includes the unchanged1048-token reference
call and gives GM1.240. Its median paired-reference/flow core times are
189.059/158.624ms. These measurements differ in geometry and scope from the
standalone full-request GM1.328. The first temporal round includes
shape-specific setup not covered by the1024-token warmup and has a large A/A
difference; per-round milliseconds and A/A controls remain in
`flow_model_v4_20261110/PREFILL_MODEL_RECONCILIATION.md`.

The exact70 result concerns task assignment with fixed costs. It does not
optimize AMX tile shape, SIMD phases, allocation, cache traffic, inter-worker
communication, value-row splitting, state-independent preparation or the
server's choice of prefill budget. Those alternatives change the feasible
execution and its costs and must be evaluated separately.

## Decode: preserve the model team and select a short-task executor

A full head's FP32 state is 64 KiB for D128. Decode fuses one state-row load,
all required arithmetic and the state-row store in SIMD registers. Splitting
value rows increases tasks but can duplicate normalization, while a separate
normalize-once phase introduces another dispatch/barrier. Both were tested;
neither provided the broad win that task-count reasoning alone suggested.
Algebraically moving readout before the update also changes floating-point
association and did not become the validated default.

Reducing the OpenMP team directly is insufficient. With a large ATen stage
before and after the KDA call, the small-team experiment changed a roughly
0.34 ms cycle into roughly 2.6 ms. The correct execution boundary is the
whole model-stage cycle, rather than consecutive isolated small-team calls.

The implemented alternative uses a dedicated persistent std::thread pool.
Only its workers are pinned to selected, physically balanced CPUs from the
explicit allocation. The caller's affinity and model's OpenMP team remain
unchanged. Workers sleep when idle; calls serialize ownership of this executor.
Cold setup is recorded separately. The FP32 recurrence, output allocation and
all common repairs are identical to the reference arm.

At64 model threads the operator-confirmed candidate policy tested pool8 for
active batches1–3 and pool16 for batch4; B2/B3 had a separate held-out
fresh-process confirmation. Actual full-model boundaries supply an additional
decision. In v4, B1 pool8 improves summed decode-core time by1.296x, whereas
B4 pool16 gives0.792x and is rejected as a serving choice for that measured
case. Preserving the large model team is necessary but does not ensure that a
pool is faster than reference. B2/B3 have operator evidence, not full-model
validation in this two-case run. Larger batches and appends2–16 retain
reference; their performance is not inferred from single-token decode.

Pool dispatch itself has measurable fixed costs: function publication,
condition-variable wakeups, completion handshakes and shared synchronization.
The isolated observer-controlled probe is complete without changing the
frozen primary library. Its v2 per-worker Trace is cache-line aligned;
`executor_probe_revision.json` records the completed rebuild and rerun.
For the same32 observable marker tasks, unprofiled pool8/32/64 dispatch takes
38.2/144.2/228.1us. The earlier run's38/102/198us is retained, establishing the
direction across runs while showing that magnitudes depend on execution
context. These are marker dispatch measurements, not KDA timings or a
mutex/OS-wakeup decomposition. Actual primary-KDA traces preserve the64
model-team TIDs and CPU/mask mappings.

## Decode counterfactual: caller participation changes the critical path

The independent identity audit found an unnecessary execution role in the
first dedicated pool. Its submitting caller was the original model worker0,
singleton-bound to CPU8. The all-background pool created another worker0 on
CPU8 and delegated range0 to that second thread while the caller waited.
A caller-participating executor instead uses the already eligible caller for
range0 and creates W−1 background workers for ranges1..W−1. The logical
width W, selected CPUs, quotient/remainder ranges and decoder arithmetic
remain the same. This changes task ownership and overlap without changing
the model's64-worker OpenMP team.

Let I denote prior idle and E the adjacent model-stage execution context.
Let c_i be the useful arithmetic of logical range i, a_i its arrival delay,
and p the common argument/output/publication cost. A critical-path model is

```
T_all(I,E)  ≈ p + max_{0≤i<W} [a_i^all(I,E) + c_i^all(I,E)]
                 + j_all(W;I,E)
T_part(I,E) ≈ p + max(a_caller(I,E) + c_0^part(I,E),
                     max_{1≤i<W}[a_i^part(I,E) + c_i^part(I,E)])
                 + j_part(W−1 background workers; W logical acknowledgments)
T_cycle    = T_predecessor + T_executor + T_successor
executor*  = argmin_{reference, all-background, caller-participating} T_cycle
```

The model predicts a useful intervention when waking/coordinating background
worker0 is on the critical path: direct caller computation can overlap the
remaining wakeups and removes one separate background thread on the same
CPU. It does not predict a constant amount saved per call. Arrival, arithmetic
and join costs depend on contention and prior execution, and predecessor/
successor costs must be measured at their own boundary. The source intervention
also changes the notification path and the caller's computation/blocking
order. Recorded TIDs establish the ownership counterfactual; they are not
a scheduler-switch trace or a measured mutex/cache/C-state decomposition.

The isolated prototype uses private namespaces and one compiled decoder for
both all-background and caller-participating clones. Its copied normalization,
complete argument validation, output allocation and recurrence are source-equal
to the frozen decoder. BF16 inputs/output and FP32 recurrent state preserve
the exact arithmetic order. Caller eligibility is checked before publishing
state-writing callbacks; the caller is never rebound. All W logical completions
finish before captures are cleared. Exceptions restore caller MXCSR and
permit a recovery job; best-effort cancellation does not roll state back.
Separate validation passes12 geometry/layout/width cohorts, continued state
and output ownership, duplicate-slot/wrong-caller rejection, eight exception/
lifetime controls and concurrent independent calls.

The minimal confirmation holds H32/D128 and uses B1/W8 and B4/W16. Every
arm has a real64-thread Torch-add predecessor and successor. Two idle
conditions,0ms and20ms before the predecessor, were preselected from an
independent pilot before caller results. Each process uses five arms and
three20-call windows, traversing20 distinct state layers once per window.
There are1,200 measured KDA calls per process, with12s intentional sleep;
r0 is the pilot and r1/r2 are fresh processes with the same frozen source.
The estimator divides each window's arithmetic A/A reference midpoint by
the candidate window median, then takes equal-weight window/process GMs.

|Case|Caller/reference, fresh r1/r2 GM|Clone-all/caller, fresh GM|Old pool/clone-all, fresh GM|Caller/reference whole-cycle GM|
|---|---:|---:|---:|---:|
|B1, idle0ms|2.122234|1.212813|0.986990|1.310646|
|B1, idle20ms|1.516900|1.730442|0.894305|1.156142|
|B4, idle0ms|1.385377|1.211419|0.929672|1.182613|
|B4, idle20ms|1.005150|1.648722|0.818188|0.991214|

All ratios use baseline latency/candidate latency. Whole-cycle clocks
predecessor+KDA+successor directly and excludes intentional idle. The
clone-all/primary mismatch remains visible: namespace/source equivalence
does not guarantee equal code/context costs. Only caller versus the
same-library clone-all isolates this executor-role intervention.

B1 in both conditions and B4 without delay beat both primary A/A paths in
all six fresh windows. B4 idle20ms beats both in only two of six windows.
Its process ratios are1.122885 and0.899760; favorable displayed median
latencies do not establish a stable reference benefit. Whole-cycle GM0.991214
also retains this negative boundary. Caller participation is therefore a
validated local execution design, with a context-dependent selection decision.
Actual-model confirmation must determine transfer at complete decode-core,
preparation, phase and request boundaries before replacing the conservative
B4 reference policy. It does not retroactively resolve the full historical
0.975x regression.

Evidence: `reports/kda_system/caller_participation_20261110/REPORT.md`,
`analysis.json`, immutable raw/plan r0/r1/r2 records, `validation.json`,
`build.json`, `CPU0_HANDOFF_AUDIT.md` and the independent
`CPU0_FRESH_CONFIRMATION_AUDIT.json`. The analyzer verifies all3,600
raw calls/36 paired windows, clock additivity, output/state ownership,
identical measured hashes and preservation of all64 original team TIDs/masks.

## Placement control: balanced active domains do not imply faster execution

The actual SG64 worker order makes B1/H32 reference work use physical
domains22/10/0 even though the allocated64 cores are balanced22/21/21.
The isolated placement control maps the same32 whole-head bins onto
domains11/11/10. B4/H32 still activates all64 workers and stays22/21/21.
It changes only the inverse bin-to-actual-worker permutation, with one
compiled callback for identity64 and roundrobin64. Both launch64 callback
IDs and return empty bins before FTZ/scratch. Identity64 controls this
new-entry/mapping/empty-callback overhead separately from primary reference.

Source reversal recovers the reference prefix exactly, and the whole
FTZ/scratch/causal mathematical body is byte-equal. Fourteen untimed
geometry/layout cohorts validate four continued steps, noncompact Q/K/V,
invalid and empty slots, unused state, fresh output ownership and malformed
mapping/duplicate-slot rejection. All original64 TIDs/masks are preserved.

One fresh process completes720 timed calls and nine paired windows with
real Torch64 predecessor/successor and20 distinct state layers. It replays
trained-prefill activation length proxies and prepared FP32 state; it does
not claim captured native decode or1048-token continuation operands.

|Case|Identity/placement core GM|Identity/placement KDA+successor GM|Reference/placement core GM|Identity/placement positive core windows|
|---|---:|---:|---:|---:|
|B1, append1|1.051647|1.046423|1.094158|3/3|
|B1, append1048|0.968272|0.964294|0.996119|0/3|
|B4, append1 each|1.041373|1.049878|1.052503|2/3|

Speedups use each common window's arithmetic A/A reference midpoint and
window medians before geometric averaging. The primary attribution is
identity64/roundrobin64, not a ratio of displayed aggregate latencies.
Identity→placement absolute median core times are0.142067→0.137636,
1.878884→1.897381 and0.137996→0.141478ms, respectively. B1 long prefill
loses in every same-library window; decode gains are small and adjacent
cycles retain mixed directions. Domain permutation is omitted from the
selected policy and receives no additional sweep.

This counterexample sharpens the cost model. Allocated P, active owners,
per-bin work and physical placement are distinct quantities, but permuting
equal-cost whole-head bins preserves the ideal critical arithmetic load.
Actual locality/contention can change those costs; balancing an active-domain
count alone does not establish such a saving. These measurements do not
identify a cache-capacity, bandwidth or memory-controller cause and do not
explain gains from the separate caller/executor intervention.

Evidence: reports/kda_system/placement64_20261110/{REPORT.md,analysis.json,
build.json,source_audit.json,binding.json,validation.json,placement_r0.json,
placement_r0_plan.json}. Frozen primary/v6 sources and all measured
placement files are unchanged; own standby PID/cpuset/state restoration and
the lock-release receipt pass.

## Raw-gate preparation: retain exact arithmetic while reducing materialization

The recurrent kernel consumes an activated channelwise gate. In the current
A3B wrapper its raw BF16 gate is prepared by the expression

```
x = FP32(raw_gate)
x = x + FP32(dt_bias)
factor = exp(FP32(A_log))
g = -5 * sigmoid(factor * x)
```

The reference creates five full-size FP32 gate tensors across cast, addition,
factor multiplication, sigmoid and final scale. These elementwise passes
are necessary for this exact expression; distinct full-size intermediates
are not. The owned-storage control casts BF16 into one fresh FP32 tensor,
then applies the same addition, multiplication, sigmoid and scale order in
place on that storage. Beta activation and CPU metadata remain shared.
Only freshly cast storage is mutated: raw caller tensors are unchanged and
every call returns a fresh live result.

Three fresh processes complete1,080 preparation calls and36 paired windows
at actual H32/D128 dimensions, with synthetic raw BF16 inputs. Every
invocation's output bits and ownership pass; all source/raw hashes and
original64 TIDs/singleton masks remain equal. Profiling is disabled.
The direct surrounding cycle includes a4MiB Torch-add predecessor,
preparation, result destruction and successor.

|Append tokens|Reference→owned prep ms|Prep GM|Prep+release GM|Direct cycle GM|
|---:|---|---:|---:|---:|
|4|0.037119→0.033577|1.113996|1.110543|1.027818|
|1286|10.383994→0.953296|10.661388|16.439722|13.423032|
|4096|44.613463→7.224610|6.184140|4.474255|4.379343|
|1048|8.703123→0.981247|8.743525|13.517453|10.970660|

Each preparation contrast beats both A/A paths in all nine windows.
The estimator uses per-window arithmetic A/A midpoint and equal-weight
window/process GMs; displayed latency pairs are not divided to obtain
those GMs. Short B4 decode has only a small preparation effect and mixed
direct-cycle direction. The large benefits occur in long-gate preparation.

Materialization and lifetime both enter the execution model:
`T_wrapper = T_prepare + T_core + T_gate_release + T_metadata/return`.
For T1286/1048, reference result destruction is directly measured at about
5.629/4.724ms versus less than0.001ms for owned storage. At T4096, final
result release remains about3.584ms and is not eliminated. Fault counts
also fall, but the intervention does not isolate individual instructions,
cache/DRAM traffic or allocator syscalls. It preserves all five elementwise
passes, so its gain alone does not prove that arithmetic fusion is needed.

The design requirement is to avoid unnecessary full-size temporary lifetime
while preserving raw input and result ownership. A later one-pass or chunk-local
raw-gate entry may additionally remove passes or the activated full-size
buffer, subject to the same FP32 expression and accuracy/ownership gates.
Full-model v8 transfer is pending: the actual KDA wrapper consumes g before
destroying it, so this preparation-only destruction boundary cannot substitute
for measured wrapper/prefill/decode/request latency. Compatibility, launch,
convolution/normalization and other common repairs remain shared; only the
explicit materialization intervention differs in that comparison.

Evidence: reports/kda_system/preparation_materialization_20261110/{REPORT.md,
analysis.json,r0.json,r1.json,r2.json,plan_r0.json,plan_r1.json,plan_r2.json}.
The named profiler pilot remains separate from these unprofiled measurements.

## Validation and next boundary

Complete-core validation includes noncompact Q/K/V strides, ragged tails,
zero-length and invalid slots, continued state trajectories, output ownership
and concurrent calls. The final core comparisons are bitwise identical.
Common initialization, scratch and output-lifecycle fixes are shared by all
arms.

The complete-model v4 experiment has completed18 main cohorts/45 requests,
six A/A/flow comparisons, and three temporal rounds in one loaded process.
All generated token IDs and actual per-forward mode/token/batch/append/prefix
geometry match, modulo one stable cohort-wide state-slot bijection. Cold
original64-thread team TIDs retain their singleton CPU masks after every
cohort. This validates integration and the measured phase effects; it is not
three independent model-process repetitions or a service SLO curve.

The earlier subprocess-affinity failure remains a failed launch before valid
model timing. The accepted launch disables automatic OpenMP binding before
child/libnuma initialization and uses SGLang's verified manual64-worker binding
for all arms. Explicit `OMP_PLACES` supplies the independent pool allocation.
Initialization, common compatibility repairs, gate preparation and output
ownership are shared. Pool construction and retained warmups are separate;
uncovered shape-specific workspace setup remains inside request latency.

The measured first-forward prefill scheduling gain and B1 decode-core gain
transfer to complete-model execution at their recorded boundaries. Median
TTFT/E2E effects are much smaller: the paired temporal GMs are approximately
1.019/1.016 for B1 and1.019/1.019 for ragged B4. B4 decode-core regression
remains visible despite positive cohort-level ratios. KDA-core sums, gate
preparation, complete model phases and HTTP request metrics are reported
separately, so changes outside the redesigned core are not credited to it.
