# KDA on AMX: execution review and verified design decisions

The operator should be organized around the owner of each recurrent state and
the lifetime of its operands. On an AMX CPU, SIMD gate/normalization work, small
causal solves, matrix packing and AMX products execute on the same core.
Increasing phase/task count is useful only when it reduces the wall critical
path by more than the extra storage, dispatch and synchronization it introduces.
The current evidence supports streaming whole-head prefill, caller-participating
single-request decode, and owned-storage gate preparation.

## Required computation, optional execution boundaries

For state S[V,K] and one token:

```
R = S * alpha[None, :]
delta = beta * (v - R @ k)
S_new = R + delta[:, None] * k[None, :]
o = S_new @ q
```

These values are required. Separate tensors for R, a transposed full state, and
the rank-one update are not required. A value row can remain live in SIMD
registers throughout decay, prediction, update and readout. Across heads and
requests the states are independent; across tokens using the same state they
are causally dependent. Value rows are independent after common operands are
available, but splitting rows can duplicate normalization or add a dispatch.

For a chunked prefill algorithm, required local intermediates follow this DAG:

```mermaid
flowchart LR
  A["Q/K normalization + gates"] --> B["Local causal coefficients"]
  A --> C["Incoming state projections"]
  S["Previous chunk state"] --> C
  B --> D["Triangular solve: Delta"]
  C --> D
  D --> O["Chunk output"]
  C --> O
  D --> N["Outgoing state"]
  A --> N
  S --> N
  N --> X["Next chunk"]
```

Coefficients/preparation for different chunks can be computed independently
before the incoming state arrives. Output and outgoing-state update can run
independently after Delta and the incoming readout exist. That mathematical
parallelism does not force a globally staged implementation: publishing the
prepared operands and Delta extends buffer lifetimes and adds executor phases.
The tested window/value-splitting alternatives did not improve the streaming
implementation, including controls that removed gratuitous zeroing/page faults.

## Three selected changes

1. **Balance complete causal owners in ragged prefill.** Assign a request/head's
   complete chunk sequence to one worker, using chunk count as a load proxy.
   Keep the canonical FP32 state and direct BF16 packing for the incoming/outgoing
   AMX products. This reduces the largest worker load without a global prepared
   tensor pipeline. At the actual first B4 forward, weights11/20/41/59 each occur
   H32 times. P64 contiguous assignment reaches118 units; the validated assignment
   reaches70, the exact optimum of this constant-cost unsplit-head problem.
2. **Use the caller as a short-task compute participant.** Single-token decode
   uses the register-resident SIMD recurrence. An already eligible caller executes
   range0 while seven persistent background workers execute the other ranges.
   The original64-worker model OpenMP team stays alive and pinned. This avoids
   delegating arithmetic to a second thread on the caller's CPU and avoids
   destroying/recreating the model team. Wider batches retain the reference until
   a reduced executor demonstrates a complete-model benefit.
3. **Prepare gates in storage owned by the call.** Actual A3B uses
   `-exp(A_log) * softplus(raw_g + dt_bias)`; the bounded variant uses
   `lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias))`. The owned-storage
   implementation retains each branch's FP32 operation order, casts BF16 into
   fresh FP32 storage or clones an FP32 input, and consumes that storage in place.
   The actual softplus path uses `aten.softplus.out` followed by ordered
   negative-factor multiplication. It reduces four large gate materializations
   to one. Bounded preparation reduces five to one; its separately validated
   one-pass producer selects caller-only execution for small inputs. Neither
   modifies the raw gate supplied by the model. A further worker/chunk-local
   producer can avoid the full gate output, but its performance is unmeasured.

## Measured boundaries

All speedups are reference latency / candidate latency. A/A pairs and frozen
sources are retained; shared compatibility, padding, initialization and state
ownership repairs are equal between arms.

|Experiment|Boundary|Verified result|
|---|---|---|
|Complete A3B v6, B1|KDA decode core|1.632×; all20 ordinals improve in all3 temporal rounds|
|Complete A3B v6, B1|Prepared-input wrapper|1.279×|
|Complete A3B v6, ragged B4|Prefill KDA core|1.275×|
|Complete A3B v6, B4|Decode core/wrapper|Mixed core; wrapper0.991×, retain reference|
|3 fresh synthetic gate processes, T4096|Gate preparation|44.613→7.225ms;6.184×|
|Same T4096 control|Preparation + result release|4.474×|
|Same T4096 control|Torch predecessor/preparation/release/successor cycle|4.379×|
|Placement-only control|Existing bins on different original workers|Marginal/mixed; long prefill loses, not selected|

The gate control preserves all output bits, new-output ownership, raw inputs,
thread identities and clock identities across1,080 calls/36 paired windows.
Its operands are synthetic raw BF16 at actual A3B dimensions. At T4096,
minor faults per10-call window fall from about819,250 to163,850, matching the
change from five large materializations to one. This supports avoidable
temporary-storage/first-touch cost; it does not measure a cache/DRAM/syscall
percentage decomposition. The bounded-only v9 transfer attempt was rejected after four cohorts because
actual A3B selected the softplus fallback; it contributes no materialization
result. The new v10 transfer experiment checks actual warmed branch/ownership
receipts before timing and compares original-preparation/reference,
actual-softplus materialization-only/reference and combined-design arms.
Three independent softplus microbenchmark processes already show about4.8x
preparation and3.5x preparation-plus-release benefit at T4096, with no small
T4 decode benefit. These branch-specific producer results are distinct from
complete-model transfer.

## What the controls rule out

A balanced allocated CPU set does not guarantee balanced active head work:
SGLang's actual ascending worker order activates22/10/0 physical-domain workers
for B1/H32. The placement-only prototype changes that to11/11/10 without changing
the team or arithmetic. Its small/mixed timing effect prevents treating domain
placement as the established explanation of caller-pool gains.

More worker tasks are not automatically better. Direct64→8→64 OpenMP switching
rebuilds the model team and slows the adjacent cycle. A private all-background
pool preserves that team but batch4 can still regress in the model context.
Caller participation improves that executor locally; complete-model B4 remains
mixed, so it is not selected.

Cache capacity is a parameter, not a root-cause measurement. Large scans and
current-state prewarming failed to restore pool16's benefit. Controlled idle
changes increase dispatch cost even for a tiny state-free marker, but they do
not establish that a particular C-state/cache event explains all KDA latency.
The completed v6 capture retains20 real ordered B4 operands for a future
data-versus-environment replay rather than pooling all layers into one sample.

## Evidence

- `reports/kda_system/flow_model_v6_20261110/independent_integration_audit/REPORT.md`
- `reports/kda_system/caller_participation_20261110/REPORT.md`
- `reports/kda_system/preparation_materialization_20261110/REPORT.md`
- `reports/kda_system/placement64_20261110/REPORT.md`
- `research/kda_system/FLOW_COST_MODEL_V2.md`

The complete-model core is only about2–3% of the measured model phases; its
1.632× local improvement and small model-level change are compatible. Gate
preparation/lifetime is substantially larger in prefill, which is why the
operator redesign now includes this boundary. Actual model/phase/request
effects must use their directly measured clocks.
