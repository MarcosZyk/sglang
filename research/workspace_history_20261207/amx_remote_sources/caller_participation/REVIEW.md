# Isolated caller-participating KDA executor: review and run protocol

The prototype changes the execution role of logical worker0. An all-worker
pool has W dedicated threads plus a coordinating caller; worker0 and the
caller share the caller's physical CPU. The candidate has the same W logical
ranges and W selected CPUs, but caller0 executes its range while W−1
persistent threads execute ranges1..W−1.

The hypothesis is that this executor avoids some coordinator/worker0 handoff
and improves useful work per dispatch. Current timings do not establish the
handoff fraction or a cache explanation. The state-prewarm control does not
restore actual B4 pool performance. B4/W16 remains a mechanism control; it
is not a recommended serving policy. The conservative v5 runtime retains
reference for B4.

## Source and library isolation

- kda_caller_pool.cpp: private math/output/decoder/op namespaces with
  Torch op namespace kda_caller_probe_20261110.
- clone_all_pool.inc: frozen all-worker executor copied into a private
  namespace; shared private TLS/mutex prevents cross-arm recursive dispatch.
- caller_part_pool.inc: W−1 thread construction and caller0 participation.
- build.py: source equivalence and frozen-primary checks, CPU30/MAX_JOBS1 build.
- worker.py: model-matched binding preflight, separate correctness process,
  and two-case complete-KDA/Torch-successor measurement worker.

The frozen complete decoder function, including argument validation and
output allocation, is byte-equivalent after namespace normalization.
Normalization is copied without arithmetic edits. Both clone arms invoke
the same compiled decoder function with rows128/style0; only its executor
selection differs. The clone-all source differs from the primary pool only
in registry/TLS/mutex symbol isolation. Its comparison to the original
primary pool retains any rebuild/registration-context differences rather
than attributing them to caller participation.

Build completed on CPU30 with MAX_JOBS1. The new library is
.cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so,
SHA2568c3d9152050540395520591e2fc1d7ddde997be77a55a774b6196de3d1e8dea8.
reports/kda_system/caller_participation_20261110/build.json preserves source
hashes, source-equivalence checks, compiler flags and the unchanged primary
source/pool/library hashes. nm verifies absence of primary custom-namespace
symbols. No KDA validation or timing has been run by the implementation agent.

## Publication, completion and failure semantics

The caller requires its existing affinity to be exactly the singleton CPU
assigned to logical worker0. The C++ implementation reads that mask and rejects
an ineligible caller before publishing a state-writing callback. It never
changes caller affinity or the OpenMP team. A later serving dispatcher may
fall back to reference when eligibility fails; the experiment forces the
candidate path so such a fallback cannot hide in measurements.

Constructor startup waits for W−1 background affinity validations. The job
retains W logical completion acknowledgments, including caller0. It copies
the callable before publication, publishes function/tasks/generation under
the job mutex, wakes background workers and releases the mutex. Caller0
executes the original quotient/remainder range in ascending task order.

Caller0 uses ScopedFTZ and restores its prior MXCSR even on exception.
Background workers retain their existing lifetime-scoped FTZ. Caller and
background errors set the same cancellation flag. Caller0 records its error,
acknowledges completion, and waits until all W logical acknowledgments have
arrived. The callable is cleared only after every background callback has
finished. Partial state mutation on a task exception is not rolled back,
matching the existing executor's contract. The next job resets cancellation
and can run normally.

Both private executors share a global dispatch mutex and recursion guards.
Each call retains independent output ownership; state slots within a call
remain distinct. The normal decoder body preserves per-head token order.
No row splitting, normalize-once phase, pool-size retuning or persistent
output reuse is added.

## Binding preflight

worker.py initializes with the allocated64-core mask, PROC_BIND=false,
PASSIVE and explicit round-robin OMP_PLACES before the first Torch import.
SGLANG_CPU_OMP_THREADS_BIND uses the allocated round-robin list, matching
the accepted model launch. It verifies that imports preserve the full mask
and that libnuma parses the list before SGinit.

SGinit sorts the actual OpenMP worker CPU order ascending. The worker asserts
that exact order with the existing probe, rather than checking only the CPU
set. Private pool logical CPUs still follow the physically interleaved
allocation, identically across primary/clone-all/clone-caller. The caller
must remain on the first selected CPU. Cold team TIDs and singleton masks
are read after validation/windows without launching another probe region.

--mode binding-only performs library load, team verification and pool
setup/mapping, with no KDA calls. Root owns its serialized execution approval.

## Correctness and minimal measurement

--mode validate compares primary reference A/A, original primary pool,
clone-all and clone-caller for B1, B4, mixed short [1,3,16,0],
invalid slots and noncompact Q/K/V. Four continued calls must have bitwise
identical BF16 outputs and FP32 state. Retained outputs must survive subsequent
calls, and returned states retain input ownership.

Separate probes inject an exception into caller0 and into a background
range, verify that all active callbacks finish before return, verify captured
objects expire, and run a succeeding job. Concurrent private calls use
independent state/output. Duplicate live slots and a deliberately ineligible
caller must be rejected without state mutation.

Validation runs in a separate process. --mode benchmark requires its
successful validation receipt and identical worker/library hashes. Changing
worker.py requires a fresh validation receipt; this revision does not change
the isolated library or frozen build hashes.

The benchmark uses only B1/W8 and B4/W16, five arms (reference_A/reference_B,
original primary pool, clone-all and clone-caller), and two idle conditions:
0ms or20ms immediately before the actual SG-bound64-thread Torch-add
predecessor. These conditions were selected from an independent idle pilot
before caller results, rather than selected from this candidate's outcomes.

Every arm receives the same cold setup, untimed correctness check and warmup.
For each condition, three randomized-order windows contain20 calls per arm.
Each window traverses the complete20-state ring once. The measured default
is2 batch cases ×2 idle conditions ×5 arms ×3 windows ×20 calls =1,200
KDA calls, with12s of intentional sleep. Untimed setup/check/warmup calls are
additional and contain no intentional sleep. Condition order is randomized
per batch case; arm order is randomized in every window.

Each timed call records actual idle duration, Torch-add predecessor latency,
complete KDA latency and Torch-add successor latency. The contiguous
KDA+successor cycle retains the previous definition. The whole operator
cycle includes predecessor+KDA+successor and excludes intentional idle;
idle-inclusive cycle time is recorded separately. All components retain raw
per-call values and per-window medians, so intentional sleep cannot obscure
the operator comparison.

After every arm/window, outside the timed region and resource-counter
interval, retained outputs and the final state must be bitwise equal to the
reference20-step trajectory. Returned states must preserve the input state
ownership. No output clone or correctness operation is inserted between
KDA and its timed successor.

The required comparisons are clone-all versus original primary pool,
clone-caller versus clone-all, and each candidate versus paired primary A/A
within the same batch/idle condition. Raw component/cycle times, per-window
samples, process source/library hashes, resource counters and original-team
preservation are retained. Any effect remains an executor-role or
dispatch-stress result until measured around actual model operators.

Root runs all binding/correctness/measurement workers under its serialized
service-pause/restore wrapper. No benchmark may overlap a compile or another
performance campaign.
