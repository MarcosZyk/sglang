# Minimum placement-only KDA control

The intervention maps existing P64 whole-head job bins onto actual SG OpenMP
workers in physical-domain round-robin order. Global64 team size, caller CPU8,
all original singleton masks/TIDs, J/P ceiling bins, mathematical callback,
scratch/output allocation, BF16 packing and FP32 state are preserved.

Four labels use three paths: frozen reference A/A, isolated identity64,
isolated roundrobin64. Identity64 and roundrobin64 call one compiled decoder;
both launch at::parallel_for(0,64,0), use an immutable inverse worker-to-bin
table, and return empty bins before FTZ/scratch. Identity64 controls clone/new
entry/permutation validation/empty-callback overhead. Only identity64 versus
roundrobin64 isolates placement.

The cases were chosen from the active-placement source audit before candidate
results:

|Case|Append lengths|Heads|Original active physical domains|Permuted domains|
|---|---|---:|---|---|
|B1 decode|[1]|32|22/10/0|11/11/10|
|B1 continuation-length proxy|[1048]|32|22/10/0|11/11/10|
|B4 decode|[1,1,1,1]|32|22/21/21|22/21/21|

Operands are sliced trained4096-token prefill activations with prepared FP32
states. They are length proxies, not captured native decode or1048 continuation
trajectories. No extra length/model/ragged sweep belongs to this control.

One fresh timed process uses three windows x20 calls xfour arms xthree
cases=720 measured KDA calls. Each window traverses20 prepared state layers
once, with real SG-bound Torch64 add predecessor and successor. There is no
artificial sleep. Raw predecessor/KDA/successor, KDA+successor and full
predecessor+KDA+successor times are retained. Per-window output/final-state/
ownership checks occur after timing. Speedup uses arithmetic reference A/A
within common windows, followed by geometric averaging; preserve the
identity64 overhead control and every negative direction.

Initialization uses OMP_PROC_BIND=false before Torch import, checks full-mask
libnuma parsing and invokes SG's manual CPU binding. Actual ascending64 worker
order is required. Cold diagnostics record worker/TID/CPU/mask/bin/ranges once.
Both permutation directions are saved, with no CPU rebinding or new executor.

Build runs CPU30/MAX_JOBS1 and checks exact reverse source transformation,
byte-equal FTZ/scratch/full mathematical callback and private symbols.
Separate untimed validation checks14 geometry/layout cohorts, four continued
state steps, invalid/empty slots, noncompact Q/K/V, live output/state ownership,
unchanged unused state, duplicate slots and invalid mapping rejection, and
all64 original TID/mask lifetimes.

Root owns timed launch. The host wrapper holds one shared pipeline lock from
before service pause until after restoration, through a CPU30 helper blocked
on an owned FIFO (no polling during timing). It pauses/restores only services
it found running/unpaused. Build, validation and timing cannot overlap.

Run untimed validation:
AMX_PLACEMENT_MODE=validate bash research/kda_system/placement64_20261110/run.sh

Root's timed launch:
AMX_PLACEMENT_MODE=benchmark AMX_PLACEMENT_REP=0 bash research/kda_system/placement64_20261110/run.sh

worker.py writes placement_rN_plan.json plus an incomplete raw record before
any KDA correctness/warmup/timing in that benchmark process. Each raw result
requires the matching separate validation receipt, source/library hashes,
actual cold assignment and original-team preservation.
