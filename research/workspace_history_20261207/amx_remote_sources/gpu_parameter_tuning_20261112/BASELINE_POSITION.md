# Parameter-only GPU-flow baseline

This baseline is a parameterized derivative of our faithful SGLang GPU KDA CPU port, pinned at GPU-source commit 297e54fd105e974cdf401e5b4d20253a22c16f90. It runs ordinary BF16 CPUBlas packing/AMX products, FP32 inverse products, and standard vector elementwise primitives. It is not an upstream native SGLang CPU KDA binding.

The new baseline exposes local sizes without importing the AMX redesigned computation. SOURCE_DERIVATION.json and PARAMETER_ONLY_DIFF.patch record the complete source difference.

| Dimension | Default GPU-flow port | Parameter-only port | AMX redesign |
|---|---|---|---|
| Chunk length | 64 | 16/32/64/128 | Selected32 |
| State value tile | 32 | 16/32/64/128 | Full head owner; cache-local correction row |
| Output value tile | 64 | 32/64/128 | Readout within the owning chunk |
| Generic dot N block | 64 | 16/32/64 | Operator-specific tile choices |
| Inverse scratch stride | C | C or C+16 | Direct correction table; no full inverse |
| Inverse and U/Z transforms | Materialized | Same | State-dependent residual solve |
| Incoming-memory snapshots | Global per chunk | Same | Read current owned memory locally |
| State and readout stages | Independent dispatches | Same | Stream both through the owning worker |
| Decay/conversion/stock packing | Separate interfaces | Same | Direct BF16/VNNI operand producers |

All variants retain independent Q/K normalization, global gate prefix and coefficient tables, fixed16-token inverse sub-blocks, the GPU small-grid threshold NT*H<=256, state snapshots, transformed operands, and separate output grids. Chunk selection may choose the already existing small/large GPU branch; its decision rule is unchanged.

## Parameter search and cache interpretation

The initial finite search contains4 chunk lengths ×4 state tiles ×3 output tiles ×3 generic N blocks =144 configurations. A padding refinement tests inverse-scratch strides C and C+16 for the six shortlisted configurations plus the best C128 case:14 configurations are confirmed in three fresh processes, covering151 distinct configurations including the initial grid. Padding changes only local physical addresses and matrix leading dimensions; all17 padding/source-copy checks are bitwise equal. Their state and output grids are respectively B*H*(128/state_tile) and NT*H*(128/output_tile). These parameters change local work size and the number of tasks inside the existing stages; they do not remove stages or materialized interfaces.

For a state tile of v value coordinates and chunk C, explicit local arrays include:
- FP32 live memory:4*v*128 bytes.
- Transposed BF16 memory:2*128*v bytes.
- FP32 prediction:C*v*4 bytes.
- Transposed BF16 corrections:v*C*2 bytes.

Their allocation sum is6*v*128+6*C*v bytes, before generic packing scratch. Lifetimes differ, so this sum is not a claim that every byte is simultaneously resident in L1. Reducing the generic N block shrinks the right-operand packing buffer but may increase dot-call count and lower matrix throughput. The CPU has48 KiB L1D and2 MiB L2 per core; associativity and independent vector/matrix work also matter.

Chunk tuning trades repeated interfaces and snapshots against coefficient/inverse work. With NT=sum_b ceil(L_b/C), the BF16 snapshot interface writes and reads at least 2*NT*H*128*128 elements. Changing value tiles preserves this logical volume. The fixed16-block merged inverse retains cubic arithmetic per chunk, while causal coefficient construction has quadratic work. A restricted per-token approximation is

t_port(C) ≈ a/C + b + c*C + d*C^2.

Local block sizes change effective rates and constants; the snapshot term and inverse/transformed interfaces remain. The redesigned residual solve removes the merged-inverse family and avoids global snapshots; its earlier restricted chunk model has a/C+b+c*C. These expressions explain execution tradeoffs rather than asserting optimality beyond the measured finite search.

## Evidence protocol

Only M_B1 [1286] and L_B1 [6843] are used to screen the grid and confirm its shortlist. A single global configuration is then frozen before short-singleton, equal/unequal B4, and32/48/64/80/96-worker confirmation. Numerical operands are the same captured trained A3B layer0 tensors and ServeGen-derived geometry replay used by the AMX campaign.

Source-copy defaults match the frozen port bitwise. The144 parameter configurations are checked against independent FP64 token recurrence. Final performance comparisons share zero FP32 initial state, per-call warmups/reset outside timing, zero-initialized fresh output, precision, stock ISA support, balanced physical-domain placement, and adjacent A/A controls. Profiling is excluded from the two-output numerical-core speedup clocks.

Frozen experiments and earlier paper results remain intact. The new matched campaign compares default port, parameter-tuned port, and the already selected AMX implementation. Its new direct ratios replace historical ratios in the manuscript.
